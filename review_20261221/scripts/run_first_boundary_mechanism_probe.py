"""Controlled probe of chunk caps and survival-score grid conventions.

This is a separate immediate-dispatch mechanism probe, not a rerun of the
rolling-portfolio headline experiment. All arms share the same generated
workloads, episode assignments, contacts, outcomes, and CAED score; only the
candidate chunk cap or score-curve convention changes.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    def threadpool_limits(_):
        return None


from review_common import ROOT, prediction_pool, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan
from expected_service_controls import choose_job_action

OUT = ROOT / "results/first_boundary_mechanism_probe_20261217_v1"
CONTACTS = POOL = PROFILE = None
METRICS = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")


def make_arms():
    arms = {
        "geometry_full": dict(curve="geometry", cap=900., first=300., step=300., interp="step"),
        "geometry_cap_150": dict(curve="geometry", cap=150., first=300., step=300., interp="step"),
        "geometry_cap_300": dict(curve="geometry", cap=300., first=300., step=300., interp="step"),
        "geometry_cap_600": dict(curve="geometry", cap=600., first=300., step=300., interp="step"),
        "space_step_300": dict(curve="space", cap=900., first=300., step=300., interp="step"),
        "measured_step_300": dict(curve="measured", cap=900., first=300., step=300., interp="step"),
        "space_linear_300": dict(curve="space", cap=900., first=300., step=300., interp="linear"),
        "measured_linear_300": dict(curve="measured", cap=900., first=300., step=300., interp="linear"),
    }
    for boundary in (150., 300., 450., 600.):
        for drop in (.12, .244, .40):
            key = f"single_step_b{int(boundary)}_d{int(round(100*drop))}"
            arms[key] = dict(curve="single_step", value=1.-drop, cap=900., first=boundary,
                             step=300., interp="step")
    return arms


ARMS = make_arms()


def init(contacts, pool, profile):
    global CONTACTS, POOL, PROFILE
    CONTACTS, POOL, PROFILE = contacts, pool, profile
    threadpool_limits(1)


def build_contacts(spec, assignment):
    probabilities = POOL.sampling_probability.to_numpy(float)
    cumulative = np.cumsum(probabilities); cumulative[-1] = 1.
    by_key = {r["key"]: r for r in PROFILE.to_dict("records")}
    episodes = {}; hidden = {}; contacts_by_arm = {name: [] for name in ARMS}
    for row in spec["contacts"]:
        key = row["key"]
        u = int.from_bytes(hashlib.sha256(f"{assignment}:{key}".encode()).digest()[:8], "big") / 2**64
        ep = POOL.iloc[min(int(np.searchsorted(cumulative, u, side="right")), len(POOL)-1)]
        profile = by_key[key]
        curves = {
            "geometry": tuple([1.] * 12),
            "space": tuple(json.loads(profile["assumed_curve"])),
            "measured": tuple(ep.frozen_logistic_curve),
            "single_step": tuple([1.] * 12),
        }
        eligible = bool(row["link_eligible"])
        hidden[key] = (row["start"] + 300 * int(ep.duration_bins) if ep.failure else math.inf) if eligible else row["start"]
        for name, config in ARMS.items():
            curve = curves[config["curve"]]
            if config["curve"] == "single_step":
                curve = (float(config["value"]),) * 12
            contacts_by_arm[name].append(base.q.PublicContact(
                key, row["sat"], row["gs"], row["start"], row["end"], row["rate_gb_s"], curve, curve))
    eligible_keys = {r["key"] for r in spec["contacts"] if r["link_eligible"]}
    return {name: [c for c in values if c.key in eligible_keys]
            for name, values in contacts_by_arm.items()}, hidden


def simulate_one(args):
    config, workload, assignment = args
    spec = base.make_workload(config, workload, CONTACTS)
    arm_contacts, hidden = build_contacts(spec, assignment)
    rows = []
    for name, contacts in arm_contacts.items():
        arm = ARMS[name]
        by_key = {c.key: c for c in contacts}

        def planner(jobs, all_contacts, now, busy, blocked, guarded, info, overhead,
                    rho, fixed, slots, active, storage):
            diagnostic = {}
            result = choose_job_action(
                [j for j in jobs if j["status"] == "queued" and j["available"] <= now < j["deadline"]],
                all_contacts, now, busy, blocked, guarded, info, overhead, rho,
                forecast=True, completion_term=True, deadline_screen=True,
                hard_fixed=fixed, policy="isotonic", diagnostic=diagnostic,
                max_chunk_s=arm["cap"], step_s=arm["step"],
                first_boundary_s=arm["first"], interpolation=arm["interp"])
            return result, None

        result = engine.simulate(
            spec["tasks"], spec["jobs"], {}, contacts, hidden, spec["storage"], "isotonic",
            load=1., overhead=10., capture_actions=True, residual_rate=0., reserve=False,
            reclaim="none", planner="off", forecast=True, ack_delay=0., external_planner=planner)
        received, done = base.validate(result, spec, contacts, hidden, 0., 0.)
        high = {j["id"] for j in spec["jobs"] if j["priority"] >= 8}
        total = sum(j["volume"] for j in spec["jobs"])
        high_total = sum(j["volume"] for j in spec["jobs"] if j["id"] in high)
        rows.append(dict(workload=workload, assignment=assignment, arm=name,
            completed=len(done), high_completed=len(high & set(done)),
            delivered_percent=100.*sum(received.values())/total,
            high_delivered_percent=100.*sum(received[j] for j in high)/high_total if high_total else 0.,
            chunks=result["chunks"], boundary_crossing_chunks=result["boundary_crossing_chunks"],
            chunk_seconds_median=result["chunk_seconds_median"],
            action_sha256=hashlib.sha256(json.dumps(result["actions"], sort_keys=True).encode()).hexdigest()))
    return rows


def main(workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {protocol_path}")
    protocol = dict(status="FROZEN_BEFORE_EXECUTION", date="2026-12-17",
        question="Does the first-bin score boundary explain the SPACE completion contrast through chunk choice?",
        sample="Anchor setting; eight generated workloads x four hashed episode assignments (32 paired cases).",
        common_engine="Immediate CAED action selection with the same causal event realization, contacts, request records and setup cost; no rolling reservations or CRR in this diagnostic probe.",
        arms={k:v for k,v in ARMS.items()}, outcomes=list(METRICS),
        survival_grid="Forecast values use 300-s intervals; score-only first-boundary shifts are 150/300/450/600 s. Linear interpolation is a sensitivity convention, not additional measurement resolution.",
        decision_rule="Descriptive paired mechanism analysis; no claim of confirmatory field benefit.",
        limits="This immediate-dispatch mechanism probe is distinct from the main rolling-portfolio comparison and does not establish behavior of a deployed LEO radio link.")
    dump(protocol_path, protocol)
    contacts = pd.read_csv(ROOT/"results/orbit_refresh_20261213/contacts.csv", dtype={"sat":str})
    pool = prediction_pool()
    profile = pd.read_csv(ROOT/"results/space_measured_bridge_20261216_v2/contact_profiles.csv", dtype={"sat":str})
    tasks = [(next(c for c in base.CONFIGS if c["name"] == "anchor"), w, a)
             for w in range(7201,7209) for a in range(7201,7205)]
    start = time.perf_counter(); rows = []
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(contacts,pool,profile)) as pool_workers:
        for idx, result in enumerate(pool_workers.imap(simulate_one,tasks),1):
            rows.extend(result)
            if idx % 4 == 0 or idx == len(tasks):
                pd.DataFrame(rows).to_csv(OUT/"runs.csv",index=False)
                print(f"{idx}/{len(tasks)} cases, {len(rows)} arm-runs",flush=True)
    frame = pd.DataFrame(rows)
    means = frame.groupby("arm")[list(METRICS)+["chunks","boundary_crossing_chunks","chunk_seconds_median"]].mean().reset_index()
    means.to_csv(OUT/"means.csv",index=False)
    base_wide = frame[frame.arm.eq("geometry_full")].set_index(["workload","assignment"])
    intervals=[]; rng=np.random.default_rng(20261217); draws=20000
    workloads=sorted(frame.workload.unique()); assignments=sorted(frame.assignment.unique())
    for arm_name in ARMS:
        if arm_name == "geometry_full": continue
        other=frame[frame.arm.eq(arm_name)].set_index(["workload","assignment"])
        for metric in METRICS:
            mat=np.array([[other.loc[(w,a),metric]-base_wide.loc[(w,a),metric] for a in assignments] for w in workloads])
            wi=rng.integers(0,len(workloads),(draws,len(workloads)))
            ai=rng.integers(0,len(assignments),(draws,len(assignments)))
            boot=np.array([mat[np.ix_(widx,aidx)].mean() for widx,aidx in zip(wi,ai)])
            intervals.append(dict(arm=arm_name,comparator="geometry_full",outcome=metric,
                mean_difference=float(mat.mean()),lo95=float(np.quantile(boot,.025)),hi95=float(np.quantile(boot,.975)),
                paired_cases=int(mat.size),bootstrap="20,000 crossed workload/assignment resamples; pointwise 95% interval"))
    pd.DataFrame(intervals).to_csv(OUT/"paired_intervals.csv",index=False)
    dump(OUT/"manifest.json",dict(status="EXECUTED",runs=len(frame),cases=len(tasks),arms=len(ARMS),
        elapsed_seconds=time.perf_counter()-start,protocol_sha256=sha(protocol_path),
        hashes={f:sha(OUT/f) for f in ("runs.csv","means.csv","paired_intervals.csv")},
        interpretation="Immediate-dispatch mechanism diagnostic only; not a rolling-planner re-evaluation."))
    print(means.to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--workers",type=int,default=6)
    main(parser.parse_args().workers)
