"""Exploratory dose-response and true-failure-rate stress test.

Contact windows are shortened deterministically for the dose-response arms.
For the stress test only, episode sampling is reweighted to specified
60-minute event rates while preserving within-event-stratum IPCW weights.
These are controlled simulations, not radio measurements or field estimates.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # The simulator remains deterministic without this optimization.
    def threadpool_limits(_):
        return None

from review_common import ROOT, prediction_pool, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan

OUT = ROOT / "results/conservatism_frontier_20261217_v2"
BRIDGE = ROOT / "scripts/run_space_measured_bridge.py"
_spec = importlib.util.spec_from_file_location("space_bridge", BRIDGE)
_bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bridge)

SHRINKS = (0.0, 0.10, 0.244, 0.40, 0.60)
TARGET_RATES = (0.01, 0.05, 0.10, 0.25, 0.431)
OUTCOMES = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")
CONTACTS = POOL = PROFILE = None


def init(contacts, pool, profile):
    global CONTACTS, POOL, PROFILE
    CONTACTS, POOL, PROFILE = contacts, pool, profile
    threadpool_limits(1)


def weighted_pool(target_rate=None):
    pool = POOL.copy()
    p = pool.sampling_probability.to_numpy(float)
    if target_rate is None:
        return pool, p / p.sum()
    event = pool.failure.to_numpy(bool)
    p_event = p[event].sum()
    p_survive = p[~event].sum()
    if not (p_event > 0 and p_survive > 0):
        raise ValueError("Both event and non-event episodes are required")
    if target_rate == 0:
        p[event] = 0.0
        p[~event] *= 1.0 / p_survive
    else:
        p[event] *= target_rate / p_event
        p[~event] *= (1.0 - target_rate) / p_survive
    return pool, p / p.sum()


def contacts_for(spec, assignment, pool, probabilities, profiles):
    cumulative = np.cumsum(probabilities)
    cumulative[-1] = 1.0
    result = {"geometry": [], "measured": [], "space": []}
    for shrink in SHRINKS:
        result[f"shrink_{shrink:.3f}"] = []
    hidden = {}
    for row in spec["contacts"]:
        key = row["key"]
        u = int.from_bytes(hashlib.sha256(f"{assignment}:{key}".encode()).digest()[:8], "big") / 2**64
        episode = pool.iloc[min(int(np.searchsorted(cumulative, u, side="right")), len(pool) - 1)]
        profile = profiles[key]
        curves = {
            "geometry": tuple([1.0] * 12),
            "measured": tuple(episode.frozen_logistic_curve),
            "space": tuple(json.loads(profile["assumed_curve"])),
        }
        for name, curve in curves.items():
            result[name].append(base.q.PublicContact(key, row["sat"], row["gs"], row["start"], row["end"],
                row["rate_gb_s"], curve, curve))
        for shrink in SHRINKS:
            shortened_end = row["start"] + max(1.0, math.floor((row["end"] - row["start"]) * (1.0 - shrink)))
            result[f"shrink_{shrink:.3f}"].append(base.q.PublicContact(key, row["sat"], row["gs"],
                row["start"], shortened_end, row["rate_gb_s"], tuple([1.0] * 12), tuple([1.0] * 12)))
        hidden[key] = row["start"] + 300 * int(episode.duration_bins) if episode.failure else math.inf
        if not row["link_eligible"]:
            hidden[key] = row["start"]
    eligible = {r["key"] for r in spec["contacts"] if r["link_eligible"]}
    return {arm: [c for c in cs if c.key in eligible] for arm, cs in result.items()}, hidden


def simulate_case(args):
    cfg, workload, assignment, mode, target = args
    spec = base.make_workload(cfg, workload, CONTACTS)
    pool, probs = weighted_pool(target)
    profiles = {r["key"]: r for r in PROFILE.to_dict("records")}
    policies, hidden = contacts_for(spec, assignment, pool, probs, profiles)
    rows = []
    for arm, cs in policies.items():
        # A reservation plan is generated from each arm's public contact list;
        # the same planner and constraints are applied, but its input windows
        # legitimately differ under the deterministic duration haircut.
        plan = build_public_reservation_plan(spec["tasks"], spec["jobs"], {}, cs,
            spec["storage"], load=1.0, overhead=10.0)
        result = engine.simulate(spec["tasks"], spec["jobs"], {}, cs, hidden, spec["storage"], "isotonic",
            load=1.0, overhead=10.0, capture_actions=True, residual_rate=0.0, reservation_plan=plan,
            reclaim="observed", planner="rolling", forecast=True, ack_delay=0.0)
        received, done = base.validate(result, spec, cs, hidden, 0.0, 0.0)
        high = {j["id"] for j in spec["jobs"] if j["priority"] >= 8}
        total = sum(j["volume"] for j in spec["jobs"])
        htotal = sum(j["volume"] for j in spec["jobs"] if j["id"] in high)
        failures = sum(1 for r in spec["contacts"] if hidden[r["key"]] < math.inf and r["link_eligible"])
        eligible_count = sum(bool(r["link_eligible"]) for r in spec["contacts"])
        rows.append(dict(mode=mode, target_event_rate=(target if target is not None else np.nan),
            realized_event_rate=failures / eligible_count if eligible_count else 0.0,
            setting=cfg["name"], workload=workload, assignment=assignment, arm=arm,
            completed=len(done), high_completed=len(high & set(done)),
            delivered_percent=100.0 * sum(received.values()) / total,
            high_delivered_percent=100.0 * sum(received[j] for j in high) / htotal if htotal else 0.0,
            action_count=len(result["actions"])))
    return rows


def main(workers=8, include_dose=True):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {protocol_path}")
    protocol = dict(status="EXPLORATORY_PROTOCOL_FROZEN_BEFORE_RUN", date="2026-12-17",
        dose_response=dict(included=include_dose, shrink_fractions=(list(SHRINKS) if include_dose else []), design="10 orbital settings x 8 workloads x 4 assignments; geometry, measured, SPACE and five deterministic duration-haircut arms" if include_dose else "Not included in this event-rate-only follow-up",
            duration_rule="end time shortened from pass start by floor((1-shrink)*geometric duration); all other resources and outcomes fixed"),
        event_rate_stress=dict(target_60min_event_rates=list(TARGET_RATES), design="anchor setting x 8 workloads x 4 assignments; same eight policies",
            reweighting="Within-event and non-event strata, preserve normalized frozen IPCW episode weights and set stratum mass to target rate and its complement"),
        outcomes=list(OUTCOMES),
        interpretation="Post-review controlled stress analyses on an asynchronous Internet-trace/orbit simulation. Reweighting is not a field estimate; no EO RF records are present.")
    dump(protocol_path, protocol)
    contacts = pd.read_csv(ROOT / "results/orbit_refresh_20261213/contacts.csv", dtype={"sat": str})
    pool = prediction_pool()
    profile = pd.read_csv(ROOT / "results/space_measured_bridge_20261216_v2/contact_profiles.csv", dtype={"sat": str})
    tasks = []
    if include_dose:
        for cfg in base.CONFIGS:
            for workload in range(7201, 7209):
                for assignment in range(7201, 7205):
                    tasks.append((cfg, workload, assignment, "dose_response", None))
    anchor = next(c for c in base.CONFIGS if c["name"] == "anchor")
    for target in TARGET_RATES:
        for workload in range(7201, 7209):
            for assignment in range(7201, 7205):
                tasks.append((anchor, workload, assignment, "event_rate_stress", target))
    started = time.perf_counter()
    rows = []
    output = OUT / "runs.csv"
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(contacts, pool, profile)) as p:
        for i, res in enumerate(p.imap(simulate_case, tasks)):
            rows.extend(res)
            if (i + 1) % 25 == 0 or i + 1 == len(tasks):
                pd.DataFrame(rows).to_csv(output, index=False)
                print(f"{i + 1}/{len(tasks)} cases; {len(rows)} policy-runs", flush=True)
    frame = pd.DataFrame(rows)
    frame.groupby(["mode", "target_event_rate", "setting", "arm"], dropna=False)[list(OUTCOMES)+["realized_event_rate"]].mean().reset_index().to_csv(OUT / "means.csv", index=False)
    dump(OUT / "manifest.json", dict(status="EXECUTED", cases=len(tasks), policy_runs=len(frame),
        elapsed_seconds=time.perf_counter()-started, protocol_sha256=sha(protocol_path),
        outputs={name: sha(OUT/name) for name in ("runs.csv", "means.csv")}, claim_boundary=protocol["interpretation"]))
    print(pd.read_csv(OUT / "means.csv").to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
