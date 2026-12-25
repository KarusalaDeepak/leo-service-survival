"""Rolling-controller bridge for score-grid/chunk mechanism checks.

This exploratory, paired rerun reuses the Paper 4 anchor workload and
assignment pool. It is not an independent mission or RF validation.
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

HERE = Path(__file__).resolve()
PACKAGE = HERE.parents[1]
from review_common import ROOT, prediction_pool, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan

OUT = PACKAGE / "results/rolling_mechanism_bridge_20261218_v1"
CONTACTS = POOL = PROFILE = None
METRICS = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")
ARMS = {
    "geometry_rolling": dict(curve="geometry", forecast=False, options={}),
    "geometry_cap_300": dict(curve="geometry", forecast=False,
                              options={"max_chunk_s": 300.}),
    "space_step_300": dict(curve="space", forecast=True, options={}),
    "space_step_600": dict(curve="space_600", forecast=True,
                            options={"step_s": 600., "first_boundary_s": 600.}),
    "space_linear_300": dict(curve="space", forecast=True, options={"interpolation": "linear"}),
    "measured_step_300": dict(curve="measured", forecast=True, options={}),
    "measured_linear_300": dict(curve="measured", forecast=True,
                                 options={"interpolation": "linear"}),
}


def init(contacts, pool, profile):
    global CONTACTS, POOL, PROFILE
    CONTACTS, POOL, PROFILE = contacts, pool, profile
    base.init(contacts, pool)


def curve600(curve):
    # Re-sample a 300-s step curve at 600, 1200, ... s. The engine's 600-s
    # first boundary is supplied separately through rolling_options.
    return tuple(float(curve[min(2 * i + 1, len(curve) - 1)]) for i in range(6))


def simulate_case(task):
    workload, assignment = task
    cfg = next(c for c in base.CONFIGS if c["name"] == "anchor")
    spec = base.make_workload(cfg, workload, CONTACTS)
    probabilities = POOL.sampling_probability.to_numpy(float)
    cumulative = np.cumsum(probabilities)
    cumulative[-1] = 1.
    profile_by_key = {str(r["key"]): r for r in PROFILE.to_dict("records")}
    rows = []
    for name, arm in ARMS.items():
        contacts, hidden = [], {}
        for row in spec["contacts"]:
            key = str(row["key"])
            u = int.from_bytes(hashlib.sha256(f"{assignment}:{key}".encode()).digest()[:8], "big") / 2**64
            ep = POOL.iloc[min(int(np.searchsorted(cumulative, u, side="right")), len(POOL) - 1)]
            profile = profile_by_key[key]
            if arm["curve"] == "geometry":
                curve = tuple([1.] * 12)
            elif arm["curve"] == "space":
                curve = tuple(json.loads(profile["assumed_curve"]))
            elif arm["curve"] == "space_600":
                curve = curve600(json.loads(profile["assumed_curve"]))
            else:
                curve = tuple(ep.frozen_logistic_curve)
            if row["link_eligible"]:
                contacts.append(base.q.PublicContact(key, row["sat"], row["gs"], row["start"], row["end"],
                                                     row["rate_gb_s"], curve, curve))
                hidden[key] = row["start"] + 300 * int(ep.duration_bins) if ep.failure else math.inf
            else:
                hidden[key] = row["start"]

        plan = build_public_reservation_plan(spec["tasks"], spec["jobs"], {}, contacts,
                                             spec["storage"], load=1., overhead=10.)
        started = time.perf_counter()
        result = engine.simulate(spec["tasks"], spec["jobs"], {}, contacts, hidden, spec["storage"],
            "isotonic", load=1., overhead=10., capture_actions=True, residual_rate=0.,
            reservation_plan=plan, reclaim="observed", planner="rolling", forecast=arm["forecast"],
            ack_delay=0., rolling_options=arm["options"])
        runtime = time.perf_counter() - started
        received, done = base.validate(result, spec, contacts, hidden, 0., 0.)
        high = {j["id"] for j in spec["jobs"] if j["priority"] >= 8}
        total = sum(j["volume"] for j in spec["jobs"])
        high_total = sum(j["volume"] for j in spec["jobs"] if j["id"] in high)
        action_chunks = [float(x[3]) for x in result["actions"]]
        rows.append(dict(workload=workload, assignment=assignment, arm=name,
            completed=len(done), high_completed=len(high & set(done)),
            delivered_percent=100. * sum(received.values()) / total,
            high_delivered_percent=100. * sum(received[j] for j in high) / high_total if high_total else 0.,
            action_count=len(result["actions"]), mean_chunk_s=float(np.mean(action_chunks)) if action_chunks else 0.,
            median_chunk_s=float(np.median(action_chunks)) if action_chunks else 0., runtime_s=runtime,
            action_sha256=hashlib.sha256(json.dumps(result["actions"], sort_keys=True).encode()).hexdigest()))
    return rows


def summarize(frame, draws=50000):
    rng = np.random.default_rng(20261218)
    intervals = []
    indexed = {arm: frame[frame.arm.eq(arm)].set_index(["workload", "assignment"])
               for arm in ARMS}
    comparisons = [(arm, "geometry_rolling") for arm in ARMS if arm != "geometry_rolling"]
    comparisons += [
        ("space_step_300", "geometry_cap_300"),
        ("space_step_300", "space_step_600"),
        ("space_step_300", "space_linear_300"),
        ("space_step_300", "measured_step_300"),
        ("measured_linear_300", "measured_step_300"),
    ]
    keys = list(indexed["geometry_rolling"].index)
    for arm, comparator in comparisons:
        other = indexed[arm]
        base_rows = indexed[comparator]
        for metric in METRICS:
            diffs = np.array([other.loc[k, metric] - base_rows.loc[k, metric] for k in keys], float)
            boots = np.mean(diffs[rng.integers(0, len(diffs), size=(draws, len(diffs)))], axis=1)
            intervals.append(dict(arm=arm, comparator=comparator, outcome=metric,
                mean_difference=float(diffs.mean()), lo95=float(np.quantile(boots, .025)),
                hi95=float(np.quantile(boots, .975)), paired_cases=len(diffs),
                interval="pointwise percentile paired bootstrap over 32 workload-assignment pairs"))
    return pd.DataFrame(intervals)


def main(workers=4):
    protocol = OUT / "protocol.md"
    if not protocol.exists():
        raise FileNotFoundError("Freeze protocol.md before execution")
    results = OUT / "results"
    results.mkdir(exist_ok=False)
    contacts = pd.read_csv(ROOT / "results/orbit_refresh_20261213/contacts.csv", dtype={"sat": str})
    pool = prediction_pool()
    profile = pd.read_csv(ROOT / "results/space_measured_bridge_20261216_v2/contact_profiles.csv", dtype={"sat": str})
    tasks = [(w, a) for w in range(7201, 7209) for a in range(7201, 7205)]
    started = time.perf_counter()
    rows = []
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(contacts, pool, profile)) as p:
        for i, batch in enumerate(p.imap(simulate_case, tasks), 1):
            rows.extend(batch)
            if i % 4 == 0 or i == len(tasks):
                pd.DataFrame(rows).to_csv(results / "runs.csv", index=False)
                print(f"{i}/{len(tasks)} paired cases; {len(rows)} controller-runs", flush=True)
    frame = pd.DataFrame(rows)
    frame.groupby("arm")[list(METRICS) + ["action_count", "mean_chunk_s", "median_chunk_s"]].mean().reset_index().to_csv(results / "means.csv", index=False)
    summarize(frame).to_csv(results / "paired_intervals.csv", index=False)
    dump(results / "manifest.json", dict(status="EXECUTED", cases=len(tasks), runs=len(frame), arms=len(ARMS),
        elapsed_seconds=time.perf_counter() - started, protocol_sha256=sha(protocol),
        code_sha256=sha(Path(__file__)), controller_sha256=sha(HERE.parent / "review_rolling_planner.py"),
        engine_sha256=sha(HERE.parent / "review_scheduler.py"),
        output_hashes={f: sha(results / f) for f in ("runs.csv", "means.csv", "paired_intervals.csv")},
        scope="Exploratory asynchronous WetLinks/orbit simulation; not independent mission or EO RF evidence."))
    print(pd.read_csv(results / "means.csv").to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
