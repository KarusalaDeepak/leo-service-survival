"""Run the five-level held-out-outcome sensitivity across all ten settings.

This is a controlled mechanism diagnostic: q>0 uses the outcome attached to
the same held-out episode and is not a deployable forecast. The run compares
how that information changes a fixed controller; it does not estimate field
performance.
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
from scipy.stats import t
from threadpoolctl import threadpool_limits

from review_common import ROOT, prediction_pool, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan

OUT = ROOT / "results/forecast_quality_all_settings_20261216_v1"
Q_VALUES = (0.0, 0.25, 0.50, 0.75, 1.0)
METRICS = ("completed", "delivered_percent")
CONTACTS = POOL = None


def init(contacts, pool):
    global CONTACTS, POOL
    CONTACTS, POOL = contacts, pool
    threadpool_limits(1)


def make_contacts(spec, assignment, q_value):
    weights = POOL.sampling_probability.to_numpy(float)
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    population_curve = np.average(
        np.asarray(POOL.frozen_logistic_curve.tolist(), float), axis=0, weights=weights
    )
    contacts, hidden = [], {}
    for row in spec["contacts"]:
        u = int.from_bytes(hashlib.sha256(f"{assignment}:{row['key']}".encode()).digest()[:8], "big") / 2**64
        episode = POOL.iloc[min(int(np.searchsorted(cumulative, u, side="right")), len(POOL) - 1)]
        event_curve = np.ones(12)
        if bool(episode.failure):
            event_curve[np.arange(1, 13) >= int(episode.duration_bins)] = 0.0
        curve = (1.0 - q_value) * population_curve + q_value * event_curve
        if row["link_eligible"]:
            contacts.append(base.q.PublicContact(
                row["key"], row["sat"], row["gs"], row["start"], row["end"],
                row["rate_gb_s"], tuple(curve), tuple(curve)
            ))
        hidden[row["key"]] = (
            row["start"] + 300 * int(episode.duration_bins) if bool(episode.failure) else math.inf
        )
        if not row["link_eligible"]:
            hidden[row["key"]] = row["start"]
    return contacts, hidden


def simulate_case(args):
    cfg, workload, assignment, q_value = args
    spec = base.make_workload(cfg, workload, CONTACTS)
    contacts, hidden = make_contacts(spec, assignment, q_value)
    plan = build_public_reservation_plan(
        spec["tasks"], spec["jobs"], {}, contacts, spec["storage"], load=1.0, overhead=10.0
    )
    result = engine.simulate(
        spec["tasks"], spec["jobs"], {}, contacts, hidden, spec["storage"], "isotonic",
        load=1.0, overhead=10.0, capture_actions=True, residual_rate=0.0,
        reservation_plan=plan, reclaim="observed", planner="rolling", forecast=True, ack_delay=0.0,
    )
    received, done = base.validate(result, spec, contacts, hidden, 0.0, 0.0)
    volume = sum(job["volume"] for job in spec["jobs"])
    return dict(
        setting=cfg["name"], workload=workload, assignment=assignment, q=q_value,
        completed=len(done), delivered_percent=100.0 * sum(received.values()) / volume,
        changed_first_actions=result.get("phase3", {}).get("changed_first_actions", 0),
        decisions=result.get("phase3", {}).get("decisions", 0),
        action_sha256=hashlib.sha256(json.dumps(result["actions"], sort_keys=True).encode()).hexdigest(),
    )


def exact_cluster_signflip(values):
    """Two-sided exact sign-flip p-value across eight workload clusters."""
    values = np.asarray(values, float)
    observed = abs(values.mean())
    signs = np.asarray([[1.0 if (mask >> i) & 1 else -1.0 for i in range(len(values))]
                        for mask in range(1 << len(values))])
    null = np.abs((signs * values).mean(axis=1))
    return float(np.mean(null >= observed - 1e-12))


def holm_adjust(p_values):
    p_values = np.asarray(p_values, float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    n = len(p_values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def summarize(frame):
    rows = []
    rng = np.random.default_rng(20261216)
    for setting, group in frame.groupby("setting", sort=True):
        wide = group.pivot(index=["workload", "assignment"], columns="q", values=list(METRICS))
        workloads = sorted(group.workload.unique())
        assignments = sorted(group.assignment.unique())
        for metric in METRICS:
            for q_value in Q_VALUES[1:]:
                matrix = np.array([
                    [wide.loc[(w, a), (metric, q_value)] - wide.loc[(w, a), (metric, 0.0)]
                     for a in assignments] for w in workloads
                ], dtype=float)
                # Bootstrap workload clusters; assignment rows stay together within each sampled workload.
                draws = np.empty(20000, float)
                for i in range(len(draws)):
                    wi = rng.integers(0, len(workloads), len(workloads))
                    draws[i] = matrix[wi, :].mean()
                cluster_means = matrix.mean(axis=1)
                rows.append(dict(
                    setting=setting, outcome=metric, q=q_value,
                    mean_difference=float(matrix.mean()),
                    lo95=float(np.quantile(draws, 0.025)), hi95=float(np.quantile(draws, 0.975)),
                    exact_cluster_signflip_p=exact_cluster_signflip(cluster_means),
                    paired_cases=int(matrix.size), workload_clusters=len(workloads),
                ))
    out = pd.DataFrame(rows)
    # One family across all ten settings, four nonzero blend levels, and both outcomes.
    out["holm_p_all_settings_outcomes"] = holm_adjust(out.exact_cluster_signflip_p.to_numpy())
    return out


def main(workers=8):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite the frozen protocol: {protocol_path}")
    protocol = dict(
        status="ANALYSIS_PLAN_FROZEN_BEFORE_RUN",
        date="2026-12-16",
        settings=[cfg["name"] for cfg in base.CONFIGS],
        design="10 orbital workload settings x 8 generated workload seeds x 4 hashed episode assignments x 5 blend levels = 1,600 paired controller runs.",
        blend="S_q=(1-q)S_population+qS_event-informed; q in {0, 0.25, 0.50, 0.75, 1}. The event-informed curve uses the held-out episode outcome and is only a mechanism diagnostic.",
        fixed_components="Same episode assignment, hidden event realization, contact set, reservations, CAED/CRR rolling dispatcher, and resource constraints within each paired case.",
        outcomes=list(METRICS),
        inference="Within each setting/outcome, 20,000 workload-cluster bootstrap draws; exact two-sided sign-flip tests over 8 workload-cluster means. Holm correction across all 80 nonzero-q setting/outcome contrasts.",
        interpretation="Do not call q>0 a deployable forecast or independent evidence. Report setting-wise effects and whether adjusted tests support a contrast; do not pool settings to imply a field benefit.",
        exclusions="No tuning, endpoint changes, or outcome-driven parameter changes after this protocol freeze.",
    )
    dump(protocol_path, protocol)
    contacts = pd.read_csv(ROOT / "results/orbit_refresh_20261213/contacts.csv", dtype={"sat": str})
    pool = prediction_pool()
    tasks = [(cfg, workload, assignment, qv)
             for cfg in base.CONFIGS
             for workload in range(7201, 7209)
             for assignment in range(7201, 7205)
             for qv in Q_VALUES]
    started = time.perf_counter()
    rows = []
    run_path = OUT / "runs.csv"
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(contacts, pool)) as workers_pool:
        for i, row in enumerate(workers_pool.imap(simulate_case, tasks)):
            rows.append(row)
            if (i + 1) % 25 == 0 or i + 1 == len(tasks):
                pd.DataFrame(rows).to_csv(run_path, index=False)
                print(f"{i+1}/{len(tasks)} runs", flush=True)
    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    summary.to_csv(OUT / "paired_outcomes.csv", index=False)
    manifest = dict(
        status="EXECUTED_CONTROLLED_HELDOUT_OUTCOME_SENSITIVITY",
        runs=len(frame), settings=int(frame.setting.nunique()), elapsed_seconds=time.perf_counter() - started,
        protocol_sha256=sha(protocol_path),
        output_sha256={name: sha(OUT / name) for name in ("runs.csv", "paired_outcomes.csv")},
        adjusted_significant_contrasts=int((summary.holm_p_all_settings_outcomes < 0.05).sum()),
        claim_boundary=protocol["interpretation"],
    )
    dump(OUT / "manifest.json", manifest)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args().workers)
