#!/usr/bin/env python3
"""Paired R47 replay: only the isotonic forecast curves change (local R53)."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import replace
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_r47_selection_patterns as panel
from run_r52_scheduler_validation import canonical_trace, load_curves
from audit_r48_supplement import crossed

q = panel.q
ROOT = q.ROOT
VARIANTS = ("legacy_snapshot", "stable_native", "stable_snapshot")
KEYS = ["seed", "law", "pattern", "policy"]
METRICS = ["completed", "goodput", "occupied_seconds"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_context() -> dict:
    """Rebuild the original R47 scaffold, controls and keyed corrected pool."""
    pred = ROOT/"results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
    overlay = q.r30.PAPER3/"data/external/eos_bench/eos_s1_overlay.json"
    forecast = ROOT/"results/r52_stable_isotonic/forecast_curves.csv"
    frame, _, _ = q.r30.calibrate_and_score(q.r30.load_frozen_predictions(pred))
    frame, _ = panel.base.refit(frame, panel.base.tune(frame).iloc[0].c)
    ev = frame[frame.analysis_block.isin(q.r30.EVALUATION_BLOCKS)&frame.horizon_bins.eq(12)].sort_values("test_row_index")
    known, y, w = q.r30.ipcw_survival_targets(ev, 12)
    pool = q.r32.add_frozen_curves(frame, 12)
    assert list(pool.test_row_index) == list(ev[known].test_row_index) and len(pool)==208 and len(ev)==383
    weights = w[known]/w[known].sum()
    surplus = np.maximum(weights-1./len(pool), 0.)
    np.testing.assert_allclose(np.minimum(weights, 1./len(pool))+surplus, weights)
    residual = np.cumsum(surplus/surplus.sum()); residual[-1] = 1.
    controls = {p:panel.base.curves(frame, p) for p in ("recent_rate", "forward_logistic")}
    rows = [(not bool(r.observed_survival_target), int(r.duration_bins), r.curve_frozen_logistic,
             r.curve_temporal_isotonic, controls["recent_rate"][r.test_row_index],
             controls["forward_logistic"][r.test_row_index]) for r in pool.itertuples()]
    pools = load_curves(forecast, pool.test_row_index.to_numpy(int), np.array([r[3] for r in rows]))
    instance, tasks, jobs, fixed, contacts, _ = q.make_inputs(overlay, frame, 0)
    contacts = [replace(c, rate_gb_s=c.rate_gb_s*.0045) for c in contacts]
    masks, info = panel.geometry(contacts, jobs)
    archive = json.loads((ROOT/"results/r47_sensitivity/manifest.json").read_text())
    assert set(info) == set(archive["masks"])
    for name, mask in info.items():
        old = archive["masks"][name]
        assert mask["keys"] == old["keys"] and mask["contacts"] == old["contacts"], "geometry changed"
        np.testing.assert_allclose(mask["upper_gb"], old["upper_gb"], atol=1e-12, rtol=0)
    return dict(tasks=tasks, jobs=jobs, fixed=fixed, storage=instance["storage"], contacts=contacts,
                masks=masks, mask_info=info, rows=rows, weights=weights, residual=residual,
                forecast_pools=pools, episode_ids=pool.test_row_index.to_numpy(int),
                provenance={str(pred.relative_to(ROOT)):sha256(pred), "paper3/eos_s1_overlay.json":sha256(overlay), str(forecast.relative_to(ROOT)):sha256(forecast)},
                uniform_failure_mass=float((1-y[known]).mean()), weighted_failure_mass=float(weights@(1-y[known])))


def build_assignment(context: dict, seed: int, law: str, variant: str = "legacy_snapshot") -> tuple[list, dict]:
    """Only the simulator receives hidden stops; contacts contain public forecasts."""
    if law not in ("uniform", "ipcw") or variant not in VARIANTS:
        raise ValueError("unknown assignment law or forecast variant")
    z = ("uniform", "ipcw").index(law)
    contacts, hidden = [], {}
    for c in context["contacts"]:
        ix = panel.assignment(seed, c, context["weights"], context["residual"])[z]
        failed, step, frozen, *_ = context["rows"][ix]
        hidden[c.key] = c.start+step*300 if failed else float("inf")
        contacts.append(replace(c, frozen=frozen, isotonic=tuple(context["forecast_pools"][variant][ix])))
    return contacts, hidden


def request_outcomes(result: dict, context: dict, load: float) -> dict:
    """Associate ACKs with active contact actions, then recover task delivery."""
    queues = defaultdict(deque)
    for start, job, contact, duration in result["actions"]:
        queues[contact].append((start, job))
    delivered = defaultdict(float)
    for ack in result["acknowledgements"]:
        if not queues[ack["contact"]]:
            raise AssertionError("ACK without action")
        start, job = queues[ack["contact"]].popleft()
        assert start < ack["time"]
        delivered[job] += ack["acknowledged_bytes"]
    assert not any(queues.values()), "action without ACK"
    task_bytes, task_done = defaultdict(float), defaultdict(list)
    for job in context["jobs"]:
        amount = delivered[job["id"]]
        task_bytes[job["task"]] += amount
        task_done[job["task"]].append(job["volume"]*load-amount <= 1e-7)
    records = {str(t):dict(delivered_gb=task_bytes[t], completed=bool(task_done[t]) and all(task_done[t]))
               for t in context["tasks"]}
    assert sum(r["completed"] for r in records.values()) == result["request_count_completed"]
    requested = sum(a["volume"] for t in context["tasks"].values() for a in t["atoms"])*load
    np.testing.assert_allclose(sum(r["delivered_gb"] for r in records.values()), result["goodput"]*requested, atol=1e-10, rtol=0)
    return records


def outcome_record(result: dict, context: dict, load: float) -> dict:
    record = dict(completed=int(result["request_count_completed"]), goodput=float(result["goodput"]),
                  occupied_seconds=float(result["occupied_seconds"]), chunks=int(result["chunks"]),
                  stalled_acks=int(result["stalled_acks"]), recovery_starts=int(result["recovery_starts"]))
    if "actions" in result:
        record.update(trace_sha256=hashlib.sha256(canonical_trace(result).encode()).hexdigest(),
                      action_count=len(result["actions"]), acknowledgement_count=len(result["acknowledgements"]))
    return record


def simulate_with_exact_actions(context: dict, contacts: list, hidden: dict, load: float = 1.3,
                                policy: str = "isotonic") -> dict:
    """Observe unchanged selector returns, avoiding the engine log's rounding."""
    original = q.select_action
    actions = []

    def observe(job, contacts, now, busy, blocked, fixed, policy, overhead, info=None, diagnostic=None):
        choice = original(job, contacts, now, busy, blocked, fixed, policy, overhead, info, diagnostic)
        if choice is not None:
            contact, duration = choice
            actions.append((now, job["id"], contact.key, duration))
        return choice

    q.select_action = observe
    try:
        result = q.simulate(context["tasks"], context["jobs"], context["fixed"], contacts, hidden,
                            context["storage"], policy, load, 10, capture_actions=True)
    finally:
        q.select_action = original
    assert [(t, j, c, round(d, 6)) for t, j, c, d in actions] == result["actions"]
    result["actions"] = actions
    return result


def run_paired_cell(context: dict, seed: int, law: str, pattern: str, load: float = 1.3,
                    variants: tuple = VARIANTS) -> tuple[list[dict], dict]:
    """Reusable complete trajectory replay, preserving ordinary selector/engine."""
    records, traces = [], {}
    q.STOP_OFFSET = 0
    for variant in variants:
        contacts, hidden = build_assignment(context, seed, law, variant)
        contacts = [c for c in contacts if c.key in context["masks"][pattern]]
        result = simulate_with_exact_actions(context, contacts, hidden, load)
        records.append(dict(seed=seed, law=law, pattern=pattern, policy="isotonic", variant=variant,
                            **outcome_record(result, context, load)))
        traces[variant] = dict(actions=result["actions"], acknowledgements=result["acknowledgements"],
                               requests=request_outcomes(result, context, load))
    return records, traces


def compare_traces(left: dict, right: dict) -> dict:
    """Compare full traces and their first divergence, never zip divergent tails."""
    a, b = left["actions"], right["actions"]
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    aa, bb = left["acknowledgements"], right["acknowledgements"]
    ap = 0
    while ap < min(len(aa), len(bb)) and aa[ap] == bb[ap]:
        ap += 1
    la = a[prefix] if prefix < len(a) else None
    rb = b[prefix] if prefix < len(b) else None
    first_a, first_b = (a[0] if a else None), (b[0] if b else None)
    changed_tasks = [k for k in left["requests"] if left["requests"][k]["completed"] != right["requests"][k]["completed"]]
    return dict(changed_trace=(a != b or aa != bb), changed_action_trace=a != b, changed_ack_trace=aa != bb,
                common_action_prefix=prefix, common_ack_prefix=ap,
                left_action_tail=len(a)-prefix, right_action_tail=len(b)-prefix,
                changed_initial_action=first_a != first_b,
                changed_initial_receiver=(None if first_a is None else first_a[2]) != (None if first_b is None else first_b[2]),
                changed_initial_chunk=(None if first_a is None else first_a[3]) != (None if first_b is None else first_b[3]),
                first_divergent_left_action=json.dumps(la), first_divergent_right_action=json.dumps(rb),
                changed_request_completion_identities=len(changed_tasks),
                newly_completed=sum(left["requests"][k]["completed"] for k in changed_tasks),
                newly_missed=sum(right["requests"][k]["completed"] for k in changed_tasks),
                maximum_request_delivered_change=max(abs(left["requests"][k]["delivered_gb"]-right["requests"][k]["delivered_gb"]) for k in left["requests"]))


def _init(context: dict) -> None:
    global SHARED
    SHARED = context
    q.STOP_OFFSET = 0
    threadpool_limits(1)


def _seed(seed: int) -> tuple[list, list, list]:
    context = SHARED
    records, differences, traces = [], [], []
    for law in ("uniform", "ipcw"):
        ordinary, hidden = build_assignment(context, seed, law)
        z = ("uniform", "ipcw").index(law)
        catalogs = {p:ordinary for p in q.POLICIES}
        for p, column in (("recent_rate", 4), ("forward_logistic", 5)):
            catalogs[p] = [replace(c, isotonic=context["rows"][panel.assignment(seed, c, context["weights"], context["residual"])[z]][column]) for c in ordinary]
        for pattern, keys in context["masks"].items():
            for policy in panel.ARMS:
                if policy == "isotonic":
                    continue
                result = q.simulate(context["tasks"], context["jobs"], context["fixed"],
                                    [c for c in catalogs[policy] if c.key in keys], hidden, context["storage"],
                                    policy if policy in q.POLICIES else "isotonic", 1.3, 10)
                records.append(dict(seed=seed, law=law, pattern=pattern, policy=policy,
                                    variant="legacy_snapshot", **outcome_record(result, context, 1.3)))
            paired, trace = run_paired_cell(context, seed, law, pattern)
            records.extend(paired)
            for variant in VARIANTS:
                traces.append(dict(seed=seed, law=law, pattern=pattern, variant=variant, **trace[variant]))
            for left, right in (("stable_native", "legacy_snapshot"), ("stable_snapshot", "stable_native")):
                differences.append(dict(seed=seed, law=law, pattern=pattern, comparison=f"{left}_vs_{right}",
                                        **compare_traces(trace[left], trace[right])))
    return records, differences, traces


def check_archive(frame: pd.DataFrame) -> pd.DataFrame:
    baseline = frame[frame.variant.eq("legacy_snapshot")]
    archived = pd.read_csv(ROOT/"results/r47_sensitivity/runs.csv")
    a, b = baseline.set_index(KEYS).sort_index(), archived.set_index(KEYS).sort_index()
    assert len(a)==5280 and a.index.equals(b.index)
    np.testing.assert_allclose(a[METRICS], b[METRICS], rtol=0, atol=1e-7)
    panel.check_anchors(baseline)
    deltas = a[METRICS]-b[METRICS]
    return deltas.reset_index()


def contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    corrected = pd.concat([frame[~frame.policy.eq("isotonic")], frame[frame.variant.eq("stable_native")]])
    output = crossed(corrected)
    means = corrected.groupby(["pattern", "law", "policy"])[["completed", "goodput"]].mean().reset_index()
    for i, row in output.iterrows():
        wide = means[(means.law==row.law)&means.pattern.str.startswith("new")].pivot(index="pattern", columns="policy", values=row.metric)
        delta = (wide.isotonic-wide[row.reference])*(100 if row.metric=="goodput" else 1)
        output.loc[i, ["minimum", "maximum", "lower", "tied", "higher"]] = [delta.min(), delta.max(), (delta < -1e-10).sum(), (delta.abs() <= 1e-10).sum(), (delta > 1e-10).sum()]
    # Apply the identical crossed protocol to corrected minus legacy isotonic.
    paired = frame[frame.policy.eq("isotonic") & frame.variant.isin(("legacy_snapshot", "stable_native"))].copy()
    paired["policy"] = np.where(paired.variant.eq("stable_native"), "isotonic", "legacy")
    paired = pd.concat([paired, paired[paired.policy.eq("legacy")].assign(policy="edf"), paired[paired.policy.eq("legacy")].assign(policy="frozen")])
    change = crossed(paired)
    change = change[change.reference.eq("edf")].copy(); change["reference"] = "legacy_isotonic"
    return pd.concat([output, change], ignore_index=True)


def run(output: Path, workers: int = 2) -> None:
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    context = build_context()
    records, differences = [], []
    with gzip.open(output/"full_traces.jsonl.gz", "wt", encoding="utf-8") as trace_file:
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(context,)) as pool:
            for seed, (part, changed, traces) in enumerate(pool.imap(_seed, range(20))):
                records.extend(part); differences.extend(changed)
                for trace in traces:
                    trace_file.write(json.dumps(trace, separators=(",", ":"), allow_nan=False)+"\n")
                print(f"validated paired assignment {seed+1}/20; elapsed {time.monotonic()-start:.1f}s", flush=True)
    frame, differences = pd.DataFrame(records), pd.DataFrame(differences)
    assert len(frame)==7040 and len(differences)==1760
    archive_check = check_archive(frame)
    for name, value in (("runs", frame), ("trace_comparisons", differences), ("archive_differences", archive_check), ("contrasts", contrasts(frame))):
        value.to_csv(output/f"{name}.csv", index=False)
    means = frame.groupby(["law", "pattern", "policy", "variant"])[METRICS].mean().reset_index()
    means.to_csv(output/"pattern_means.csv", index=False)
    forecast_checks = []
    for left, right in (("stable_native", "legacy_snapshot"), ("stable_snapshot", "stable_native")):
        delta = context["forecast_pools"][left]-context["forecast_pools"][right]
        for horizon in range(12):
            forecast_checks.append(dict(comparison=f"{left}_vs_{right}", horizon_bins=horizon+1,
                                        changed_episodes=int(np.count_nonzero(delta[:, horizon])),
                                        mean_absolute_probability_change=float(np.abs(delta[:, horizon]).mean()),
                                        maximum_absolute_probability_change=float(np.abs(delta[:, horizon]).max())))
    pd.DataFrame(forecast_checks).to_csv(output/"forecast_pool_diagnostics.csv", index=False)
    manifest = dict(simulation_runs=7040, original_cells_verified=5280, original_anchor_cells_verified=240,
                    corrected_isotonic_cells=880, numerical_precision_cells=880,
                    masks=context["mask_info"], episode_ids=context["episode_ids"].tolist(),
                    uniform_failure_mass=context["uniform_failure_mass"], weighted_failure_mass=context["weighted_failure_mass"],
                    forecast_native_snapshot_max_difference=float(np.max(np.abs(context["forecast_pools"]["stable_native"]-context["forecast_pools"]["stable_snapshot"]))),
                    input_hashes=context["provenance"],
                    bootstrap=dict(seed=48047, repetitions=20000, unit="20 masks x 20 seeds, paired product-multinomial"),
                    code_hashes={str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__), Path(panel.__file__), Path(q.__file__), Path(panel.base.__file__), Path(q.r30.__file__), Path(q.r32.__file__), Path(panel.base.refit.__code__.co_filename), ROOT/"scripts/run_r52_scheduler_validation.py", ROOT/"scripts/audit_r48_supplement.py", ROOT/"docs/r53_scarce_protocol.md")})
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    (output/"runtime.log").write_text(f"Elapsed seconds: {time.monotonic()-start:.3f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.output, args.workers)
