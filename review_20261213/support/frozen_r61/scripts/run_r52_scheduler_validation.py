#!/usr/bin/env python3
"""Paired full-trajectory replay of corrected isotonic forecasts.

The workload, assigned measured stops, controller and all outcome definitions
are fixed. Only supplied forecast curves vary. No outcome is a selector input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_deadline_choice as original

ROOT = Path(__file__).resolve().parents[1]
FORECAST_COLUMNS = ("legacy_snapshot", "legacy_native", "stable_native", "stable_snapshot")
BOOTSTRAP_SEED = 705200
BOOTSTRAP_REPETITIONS = 20000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_curve_pool(curves: np.ndarray, rows: int = 208) -> np.ndarray:
    values = np.asarray(curves, dtype=float)
    if values.shape != (rows, 12) or not np.isfinite(values).all():
        raise ValueError("finite twelve-horizon curves required for every pool episode")
    if ((values < 0.) | (values > 1.)).any() or (np.diff(values, axis=1) > 1e-12).any():
        raise ValueError("survival curves must be bounded and nonincreasing")
    return values


def load_curves(path: Path, episode_ids: np.ndarray, legacy_exact: np.ndarray) -> dict[str, np.ndarray]:
    frame = pd.read_csv(path, float_precision="round_trip")
    keys = ["test_row_index", "horizon_bins"]
    if frame.duplicated(keys).any() or not set(FORECAST_COLUMNS).issubset(frame):
        raise ValueError("unique episode/horizon keys and four forecast paths required")
    if set(frame.horizon_bins) != set(range(1, 13)):
        raise ValueError("all twelve horizons required")
    result = {}
    for column in FORECAST_COLUMNS:
        pool = frame.pivot(index="test_row_index", columns="horizon_bins", values=column)
        if not set(episode_ids).issubset(pool.index):
            raise ValueError("missing originally assigned episode")
        result[column] = validate_curve_pool(pool.loc[episode_ids, range(1, 13)].to_numpy(), len(episode_ids))
    # A recomputed frozen fallback can differ by one ULP from the parsed archive.
    # Keep the exact archived baseline for the outcome-reproduction check.
    np.testing.assert_allclose(result["legacy_snapshot"], legacy_exact, atol=1e-15, rtol=0)
    result["legacy_snapshot"] = legacy_exact.copy()
    return result


def simulate_request(payload_s: float, deadline_s: float, frozen: np.ndarray,
                     forecast: np.ndarray, hidden_stops: np.ndarray) -> dict:
    """Replay a single fixed public request with simulator-private stop labels."""
    frozen = validate_curve_pool(frozen, 4)
    forecast = validate_curve_pool(forecast, 4)
    hidden_stops = np.asarray(hidden_stops, dtype=float)
    if hidden_stops.shape != (4,) or np.isnan(hidden_stops).any() or (hidden_stops < 0).any():
        raise ValueError("four nonnegative assigned stop times required")
    if not np.isfinite([payload_s, deadline_s]).all() or payload_s <= 0 or deadline_s <= 10:
        raise ValueError("positive public payload and feasible deadline required")
    amount = float(payload_s) * .001
    tasks = {"req": {"priority": 1, "atoms": [{"volume": amount}]}}
    jobs = [dict(id="q", task="req", sat="s", ready=0, deadline=float(deadline_s), priority=1, volume=amount)]
    contacts = [original.q.PublicContact(str(i), "s", str(i), 0, float(deadline_s), .001,
                                         tuple(frozen[i]), tuple(forecast[i])) for i in range(4)]
    hidden = {str(i): float(hidden_stops[i]) for i in range(4)}
    original.q.STOP_OFFSET = 0
    return original.q.simulate(tasks, jobs, {}, contacts, hidden, {"s": 2.}, "isotonic",
                               load=1., overhead=10., capture_actions=True)


def canonical_trace(result: dict) -> str:
    """Include all selected actions and later acknowledgement information."""
    return json.dumps({"actions": result["actions"], "acknowledgements": result["acknowledgements"]},
                      sort_keys=True, separators=(",", ":"), allow_nan=False)


def request_record(result: dict, payload_s: float) -> dict:
    actions = result["actions"]
    if not actions or actions[0][0] != 0:
        raise AssertionError("expected a feasible initial action at time zero")
    amount = float(payload_s) * .001
    return dict(completed=int(result["request_count_completed"]), requested_gb=amount,
                delivered_gb=float(result["goodput"] * amount), occupied_s=float(result["occupied_seconds"]),
                first_receiver=int(actions[0][2]), first_chunk_s=float(actions[0][3]),
                receivers_used=len({a[2] for a in actions}), chunks=int(result["chunks"]),
                stalled_acks=int(result["stalled_acks"]), recovery_starts=int(result["recovery_starts"]),
                action_count=len(actions), acknowledgement_count=len(result["acknowledgements"]),
                trace_sha256=hashlib.sha256(canonical_trace(result).encode()).hexdigest(),
                frozen_score_ties=int(result["frozen_score_ties"]), isotonic_score_ties=int(result["isotonic_score_ties"]),
                comparison_states=int(result["comparison_states"]))


def paired_completion_interval(frame: pd.DataFrame, left: str, right: str) -> dict:
    counts = frame.groupby(["batch", "arm"]).completed.sum().unstack()
    if len(counts) != 40 or counts[[left, right]].isna().any().any():
        raise ValueError("forty complete paired batches required")
    delta = (counts[left] - counts[right]).to_numpy(float)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = rng.integers(0, 40, (BOOTSTRAP_REPETITIONS, 40))
    interval = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    return dict(contrast=f"{left} minus {right}", difference_per_100=float(delta.mean()),
                lower=float(interval[0]), upper=float(interval[1]), paired_batches=40,
                bootstrap_repetitions=BOOTSTRAP_REPETITIONS, bootstrap_seed=BOOTSTRAP_SEED)


def check_archived_record(record: dict, archived: pd.Series) -> None:
    for column in ("completed", "first_receiver", "receivers_used"):
        if record[column] != int(archived[column]):
            raise AssertionError(f"legacy outcome mismatch: {column}")
    for column in ("requested_gb", "delivered_gb", "occupied_s"):
        np.testing.assert_allclose(record[column], float(archived[column]), rtol=0, atol=1e-11,
                                   err_msg=f"legacy outcome mismatch: {column}")


def plot_results(output: Path, summary: pd.DataFrame, changes: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained")
    names = ["legacy_snapshot", "stable_native", "stable_snapshot"]
    x = np.arange(3)
    values = summary.set_index("arm").loc[names, "on_time_pct"]
    axes[0].plot(x, values, "o", color="#235777")
    for i, value in enumerate(values):
        axes[0].annotate(f"{value:.3f}", (i, value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axes[0].set_xticks(x, ["Archived step", "Corrected\nnative", "Corrected\nserialized"])
    axes[0].set_ylabel("Completed requests (%)")
    axes[0].set_ylim(min(values)-.15, max(values)+.2)
    axes[0].set_title("(a) Same 4,000 complete trajectories")
    primary = changes[changes.comparison.eq("stable_native_vs_legacy_snapshot")].iloc[0]
    axes[1].bar(["Initial\naction", "Full action/\nACK trace", "Completion"],
                [primary.changed_initial_actions, primary.changed_traces, primary.changed_completion_outcomes], color="#235777")
    axes[1].set_ylabel("Requests with a change")
    axes[1].set_title("(b) Corrected versus archived")
    if max(primary.changed_initial_actions, primary.changed_traces, primary.changed_completion_outcomes) == 0:
        axes[1].set_ylim(0, 1)
        axes[1].set_yticks([0, 1])
        axes[1].text(.5, .55, "No changed choices, traces\nor completion outcomes", transform=axes[1].transAxes,
                     ha="center", va="center", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"fig_r52_scheduler_validation.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(curves_path: Path, output: Path) -> None:
    # CI seed, comparator, metrics and complete workload are declared before
    # reading corrected predictions or evaluating outcomes (protocol document).
    output.mkdir(parents=True, exist_ok=False)
    last, _, archived_curves = original.snapshots()
    ids = last.test_row_index.to_numpy(int)
    pools = load_curves(curves_path, ids, archived_curves[1])
    stops = np.where(last.observed_survival_target.eq(1), np.inf, last.duration_bins.to_numpy(float) * 300.)
    positions = {int(i): j for j, i in enumerate(ids)}
    workload_path = ROOT / "results/deadline_choice/workloads.csv"
    outcomes_path = ROOT / "results/deadline_choice/outcomes.csv.gz"
    workloads = pd.read_csv(workload_path)
    canonical = pd.read_csv(outcomes_path).set_index(["batch", "request", "arm"])
    if len(workloads) != 4000 or workloads.duplicated(["batch", "request"]).any():
        raise ValueError("the complete original 4,000-request workload is required")
    if not (workloads.groupby("batch").size().eq(100).all() and workloads.batch.nunique() == 40):
        raise ValueError("the original forty batches of one hundred requests are required")
    outcomes, actions, acknowledgements = [], [], []
    for number, row in workloads.iterrows():
        assigned = [positions[int(row[f"episode_receiver_{i}"])] for i in range(4)]
        frozen = archived_curves[0][assigned]
        hidden = stops[assigned]
        for arm in FORECAST_COLUMNS:
            result = simulate_request(float(row.payload_s), float(row.deadline_s), frozen, pools[arm][assigned], hidden)
            record = request_record(result, float(row.payload_s))
            if arm == "legacy_snapshot":
                check_archived_record(record, canonical.loc[(int(row.batch), int(row.request), "isotonic")])
            outcomes.append(dict(workload_index=number, batch=int(row.batch), request=int(row.request), arm=arm, **record))
            for index, action in enumerate(result["actions"]):
                actions.append(dict(workload_index=number, arm=arm, action_index=index, start_s=action[0],
                                    receiver=int(action[2]), duration_s=action[3]))
            for index, ack in enumerate(result["acknowledgements"]):
                acknowledgements.append(dict(workload_index=number, arm=arm, acknowledgement_index=index, **ack))
        if number % 500 == 0:
            print(f"Validated full request trajectory {number+1}/4000", flush=True)
    frame = pd.DataFrame(outcomes)
    changes = []
    for left, right in (("stable_native", "legacy_snapshot"), ("stable_snapshot", "stable_native"),
                        ("legacy_native", "legacy_snapshot")):
        a = frame[frame.arm.eq(left)].set_index("workload_index")
        b = frame[frame.arm.eq(right)].set_index("workload_index")
        receiver = a.first_receiver.ne(b.first_receiver)
        chunk = np.abs(a.first_chunk_s-b.first_chunk_s) > 1e-8
        changes.append(dict(comparison=f"{left}_vs_{right}", requests=len(a),
                            changed_first_receivers=int(receiver.sum()), changed_first_chunks=int(chunk.sum()),
                            changed_initial_actions=int((receiver | chunk).sum()),
                            changed_traces=int(a.trace_sha256.ne(b.trace_sha256).sum()),
                            changed_completion_outcomes=int(a.completed.ne(b.completed).sum()),
                            newly_completed=int(((a.completed==1)&(b.completed==0)).sum()),
                            newly_missed=int(((a.completed==0)&(b.completed==1)).sum()),
                            maximum_delivered_gb_change=float(np.max(np.abs(a.delivered_gb-b.delivered_gb))),
                            maximum_occupied_seconds_change=float(np.max(np.abs(a.occupied_s-b.occupied_s)))))
    changes = pd.DataFrame(changes)
    # Stability is measured, never manufactured by relaxing the action identity.
    stability = changes[changes.comparison.eq("stable_snapshot_vs_stable_native")].iloc[0]
    corrected_vs_legacy = changes[changes.comparison.eq("stable_native_vs_legacy_snapshot")].iloc[0]
    summary = frame.groupby("arm", sort=False).agg(
        completions=("completed", "sum"), on_time_pct=("completed", "mean"), requested_gb=("requested_gb", "sum"),
        delivered_gb=("delivered_gb", "sum"), occupied_s=("occupied_s", "sum"), chunks=("chunks", "sum"),
        stalled_acks=("stalled_acks", "sum"), recoveries=("recovery_starts", "sum"),
        selector_comparison_states=("comparison_states", "sum"), isotonic_score_ties=("isotonic_score_ties", "sum")).reset_index()
    summary["on_time_pct"] *= 100.
    summary["delivered_volume_pct"] = 100.*summary.delivered_gb/summary.requested_gb
    interval = paired_completion_interval(frame, "stable_native", "legacy_snapshot")
    for name, data in (("request_outcomes", frame), ("action_traces", pd.DataFrame(actions)),
                       ("acknowledgement_traces", pd.DataFrame(acknowledgements)),
                       ("summary", summary), ("paired_changes", changes), ("completion_contrast", pd.DataFrame([interval]))):
        data.to_csv(output/f"{name}.csv", index=False)
    plot_results(output, summary, changes)
    report = dict(requests=4000, arms=list(FORECAST_COLUMNS), full_simulation_runs=len(frame),
                  original_outcome_records_reproduced=4000, original_outcome_fields_checked=["completed","requested_gb","delivered_gb","occupied_s","first_receiver","receivers_used"],
                  corrected_native_snapshot_changed_initial_actions=int(stability.changed_initial_actions),
                  corrected_native_snapshot_changed_full_traces=int(stability.changed_traces),
                  corrected_native_snapshot_changed_completion_outcomes=int(stability.changed_completion_outcomes),
                  corrected_legacy_changed_initial_actions=int(corrected_vs_legacy.changed_initial_actions),
                  corrected_legacy_changed_full_traces=int(corrected_vs_legacy.changed_traces),
                  corrected_legacy_changed_completion_outcomes=int(corrected_vs_legacy.changed_completion_outcomes),
                  corrected_native_snapshot_max_pool_probability_difference=float(np.max(np.abs(pools["stable_native"]-pools["stable_snapshot"]))),
                  action_decisions_per_arm=summary.set_index("arm").chunks.astype(int).to_dict(),
                  completion_contrast=interval,
                  input_hashes={str(p.relative_to(ROOT)):sha256(p) for p in (curves_path, workload_path, outcomes_path, original.INPUT, original.CAL/"forward_coefficients.csv", original.CAL/"horizon_scores.csv")},
                  code_hashes={str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),Path(original.__file__),Path(original.q.__file__),Path(original.q.r30.__file__))},
                  limits=["Same previously inspected, assigned WetLinks episode pool and artificial receiver workload; no independent campaign.",
                          "Full trajectories of these isolated requests are replayed; results do not establish robustness for other workloads.",
                          "Only forecasts change; actual assigned stops, alarms, ACK rules and the original selector remain fixed.",
                          "Bootstrap intervals resample the forty original paired simulation batches, not missions or telemetry acquisitions.",
                          "The corrected calibration is evaluated retrospectively; no model/setting was selected for favorable completion outcomes."])
    (output/"manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(summary.to_string(index=False), flush=True)
    print(changes.to_string(index=False), flush=True)
    print(json.dumps(interval), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.curves.resolve(), args.output.resolve())
