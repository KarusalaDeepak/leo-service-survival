"""Paired E2 anchor sensitivity to the declared per-chunk setup overhead.

This post hoc diagnostic reuses the same 32 workload/episode-assignment pairs,
contacts and hidden outcomes for geometry, measured and SPACE arms at each
setup value. It tests whether the extra shorter chunks under SPACE are
consistent with setup cost contributing to the byte trade-off. It is not a
field estimate of real terminal acquisition latency.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from review_common import ROOT, prediction_pool, sha
import run_review_geometry as base
import run_space_measured_contact_controllers as runner

OUT = ROOT / "results/space_measured_setup_overhead_20261221_v2"
OVERHEADS = (0.0, 5.0, 10.0, 20.0)
PROTOCOL = {
    "id": "e2-anchor-setup-overhead-sensitivity-v1",
    "status": "POST_HOC_MECHANISM_DIAGNOSTIC",
    "question": "Does a declared per-chunk setup cost contribute to the E2 completion/byte trade-off?",
    "cases": "same 8 anchor workload seeds x 4 episode assignment labels",
    "arms": ["geometry_only", "measured_frozen", "space_assumed"],
    "setup_seconds_per_chunk": list(OVERHEADS),
    "paired_controls": "same contacts, workload, assignment and hidden outcomes across arms and setup settings",
    "interpretation": "Synthetic-controller sensitivity only; setup values are not measured hardware delays.",
    "inference": "two-axis paired bootstrap across 8 workload seeds and 4 episode assignments; pointwise intervals",
}


def paired_interval(matrix: np.ndarray, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(20_000, dtype=float)
    for index in range(len(draws)):
        wi = rng.integers(0, matrix.shape[0], matrix.shape[0])
        ai = rng.integers(0, matrix.shape[1], matrix.shape[1])
        draws[index] = matrix[np.ix_(wi, ai)].mean()
    return float(matrix.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Completed protocol already exists: {protocol_path}")
    protocol_path.write_text(json.dumps(PROTOCOL, indent=2, sort_keys=True) + "\n")

    contacts = pd.read_csv(ROOT / "results/orbit_refresh_20261213/contacts.csv", dtype={"sat": str})
    pool = prediction_pool()
    profile = pd.read_csv(ROOT / "results/space_measured_bridge_20261216_v2/contact_profiles.csv", dtype={"sat": str})
    runner.init(contacts, pool, profile)
    anchor = next(config for config in base.CONFIGS if config["name"] == "anchor")
    tasks = [(anchor, workload, assignment, overhead)
             for overhead in OVERHEADS
             for workload in range(7201, 7209)
             for assignment in range(7201, 7205)]

    started = time.perf_counter()
    rows: list[dict] = []
    trace_path = OUT / "traces.jsonl.gz"
    with gzip.open(trace_path, "wt", encoding="utf-8") as stream:
        for index, task in enumerate(tasks, 1):
            records, traces = runner.simulate_case(task)
            rows.extend(records)
            for trace in traces:
                stream.write(json.dumps(trace, allow_nan=False) + "\n")
            if index % 8 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} cases; {len(rows)} controller runs", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "case_results.csv", index=False)
    summary = frame.groupby(["setup_overhead_s", "arm"], as_index=False).agg(
        cases=("case", "nunique"),
        completions_per_100=("completed", "mean"),
        delivered_bytes_percent=("delivered_percent", "mean"),
        chunks_per_case=("chunk_actions", "mean"),
        mean_chunk_seconds=("mean_chunk_s", "mean"),
        setup_seconds_per_case=("modeled_setup_seconds", "mean"),
    )
    summary.to_csv(OUT / "arm_summary.csv", index=False)

    contrasts = []
    for overhead in OVERHEADS:
        subset = frame[frame.setup_overhead_s.eq(overhead)]
        for metric, outname in (("completed", "completions_per_100"),
                                ("delivered_percent", "delivered_bytes_pp")):
            wide = subset.pivot(index=["workload", "assignment"], columns="arm", values=metric)
            matrix = (wide["space_assumed"] - wide["geometry_only"]).to_numpy().reshape(8, 4)
            estimate, lower, upper = paired_interval(matrix, 20261221 + int(overhead * 100) + len(contrasts))
            contrasts.append({"setup_overhead_s": overhead, "contrast": "SPACE minus geometry",
                              "outcome": outname, "mean": estimate, "pointwise_95_lo": lower,
                              "pointwise_95_hi": upper, "workload_seeds": 8,
                              "episode_assignments": 4, "paired_cases": 32})
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame.to_csv(OUT / "paired_contrasts.csv", index=False)

    manifest = {
        "status": "EXECUTED",
        "cases": len(tasks),
        "controller_runs": len(frame),
        "elapsed_seconds": time.perf_counter() - started,
        "source": {
            "run_space_measured_contact_controllers.py": sha(ROOT / "scripts/run_space_measured_contact_controllers.py"),
            "review_scheduler.py": sha(ROOT / "scripts/review_scheduler.py"),
            "review_rolling_planner.py": sha(ROOT / "scripts/review_rolling_planner.py"),
        },
        "inputs": {
            "contact_profiles.csv": sha(ROOT / "results/space_measured_bridge_20261216_v2/contact_profiles.csv"),
            "contact_set.csv": sha(ROOT / "results/orbit_refresh_20261213/contacts.csv"),
        },
        "outputs": {name: sha(OUT / name) for name in
                    ("protocol.json", "case_results.csv", "arm_summary.csv", "paired_contrasts.csv", "traces.jsonl.gz")},
        "claim_boundary": PROTOCOL["interpretation"],
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(summary.to_string(index=False))
    print(contrast_frame.to_string(index=False))


if __name__ == "__main__":
    main()
