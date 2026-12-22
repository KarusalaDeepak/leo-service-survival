"""Record solver-level diagnostics for the frozen orbital scaling cases.

This reruns only the rolling finite-slot MILP arm on the original 10 x 8 x 4
workload/assignment grid. It does not change the manuscript's outcome data;
the output is an audit of the comparator's solver status and bounds.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import pandas as pd

import review_common as common
import run_review_geometry as geometry


OUT = common.ROOT / "results/milp_solver_diagnostics_2026-12-22"
_CANDIDATE_ROOTS = [common.ROOT, common.ROOT.parent / "review_20261213"]
EXPERIMENT_ROOT = next(
    root for root in _CANDIDATE_ROOTS
    if (root / "results/orbit_refresh_20261213/contacts.csv").is_file()
)
SOURCE_RUNS = EXPERIMENT_ROOT / "results/orbit_refresh_20261213/primary/runs.csv"
CONTACTS = EXPERIMENT_ROOT / "results/orbit_refresh_20261213/contacts.csv"
PREDICTIONS = EXPERIMENT_ROOT / "support/frozen_r61/results/r59_calibration/validated/evaluation_predictions.csv.gz"
SEEDS = range(7201, 7209)
ASSIGNMENTS = range(7201, 7205)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    if not PREDICTIONS.is_file():
        raise FileNotFoundError(f"Frozen prediction input not found: {PREDICTIONS}")
    contacts = pd.read_csv(CONTACTS, dtype={"sat": str})
    common.FROZEN = EXPERIMENT_ROOT / "support/frozen_r61"
    common.ROOT = EXPERIMENT_ROOT
    sys.path.insert(0, str(common.FROZEN / "scripts"))
    sys.path.insert(0, str(common.FROZEN / "src"))
    geometry.init(contacts, common.prediction_pool())

    original_solve = geometry.solve_nominal
    per_run: list[dict] = []
    invocations_path = OUT / "solver_invocations.jsonl.gz"

    with gzip.open(invocations_path, "wt", encoding="utf-8") as invocation_file:
        for config in geometry.CONFIGS:
            for workload_seed in SEEDS:
                for assignment_seed in ASSIGNMENTS:
                    captured: list[dict] = []

                    def recording_solve(*args, **kwargs):
                        plan = original_solve(*args, **kwargs)
                        solver = plan["solver"]
                        objective = plan["objective"]
                        row = {
                            "scenario": config["name"],
                            "workload_seed": workload_seed,
                            "assignment_seed": assignment_seed,
                            "status": solver["status"],
                            "message": solver["message"],
                            "has_incumbent": solver["has_incumbent"],
                            "optimal_for_slot_model": solver["optimal_for_slot_model"],
                            "mip_gap": solver["mip_gap"],
                            "mip_dual_bound": solver["mip_dual_bound"],
                            "mip_node_count": solver["mip_node_count"],
                            "time_limit_s": solver["time_limit"],
                            "node_limit": solver["node_limit"],
                            "solve_seconds": solver["solve_seconds"],
                            "build_seconds": solver["build_seconds"],
                            "variables": solver["variables"],
                            "constraints": solver["constraints"],
                            "candidates": solver["candidates"],
                            "completed_jobs": objective["completed_jobs"],
                            "delivered_gb": objective["delivered_gb"],
                            "scalar_minimization": objective["scalar_minimization"],
                        }
                        captured.append(row)
                        invocation_file.write(json.dumps(row, allow_nan=False) + "\n")
                        return plan

                    geometry.solve_nominal = recording_solve
                    try:
                        case_rows, _ = geometry.simulate_case(
                            (config, workload_seed, assignment_seed, 0.0, 0.0,
                             "ipcw", "replay", ["rolling_milp"])
                        )
                    finally:
                        geometry.solve_nominal = original_solve

                    if not case_rows:
                        raise RuntimeError("MILP run produced no case row")
                    row = case_rows[0]
                    if row["milp_solves"] != len(captured):
                        raise RuntimeError("Captured solver calls do not match run ledger")
                    statuses = pd.Series([x["status"] for x in captured]).value_counts().to_dict()
                    gaps = [x["mip_gap"] for x in captured if x["mip_gap"] is not None]
                    objectives = [x["scalar_minimization"] for x in captured
                                  if x["scalar_minimization"] is not None]
                    per_run.append({
                        "scenario": config["name"],
                        "workload_seed": workload_seed,
                        "assignment_seed": assignment_seed,
                        "case": row["case"],
                        "completed": row["completed"],
                        "delivered_percent": row["delivered_percent"],
                        "run_runtime_seconds": row["runtime_seconds"],
                        "milp_solves": len(captured),
                        "status_counts_json": json.dumps(statuses, sort_keys=True),
                        "nonoptimal_solves": sum(not x["optimal_for_slot_model"] for x in captured),
                        "no_incumbent_solves": sum(not x["has_incumbent"] for x in captured),
                        "time_limit_s_min": min(x["time_limit_s"] for x in captured),
                        "time_limit_s_max": max(x["time_limit_s"] for x in captured),
                        "node_limit_min": min(x["node_limit"] for x in captured),
                        "node_limit_max": max(x["node_limit"] for x in captured),
                        "mip_gap_min": min(gaps) if gaps else None,
                        "mip_gap_median": float(pd.Series(gaps).median()) if gaps else None,
                        "mip_gap_max": max(gaps) if gaps else None,
                        "scalar_objective_min": min(objectives) if objectives else None,
                        "scalar_objective_median": float(pd.Series(objectives).median()) if objectives else None,
                        "scalar_objective_max": max(objectives) if objectives else None,
                    })
                    if len(per_run) % 8 == 0:
                        print(f"completed {len(per_run)}/320 scaling cases", flush=True)

    frame = pd.DataFrame(per_run)
    frame.to_csv(OUT / "per_run_diagnostics.csv", index=False)
    source = pd.read_csv(SOURCE_RUNS)
    prior = source[source.arm.eq("rolling_milp")].copy()
    check = frame.merge(prior[["case", "completed", "delivered_percent"]],
                        on="case", suffixes=("_audit", "_primary"), validate="one_to_one")
    if len(check) != 320:
        raise RuntimeError(f"Expected 320 paired cases, found {len(check)}")
    check["completed_match"] = check.completed_audit.eq(check.completed_primary)
    check["delivered_match"] = (check.delivered_percent_audit - check.delivered_percent_primary).abs() < 1e-10
    check[["case", "completed_match", "delivered_match"]].to_csv(
        OUT / "outcome_reproduction_check.csv", index=False)
    if not check.completed_match.all() or not check.delivered_match.all():
        raise RuntimeError("Solver audit changed an existing primary outcome")

    invocation_count = sum(int(x) for x in frame.milp_solves)
    manifest = {
        "status": "EXECUTED_SOLVER_DIAGNOSTIC_RERUN",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "cases": len(frame),
        "solver_invocations": invocation_count,
        "scenarios": [x["name"] for x in geometry.CONFIGS],
        "workload_seeds": list(SEEDS),
        "assignment_seeds": list(ASSIGNMENTS),
        "arm": "rolling_milp",
        "outcomes_match_primary_for_all_cases": bool(check.completed_match.all() and check.delivered_match.all()),
        "time_limit_seconds": 1.0,
        "node_limit": 1000,
        "mip_relative_gap_target": 0.0,
        "solver": "SciPy HiGHS via scipy.optimize.milp",
        "source_run_ledger_sha256": sha256(SOURCE_RUNS),
        "contacts_sha256": sha256(CONTACTS),
        "prediction_input_sha256": sha256(PREDICTIONS),
        "solver_invocations_sha256": sha256(invocations_path),
        "scope": "Solver diagnostic rerun on the exact 10 x 8 x 4 generated workload/assignment grid. It records solver-level outputs and checks that completion and delivered-byte outcomes reproduce the archived primary records. It is not an independent experiment or field validation.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
