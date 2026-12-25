"""Summarize weighted-versus-uniform episode-assignment sensitivity.

This post hoc check compares the SPACE-minus-geometry contrasts from the
primary IPCW-weighted controller replay and a uniform-draw replay over the
same 208 known-outcome episodes. It does not recover censored outcomes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/space_measured_bridge_20261216_v2"
WEIGHTED = RESULTS / "controller/runs.csv"
UNIFORM = RESULTS / "controller_uniform_assignment/runs.csv"
OUT = RESULTS / "assignment_weight_sensitivity"
METRICS = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    weighted = pd.read_csv(WEIGHTED)
    uniform = pd.read_csv(UNIFORM)
    expected = {"geometry_only", "space_assumed", "measured_frozen"}
    for name, frame in (("weighted", weighted), ("uniform", uniform)):
        if len(frame) != 960 or set(frame.arm.unique()) != expected:
            raise ValueError(f"Unexpected {name} run set: {len(frame)} rows, {set(frame.arm.unique())}")
    keys = ["scenario", "workload", "assignment"]
    draws = 20_000
    rng = np.random.default_rng(20261219)
    rows = []
    for scenario in sorted(weighted.scenario.unique()):
        for metric in METRICS:
            contrasts = {}
            for name, frame in (("ipcw", weighted), ("uniform", uniform)):
                part = frame.loc[frame.scenario.eq(scenario)]
                wide = part.pivot(index=["workload", "assignment"], columns="arm", values=metric)
                contrasts[name] = (wide.space_assumed - wide.geometry_only).sort_index()
            if not contrasts["ipcw"].index.equals(contrasts["uniform"].index):
                raise ValueError(f"Paired run keys differ for {scenario}/{metric}")
            d = (contrasts["uniform"] - contrasts["ipcw"]).to_numpy()
            workloads = sorted(weighted.loc[weighted.scenario.eq(scenario), "workload"].unique())
            assignments = sorted(weighted.loc[weighted.scenario.eq(scenario), "assignment"].unique())
            if d.size != len(workloads) * len(assignments):
                raise ValueError(f"Unexpected paired-case count for {scenario}: {d.size}")
            matrix = d.reshape(len(workloads), len(assignments))
            boot = np.empty(draws)
            for b in range(draws):
                wi = rng.integers(0, len(workloads), len(workloads))
                ai = rng.integers(0, len(assignments), len(assignments))
                boot[b] = matrix[np.ix_(wi, ai)].mean()
            rows.append({
                "scenario": scenario,
                "outcome": metric,
                "ipcw_space_minus_geometry_mean": float(contrasts["ipcw"].mean()),
                "uniform_space_minus_geometry_mean": float(contrasts["uniform"].mean()),
                "uniform_minus_ipcw_change": float(d.mean()),
                "change_lcb95_pointwise": float(np.quantile(boot, .025)),
                "change_ucb95_pointwise": float(np.quantile(boot, .975)),
                "paired_cases": int(d.size),
                "bootstrap_draws": draws,
                "interval_scope": "pointwise paired two-axis bootstrap; unadjusted",
            })
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    protocol = {
        "status": "POST_HOC_SENSITIVITY_SUMMARIZED",
        "question": "Does the SPACE-minus-geometry contrast change when known-outcome episodes are assigned uniformly rather than with normalized IPCW weights?",
        "known_episode_pool": 208,
        "unknown_60_minute_outcomes_not_recovered": 175,
        "design": "10 settings x 8 workloads x 4 assignment labels; three paired controller arms per case",
        "contrast": "(SPACE - geometry)_uniform - (SPACE - geometry)_IPCW",
        "bootstrap": "20,000 paired two-axis draws, resampling workload and assignment labels separately within each setting",
        "multiplicity": "pointwise 95% intervals, not adjusted across outcomes or settings",
        "input_sha256": {"weighted_runs.csv": sha(WEIGHTED), "uniform_runs.csv": sha(UNIFORM)},
        "interpretation_limit": "Tests weighting sensitivity only among the 208 episodes with known outcomes; cannot identify outcomes or event times for the 175 censored/unknown episodes.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(pd.DataFrame(rows).query("scenario == 'anchor'").to_string(index=False))


if __name__ == "__main__":
    main()
