"""Summarize the survivor-only SPACE-versus-geometry stress control."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/conservatism_frontier_20261217_v6_zero_event"
frame = pd.read_csv(OUT / "runs.csv")
frame = frame[frame.arm.isin(["geometry", "space"])]
metrics = ["completed", "high_completed", "delivered_percent", "high_delivered_percent"]
wide = frame.pivot(index=["workload", "assignment"], columns="arm", values=metrics)
workloads = sorted(frame.workload.unique())
assignments = sorted(frame.assignment.unique())
rng = np.random.default_rng(20261218)
draws_n = 10000
rows = []
for metric in metrics:
    mat = np.array([[float(wide.loc[(w, a), (metric, "space")] - wide.loc[(w, a), (metric, "geometry")])
                    for a in assignments] for w in workloads])
    wi = rng.integers(0, len(workloads), (draws_n, len(workloads)))
    ai = rng.integers(0, len(assignments), (draws_n, len(assignments)))
    draws = mat[wi[:, :, None], ai[:, None, :]].mean(axis=(1, 2))
    rows.append({"contrast": "SPACE minus geometry", "outcome": metric,
        "mean_difference": float(mat.mean()), "lo95": float(np.quantile(draws, .025)),
        "hi95": float(np.quantile(draws, .975)), "paired_cases": int(mat.size),
        "bootstrap": f"{draws_n} crossed workload/assignment resamples"})
pd.DataFrame(rows).to_csv(OUT / "paired_contrasts.csv", index=False)
summary = frame.groupby("arm")[metrics + ["realized_event_rate"]].mean().reset_index()
summary.to_csv(OUT / "means.csv", index=False)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
protocol = json.loads((OUT / "protocol.json").read_text())
run_manifest = json.loads((OUT / "manifest.json").read_text())
manifest = {"status": "SUMMARIZED", "paired_cases": len(wide), "policy_runs": len(frame),
    "bootstrap_draws": draws_n, "protocol_sha256": run_manifest["protocol_sha256"],
    "outputs": {name: sha(OUT / name) for name in ("runs.csv", "means.csv", "paired_contrasts.csv")},
    "interpretation": "Survivor-only reweighting at target event rate 0%; tests whether the SPACE-versus-geometry controller contrast persists when no assigned episode fails. Synthetic replay, not a physical failure estimate."}
(OUT / "summary_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(pd.DataFrame(rows).to_string(index=False))
