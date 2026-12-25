"""Episode-resampling sensitivity for E1/E5 420-second service summaries."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from review_common import ROOT, dump, sha

SOURCE = ROOT / "results/space_measured_bridge_20261216_v2/e5_episode_eust_at_420s.csv"
OUT = ROOT / "results/episode_eust_bootstrap_20261216_v1"
METRICS = ("eust_s", "utility_s", "overestimation", "drop_probability")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing protocol: {protocol_path}")
    frame = pd.read_csv(SOURCE)
    frame["overestimation"] = 1.0 - frame.eust_s / 420.0
    protocol = dict(
        status="EPISODE_RESAMPLING_SENSITIVITY_FROZEN_BEFORE_EXECUTION",
        date="2026-12-16", source=str(SOURCE.relative_to(ROOT)),
        source_rows=len(frame), unique_episodes=int(frame.episode_id.nunique()),
        resampling_unit="one unique WetLinks episode; episode-level resampling ignores within-day dependence and is supplementary to the as-recorded-day cluster interval",
        draws=20000, seed=20261216, horizon_seconds=420,
        measures=list(METRICS),
        claim_boundary="Conditional episode-level uncertainty on this observed cohort; not campaign-to-campaign or deployment uncertainty.",
    )
    dump(protocol_path, protocol)
    values = frame[list(METRICS)].to_numpy(float)
    rng = np.random.default_rng(20261216)
    indices = rng.integers(0, len(frame), size=(20000, len(frame)))
    draws = values[indices].mean(axis=1)
    summary = pd.DataFrame([
        dict(metric=name, mean=float(values[:, j].mean()), lo95=float(np.quantile(draws[:, j], .025)),
             hi95=float(np.quantile(draws[:, j], .975)), rows=len(frame),
             resampling_unit="unique episode", draws=20000)
        for j, name in enumerate(METRICS)
    ])
    summary.to_csv(OUT / "episode_bootstrap.csv", index=False)
    dump(OUT / "manifest.json", dict(
        status="EXECUTED_EPISODE_LEVEL_SENSITIVITY",
        source_sha256=sha(SOURCE), protocol_sha256=sha(protocol_path),
        output_sha256=sha(OUT / "episode_bootstrap.csv"),
        episodes=int(frame.episode_id.nunique()), draws=20000,
        claim_boundary=protocol["claim_boundary"],
    ))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
