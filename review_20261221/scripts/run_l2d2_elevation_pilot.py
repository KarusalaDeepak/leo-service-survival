#!/usr/bin/env python3
"""Descriptive L2D2 receiver-signal versus elevation pilot.

This reuses the public L2D2 pass-level alignment used by
``run_l2d2_rf_link_quality.py``. It summarizes receiver E_b/N_0 and signal
level by elevation bin, with uncertainty resampled at station-satellite-link
level. These are signal-strength diagnostics only, not service-failure or
delivery outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_l2d2_rf_link_quality import aligned_passes  # noqa: E402


EDGES = np.arange(0.0, 100.0, 10.0)
TARGETS = ["ebno_db", "signal_level_dbm"]


def link_bootstrap(values: np.ndarray, rng: np.random.Generator, draws: int = 10000) -> tuple[float, float]:
    """Percentile interval for the mean over observed link-level values."""
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    archives = sorted(args.data_dir.glob("*_metadata.tar.gz"))
    if len(archives) != 16:
        raise SystemExit(f"Expected 16 public X-band archives, found {len(archives)}")

    frames = []
    audits = []
    for archive in archives:
        passes, audit = aligned_passes(archive)
        frames.extend(passes)
        audits.append(audit)
    if not frames:
        raise SystemExit("No aligned L2D2 position/radio passes found")
    data = pd.concat(frames, ignore_index=True)
    data["elevation_bin"] = pd.cut(
        data["elevation_deg"], bins=EDGES, right=False, include_lowest=True
    )
    data = data.dropna(subset=["elevation_bin"])

    # First average within each pass and elevation bin. Then average passes
    # within link, so dense or long passes do not become independent samples.
    pass_bin = (
        data.groupby(["station", "satellite", "link_id", "pass_id", "elevation_bin"], observed=True)
        .agg(
            n_ebno=("ebno_db", "count"),
            n_signal=("signal_level_dbm", "count"),
            ebno_db=("ebno_db", "mean"),
            signal_level_dbm=("signal_level_dbm", "mean"),
        )
        .reset_index()
    )
    pass_bin.to_csv(args.out_dir / "pass_elevation_bin_means.csv", index=False)

    link_bin = (
        pass_bin.groupby(["station", "satellite", "link_id", "elevation_bin"], observed=True)
        .agg(
            passes=("pass_id", "nunique"),
            ebno_db=("ebno_db", "mean"),
            signal_level_dbm=("signal_level_dbm", "mean"),
        )
        .reset_index()
    )
    link_bin.to_csv(args.out_dir / "link_elevation_bin_means.csv", index=False)

    rng = np.random.default_rng(args.seed)
    rows = []
    for bin_value, group in link_bin.groupby("elevation_bin", observed=True, sort=True):
        left, right = float(bin_value.left), float(bin_value.right)
        for target in TARGETS:
            vals = group[target].dropna().to_numpy(dtype=float)
            lo, hi = link_bootstrap(vals, rng)
            rows.append(
                {
                    "elevation_low_deg": left,
                    "elevation_high_deg": right,
                    "target": target,
                    "n_links": int(len(vals)),
                    "n_passes": int(group.loc[group[target].notna(), "passes"].sum()),
                    "mean_link_pass_average": float(vals.mean()) if len(vals) else None,
                    "median_link_pass_average": float(np.median(vals)) if len(vals) else None,
                    "link_cluster_bootstrap_95_low": lo,
                    "link_cluster_bootstrap_95_high": hi,
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_dir / "elevation_bin_summary.csv", index=False)

    protocol = {
        "purpose": "descriptive RF signal-versus-elevation pilot only",
        "source": "ConnectedSystemsLab/L2D2 public SatelliteLinkData X-band archive",
        "source_url": "https://github.com/ConnectedSystemsLab/L2D2",
        "source_commit": "8f8307cf715a0ae743276487c9b5ed965c447e02",
        "alignment": "nearest antenna-position sample within 1 second of receiver telemetry timestamp",
        "elevation_bins_deg": [[float(a), float(b)] for a, b in zip(EDGES[:-1], EDGES[1:])],
        "aggregation": "timestamp rows averaged within pass and elevation bin, then passes averaged within station-satellite link",
        "interval": "95% percentile interval from 10,000 resamples of observed station-satellite links within each elevation bin; descriptive with only 12 links and 3 stations",
        "targets": TARGETS,
        "limitations": [
            "E_b/N_0 and receiver signal level are not packet-success or service-ending outcomes",
            "no matched weather, handover, mission request, scheduler action, or ground-receipt records",
            "the analysis cannot estimate or validate SPACE physical hazard coefficients",
            "link bootstrap does not establish generalization to a population of stations or missions",
        ],
        "archives": audits,
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (args.out_dir / "README.md").write_text(
        "# L2D2 elevation pilot\n\n"
        "This exploratory pilot describes how direct receiver E_b/N_0 and signal-level measurements vary across 10-degree elevation bins. "
        "Rows are first averaged within pass and bin, then within station-satellite link; 95% intervals resample the observed links, not individual timestamps. "
        "The pilot is a plausibility check for signal-versus-elevation structure only. It does not measure service termination, weather or handover causes, EO delivery, or SPACE hazard coefficients.\n\n"
        "Reproduce with `python run_l2d2_elevation_pilot.py --data-dir <L2D2/SatelliteLinkData> --out-dir <output-dir>`. "
        "The script also regenerates the figure using the Gnuplot file in `latex code for papers/source/figures/`. "
        "Source: https://github.com/ConnectedSystemsLab/L2D2 (commit 8f8307cf715a0ae743276487c9b5ed965c447e02).\n"
    )

    repo_root = HERE.parents[2]
    plot_script = repo_root / "latex code for papers" / "source" / "figures" / "l2d2_signal_vs_elevation.gp"
    gnuplot = shutil.which("gnuplot")
    if gnuplot is None:
        raise SystemExit("gnuplot is required to regenerate the L2D2 elevation figure")
    subprocess.run([gnuplot, plot_script.name], cwd=plot_script.parent, check=True)
    figure = plot_script.with_name("l2d2_signal_vs_elevation.pdf")
    shutil.copy2(figure, args.out_dir / figure.name)
    output_names = [
        "elevation_bin_summary.csv",
        "link_elevation_bin_means.csv",
        "pass_elevation_bin_means.csv",
        "protocol.json",
        figure.name,
    ]
    manifest = {
        "analysis_script": str(Path(__file__).relative_to(repo_root)),
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "plot_script": str(plot_script.relative_to(repo_root)),
        "plot_script_sha256": sha256(plot_script),
        "source_commit": "8f8307cf715a0ae743276487c9b5ed965c447e02",
        "outputs_sha256": {name: sha256(args.out_dir / name) for name in output_names},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
