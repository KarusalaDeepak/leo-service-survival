#!/usr/bin/env python3
"""Exploratory link-quality transfer audit for the public L2D2 RF traces.

The analysis predicts measured receiver E_b/N_0 from contemporaneous antenna
geometry. It is deliberately not a packet-success, service-duration, or EO
delivery model. Raw L2D2 archives are read in place and are never copied into
the result package.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


FEATURES = [
    "elevation_deg",
    "sin_azimuth",
    "cos_azimuth",
    "elevation_rate_deg_s",
    "azimuth_rate_deg_s",
]
TARGETS = ["ebno_db", "signal_level_dbm"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> pd.DataFrame:
    stream = archive.extractfile(member)
    if stream is None:
        return pd.DataFrame()
    return pd.read_csv(io.TextIOWrapper(stream, encoding="utf-8", errors="replace"))


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def aligned_passes(archive_path: Path) -> tuple[list[pd.DataFrame], dict]:
    station = archive_path.name.split("_", 1)[0].upper()
    satellite = archive_path.name.split("_", 2)[1].split("_metadata")[0].upper()
    passes: list[pd.DataFrame] = []
    audit = {
        "archive": archive_path.name,
        "sha256": sha256(archive_path),
        "station": station,
        "satellite": satellite,
        "track_directories": 0,
        "with_position_and_radio": 0,
        "position_rows": 0,
        "radio_rows": 0,
        "receiver_file_counts": {"HRD_RX_1.csv": 0, "MODIS_RX_1.csv": 0},
        "aligned_rows_with_ebno": 0,
        "aligned_rows_with_signal_level": 0,
        "median_abs_timestamp_offset_s": None,
    }
    offsets: list[float] = []

    with tarfile.open(archive_path, "r:gz") as archive:
        files: dict[str, dict[str, tarfile.TarInfo]] = defaultdict(dict)
        for member in archive.getmembers():
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.name in {"Pedestal_1.csv", "HRD_RX_1.csv", "MODIS_RX_1.csv"}:
                files[str(path.parent)][path.name] = member

        audit["track_directories"] = len(files)
        for track_dir, members in sorted(files.items()):
            pos_member = members.get("Pedestal_1.csv")
            # The public archive uses both receiver names. Hawaii (HCC)
            # releases MODIS_RX_1.csv; the other stations primarily use
            # HRD_RX_1.csv. They expose the same Epoch/ebno/signal_level
            # fields, so dropping MODIS_RX silently removes that station.
            radio_member = members.get("HRD_RX_1.csv") or members.get("MODIS_RX_1.csv")
            if pos_member is None or radio_member is None:
                continue
            audit["receiver_file_counts"][PurePosixPath(radio_member.name).name] += 1
            pos = read_csv_member(archive, pos_member)
            radio = read_csv_member(archive, radio_member)
            audit["position_rows"] += len(pos)
            audit["radio_rows"] += len(radio)
            required_pos = {"Epoch", "Azimuth", "Elevation"}
            required_radio = {"Epoch", "ebno", "signal_level"}
            if not required_pos.issubset(pos.columns) or not required_radio.issubset(radio.columns):
                continue

            pos = pos.copy()
            radio = radio.copy()
            for col in ["Epoch", "Azimuth", "Elevation"]:
                pos[col] = numeric(pos[col])
            for col in ["Epoch", "ebno", "signal_level"]:
                radio[col] = numeric(radio[col])
            pos = pos.dropna(subset=["Epoch", "Azimuth", "Elevation"]).sort_values("Epoch")
            radio = radio.dropna(subset=["Epoch"]).sort_values("Epoch")
            if len(pos) < 3 or len(radio) == 0:
                continue

            ptime = pos["Epoch"].to_numpy(dtype=float)
            rtime = radio["Epoch"].to_numpy(dtype=float)
            right = np.searchsorted(ptime, rtime, side="left")
            left = np.clip(right - 1, 0, len(ptime) - 1)
            right = np.clip(right, 0, len(ptime) - 1)
            choose_right = np.abs(ptime[right] - rtime) < np.abs(ptime[left] - rtime)
            nearest = np.where(choose_right, right, left)
            offset = ptime[nearest] - rtime
            matched = np.abs(offset) <= 1.0
            if not matched.any():
                continue
            offsets.extend(np.abs(offset[matched]).tolist())
            p = pos.iloc[nearest[matched]].reset_index(drop=True)
            r = radio.loc[matched].reset_index(drop=True)
            elev = p["Elevation"].to_numpy(dtype=float)
            az = np.deg2rad(p["Azimuth"].to_numpy(dtype=float))
            epochs = r["Epoch"].to_numpy(dtype=float)
            if len(epochs) < 3:
                continue
            dt = np.diff(epochs)
            de = np.diff(elev)
            da = (np.diff(np.unwrap(az)) + np.pi) % (2 * np.pi) - np.pi
            elev_rate = np.r_[de / np.maximum(dt, 1e-6), de[-1] / max(dt[-1], 1e-6)]
            az_rate = np.r_[da / np.maximum(dt, 1e-6), da[-1] / max(dt[-1], 1e-6)]
            # Circular unwrap can produce a false jump at 360 degrees; bounded
            # rates keep the feature physically interpretable.
            az_rate = np.clip(az_rate, -5.0, 5.0)
            table = pd.DataFrame(
                {
                    "station": station,
                    "satellite": satellite,
                    "link_id": f"{station}-{satellite}",
                    "pass_id": PurePosixPath(track_dir).name,
                    "epoch": epochs,
                    "elevation_deg": elev,
                    "sin_azimuth": np.sin(az),
                    "cos_azimuth": np.cos(az),
                    "elevation_rate_deg_s": elev_rate,
                    "azimuth_rate_deg_s": az_rate,
                    "ebno_db": numeric(r["ebno"]).to_numpy(dtype=float),
                    "signal_level_dbm": numeric(r["signal_level"]).to_numpy(dtype=float),
                }
            )
            audit["aligned_rows_with_ebno"] += int(table["ebno_db"].notna().sum())
            audit["aligned_rows_with_signal_level"] += int(table["signal_level_dbm"].notna().sum())
            passes.append(table)

    audit["with_position_and_radio"] = len(passes)
    audit["median_abs_timestamp_offset_s"] = float(np.median(offsets)) if offsets else None
    return passes, audit


def fit_predict(
    train: pd.DataFrame, test: pd.DataFrame, target: str, use_known_ids: bool
) -> tuple[np.ndarray, np.ndarray]:
    x_train = train[FEATURES].to_numpy(dtype=float)
    x_test = test[FEATURES].to_numpy(dtype=float)
    y_train = train[target].to_numpy(dtype=float)
    y_test = test[target].to_numpy(dtype=float)
    valid_train = np.isfinite(y_train) & np.isfinite(x_train).all(axis=1)
    valid_test = np.isfinite(y_test) & np.isfinite(x_test).all(axis=1)
    train = train.loc[valid_train].copy()
    test = test.loc[valid_test].copy()
    y_train = train[target].to_numpy(dtype=float)
    y_test = test[target].to_numpy(dtype=float)
    if len(train) < 10 or len(test) == 0:
        return np.array([]), np.array([])

    # Equal total weight per training link and equal weight per pass within
    # that link, so long or heavily sampled passes do not dominate the fit.
    sizes = train.groupby(["link_id", "pass_id"])[target].transform("size").to_numpy()
    pass_counts = train.groupby("link_id")["pass_id"].transform("nunique").to_numpy()
    weights = 1.0 / np.maximum(sizes * pass_counts, 1)
    # Fixed ridge regression with degree-two geometry terms. Implemented with
    # NumPy to keep the reproduction dependency small and the model explicit.
    mu = x_train[valid_train].mean(axis=0)
    sd = x_train[valid_train].std(axis=0)
    sd[sd < 1e-12] = 1.0
    xtr = (x_train[valid_train] - mu) / sd
    xte = (x_test[valid_test] - mu) / sd

    frame_values = {
        "station": np.concatenate([train["station"].astype(str).to_numpy(), test["station"].astype(str).to_numpy()]),
        "satellite": np.concatenate([train["satellite"].astype(str).to_numpy(), test["satellite"].astype(str).to_numpy()]),
    }
    categories = {key: sorted(set(values)) for key, values in frame_values.items()}

    def expand(x: np.ndarray, offset: int) -> np.ndarray:
        terms = [x]
        terms.extend((x[:, i] * x[:, j])[:, None] for i in range(x.shape[1]) for j in range(i, x.shape[1]))
        columns = [np.ones((len(x), 1)), *terms]
        if use_known_ids:
            for key in ["station", "satellite"]:
                cats = categories[key]
                values = frame_values[key][offset : offset + len(x)]
                columns.append(np.column_stack([(values == cat).astype(float) for cat in cats]))
        return np.column_stack(columns)

    design_train = expand(xtr, 0)
    design_test = expand(xte, len(train))
    penalty = np.eye(design_train.shape[1], dtype=float) * 10.0
    penalty[0, 0] = 0.0
    weighted = design_train * np.sqrt(weights[:, None])
    y_weighted = y_train * np.sqrt(weights)
    coef = np.linalg.solve(weighted.T @ weighted + penalty, weighted.T @ y_weighted)
    predicted = design_test @ coef
    return y_test, predicted


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    if len(y) == 0:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "r2": None}
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "bias": float(np.mean(pred - y)),
        "r2": float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2))
        if len(y) > 1 and np.sum((y - np.mean(y)) ** 2) > 0
        else None,
    }


def grouped_cv(data: pd.DataFrame, target: str, holdout: str, use_known_ids: bool) -> tuple[pd.DataFrame, dict]:
    groups = sorted(data[holdout].dropna().unique())
    records = []
    all_y, all_pred, all_base = [], [], []
    for group in groups:
        train = data.loc[data[holdout] != group].dropna(subset=[target]).copy()
        test = data.loc[data[holdout] == group].dropna(subset=[target]).copy()
        y, pred = fit_predict(train, test, target, use_known_ids)
        if len(y) == 0:
            continue
        baseline = np.full(len(y), float(train[target].mean()))
        metrics = score(y, pred)
        base_metrics = score(y, baseline)
        records.append(
            {
                "target": target,
                "holdout_unit": holdout,
                "model": "geometry_plus_station_satellite_ids" if use_known_ids else "geometry_only",
                "held_out": group,
                "n_test_rows": metrics["n"],
                "geometry_mae": metrics["mae"],
                "geometry_rmse": metrics["rmse"],
                "geometry_bias": metrics["bias"],
                "geometry_r2": metrics["r2"],
                "training_mean_mae": base_metrics["mae"],
                "training_mean_rmse": base_metrics["rmse"],
                "delta_rmse_geometry_minus_mean": metrics["rmse"] - base_metrics["rmse"],
            }
        )
        all_y.extend(y.tolist())
        all_pred.extend(pred.tolist())
        all_base.extend(baseline.tolist())
    out = pd.DataFrame(records)
    summary = {
        "target": target,
        "holdout_unit": holdout,
        "model": "geometry_plus_station_satellite_ids" if use_known_ids else "geometry_only",
        "groups_scored": int(len(out)),
        "rows_scored": int(len(all_y)),
        "mean_group_geometry_mae": float(out["geometry_mae"].mean()) if len(out) else None,
        "mean_group_geometry_rmse": float(out["geometry_rmse"].mean()) if len(out) else None,
        "mean_group_baseline_rmse": float(out["training_mean_rmse"].mean()) if len(out) else None,
        "mean_group_delta_rmse": float(out["delta_rmse_geometry_minus_mean"].mean()) if len(out) else None,
        "pooled_geometry": score(np.asarray(all_y), np.asarray(all_pred)),
        "pooled_training_mean": score(np.asarray(all_y), np.asarray(all_base)),
        "interpretation": "descriptive grouped transfer; no population-level claim",
    }
    return out, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory containing the public *_metadata.tar.gz archives")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    archives = sorted(args.data_dir.glob("*_metadata.tar.gz"))
    if len(archives) != 16:
        raise SystemExit(f"Expected 16 public X-band archives, found {len(archives)}")

    pass_frames = []
    archive_audit = []
    for archive in archives:
        passes, audit = aligned_passes(archive)
        archive_audit.append(audit)
        pass_frames.extend(passes)
    if not pass_frames:
        raise SystemExit("No aligned signal/position passes found")
    data = pd.concat(pass_frames, ignore_index=True)
    # Keep data private/local: write only aggregate model outputs and metadata.
    data["ebno_db"] = data["ebno_db"].replace([np.inf, -np.inf], np.nan)
    data["signal_level_dbm"] = data["signal_level_dbm"].replace([np.inf, -np.inf], np.nan)
    data.dropna(subset=[*FEATURES], inplace=True)

    per_link = (
        data.groupby(["station", "satellite", "link_id"], as_index=False)
        .agg(
            matched_rows=("epoch", "size"),
            passes=("pass_id", "nunique"),
            first_epoch=("epoch", "min"),
            last_epoch=("epoch", "max"),
            elevation_min_deg=("elevation_deg", "min"),
            elevation_max_deg=("elevation_deg", "max"),
            ebno_available=("ebno_db", "count"),
            signal_level_available=("signal_level_dbm", "count"),
            ebno_median_db=("ebno_db", "median"),
            signal_level_median_dbm=("signal_level_dbm", "median"),
        )
    )
    per_link.to_csv(args.out_dir / "link_coverage.csv", index=False)

    cv_records = []
    cv_summaries = []
    for target in TARGETS:
        available = data.dropna(subset=[target]).copy()
        # The primary transfer unit is a station-satellite link. A separate
        # site-held-out check asks whether geometry transfers to an unseen site.
        for holdout in ["link_id", "station"]:
            for use_known_ids in [False, True]:
                results, summary = grouped_cv(available, target, holdout, use_known_ids)
                if not results.empty:
                    cv_records.extend(results.to_dict(orient="records"))
                cv_summaries.append(summary)
    pd.DataFrame(cv_records).to_csv(args.out_dir / "grouped_transfer_metrics.csv", index=False)

    protocol = {
        "source": "ConnectedSystemsLab/L2D2 public SatelliteLinkData X-band archive",
        "source_url": "https://github.com/ConnectedSystemsLab/L2D2",
        "source_commit": "8f8307cf715a0ae743276487c9b5ed965c447e02",
        "data_role": "direct satellite-to-ground receiver measurements; no mission request/action/ground-receipt ledger",
        "analysis": "predict E_b/N_0 and receiver signal level from timestamp-aligned elevation, azimuth, and finite-difference angular rates",
        "alignment": "nearest position sample within 1 second of receiver telemetry timestamp",
        "receiver_file_variants": ["HRD_RX_1.csv", "MODIS_RX_1.csv"],
        "models": [
            "geometry-only ridge regression with fixed degree-2 expansion; alpha=10",
            "same regression plus additive station and satellite indicators; test pair is held out but its station and satellite each appear in other training pairs",
            "training-fold target mean comparator",
        ],
        "weighting": "equal total training weight per link and equal pass weight within link",
        "comparators": "training-fold target mean",
        "validation": "leave-one station-satellite pair out and leave-one station out; no random row split",
        "targets": TARGETS,
        "features": FEATURES,
        "not_claimed": [
            "packet success or usable service duration",
            "separate rain, handover, and geometric physical hazard coefficients",
            "EO task completion or scheduler benefit",
            "generalization to a population of operators or stations",
        ],
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (args.out_dir / "archive_audit.json").write_text(json.dumps(archive_audit, indent=2) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(cv_summaries, indent=2) + "\n")
    readme = """# L2D2 RF link-quality transfer audit\n\nThis local analysis uses the public L2D2 X-band receiver archives. It predicts recorded receiver E_b/N_0 and signal level from time-aligned antenna geometry using fixed geometry-only regression, evaluated by held-out station-satellite pairs and held-out stations. The archive itself is not copied into this output folder.\n\nThis is direct spacecraft-to-ground signal evidence, but it does not include a mission-linked request, installed scheduler action, payload-delivery receipt, or a complete weather/handover cause ledger. The result must not be described as packet delivery, usable-service survival, calibrated SPACE hazard coefficients, or EO mission validation.\n\nRun with `python run_l2d2_rf_link_quality.py --data-dir <L2D2/SatelliteLinkData> --out-dir <output-dir>`. Source: https://github.com/ConnectedSystemsLab/L2D2 (commit 8f8307cf715a0ae743276487c9b5ed965c447e02).\n"""
    (args.out_dir / "README.md").write_text(readme)
    print(json.dumps({"links": len(per_link), "aligned_rows": len(data), "archive_count": len(archives), "summary": cv_summaries}, indent=2))


if __name__ == "__main__":
    main()
