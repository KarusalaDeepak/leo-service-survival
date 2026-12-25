"""Refit the survival model for three prespecified RTT/loss endpoint pairs."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from review_common import ROOT, sha
sys.path.insert(0, str(ROOT / "src"))
from leo_service_survival.endpoint_sensitivity_audit import (
    EndpointAuditProfile, cadence_support, fit_and_score_profile,
    prepare_regular_series, profile_metadata, rebuild_episodes,
    source_cadence_audit, write_json,
)

OUT = ROOT / "results/reduced_diagonal_qos_refits_20261216_v1"
WET = ROOT / "upstream/paper2/data/external/wetlinks_dataset/Preprocessed_Data"
PROFILES = (
    EndpointAuditProfile(profile_id="RTT50_loss0p1", latency_limit_ms=50.0,
                         loss_limit_pct=0.1, contrast="reduced_diagonal"),
    EndpointAuditProfile(profile_id="RTT65_loss0p5", latency_limit_ms=65.0,
                         loss_limit_pct=0.5, contrast="reduced_diagonal"),
    EndpointAuditProfile(profile_id="RTT80_loss1", latency_limit_ms=80.0,
                         loss_limit_pct=1.0, contrast="reduced_diagonal"),
)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {protocol_path}")
    protocol = dict(
        status="REDUCED_DIAGONAL_REFIT_PLAN_FROZEN_BEFORE_EXECUTION",
        date="2026-12-16",
        design="Three joint RTT/loss endpoint profiles, following the specified reduced diagonal; not a full 3x3 factorial.",
        profiles=[profile_metadata(profile) for profile in PROFILES],
        data="Two released WetLinks preprocessed source tables, same regular 5-minute episode construction and chronological/purged roles as the endpoint audit.",
        model="Refit the competing-risk boosted discrete-hazard model and calibration separately for each endpoint; do not compare scores across different endpoint definitions as if they shared a target.",
        claim_boundary="Retrospective endpoint-sensitivity refits on the same two-site collection, not independent external validation or spacecraft-to-ground radio evidence.",
    )
    write_json(protocol_path, protocol)
    paths = sorted(WET.glob("analysis_data_*.csv"))
    if len(paths) != 2:
        raise RuntimeError(f"Expected two released source tables; found {len(paths)}")
    cadence = source_cadence_audit(paths)
    cadence['source_file'] = cadence['source_file'].map(lambda value: Path(value).name)
    cadence.to_csv(OUT / "source_cadence.csv", index=False)
    regular = prepare_regular_series(paths, 5)
    rows = []
    started = time.monotonic()
    for profile in PROFILES:
        supported, reason = cadence_support(profile, cadence)
        row = profile_metadata(profile)
        row["cadence_status"] = reason
        if not supported:
            row.update(status="not_supported", executed=False, reason=reason)
            rows.append(row)
            continue
        dest = OUT / profile.profile_id
        dest.mkdir()
        episodes = rebuild_episodes(regular, profile)
        row.update(episodes=len(episodes), events=int(episodes.event.sum()),
                   causes_loss=int(episodes.cause.eq("loss").sum()),
                   causes_latency=int(episodes.cause.eq("latency").sum()),
                   causes_joint=int(episodes.cause.eq("joint").sum()))
        try:
            result = fit_and_score_profile(episodes, profile)
            result["selection"].to_csv(dest / "development_selection.csv", index=False)
            result["support"].to_csv(dest / "support.csv", index=False)
            result["calibration_support"].to_csv(dest / "calibration_support.csv", index=False)
            result["test_predictions"].to_csv(dest / "test_predictions.csv", index=False)
            write_json(dest / "split_audit.json", result["split_audit"])
            write_json(dest / "selection_failures.json", result["selection_failures"])
            write_json(dest / "scores.json", result["scores"])
            row["selected_configuration"] = json.dumps(result["selected_configuration"], sort_keys=True)
            row["selected_calibration_c"] = result["selected_calibration_c"]
            row["scores"] = json.dumps(result["scores"], sort_keys=True)
            row["test_support"] = json.dumps(result["support"].query("role == 'test'").to_dict("records"),
                                             default=str, sort_keys=True)
            row.update(status="executed", executed=True,
                       reason="same chronological roles; endpoint-specific fit and calibration")
        except Exception as error:
            row.update(status="not_estimable", executed=True,
                       reason=f"{type(error).__name__}: {error}")
            write_json(dest / "failure.json", {"error_type": type(error).__name__, "error": str(error)})
        row["runtime_seconds"] = time.monotonic() - started
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "refit_summary.csv", index=False)
        print(f"{profile.profile_id}: {row['status']} ({row['runtime_seconds']:.1f}s)", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "refit_summary.csv", index=False)
    manifest = dict(
        status="EXECUTED_REDUCED_DIAGONAL_ENDPOINT_REFITS",
        profiles=len(PROFILES), executed=int(summary.get("executed", pd.Series(dtype=bool)).fillna(False).sum()),
        runtime_seconds=time.monotonic() - started,
        python_version=platform.python_version(),
        packages={name: importlib.metadata.version(name)
                  for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost")},
        protocol_sha256=sha(protocol_path),
        source_sha256={path.name: sha(path) for path in paths},
        output_sha256={str(path.relative_to(OUT)): sha(path)
                       for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "manifest.json"},
        claim_boundary=protocol["claim_boundary"],
    )
    write_json(OUT / "manifest.json", manifest)
    print(summary[["profile_id", "latency_limit_ms", "loss_limit_pct", "episodes", "events", "status", "reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
