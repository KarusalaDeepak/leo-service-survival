"""Exploratory leave-one-terminal-out check using the frozen WetLinks endpoint.

For each fold, all model fitting, calibration and focal hyperparameter selection
are confined to the other terminal. This is within-dataset terminal transfer,
not an independent provider/campaign or EO-RF validation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "support/frozen_r61"
sys.path.insert(0, str(SUPPORT / "src"))
sys.path.insert(0, str(SUPPORT / "scripts"))

from leo_service_survival.data import build_wetlinks_episodes, calendar_block_split
from leo_service_survival.metrics import evaluate_survival_predictions
from leo_service_survival.models import (
    CalibratedSurvivalModel,
    CoxPHModel,
    DiscreteHazardModel,
    KaplanMeierModel,
    select_focal_model_configuration,
)

OUT = ROOT / "results/terminal_holdout_20261214"
DATA = ROOT / "upstream/paper2/data/external/wetlinks_dataset/Preprocessed_Data"
HORIZONS = tuple(range(1, 13))
INPUT_HASHES = {
    "Enschede": "a9bcdf7c1d54f91332b884b1b58aa24b0f746bb9b54d65709d59bb8006fbe816",
    "Osnabrueck": "80528a056c5947e31f1922d5ef9e259d1b8d99a983e355a561868d1060b4a321",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_inputs(directory: Path) -> dict[str, Path]:
    """Identify the two frozen inputs by bytes, not provider filename spelling."""
    paths = sorted(directory.glob("analysis_data_*.csv"))
    if len(paths) != 2:
        raise ValueError("Expected exactly two frozen WetLinks input tables")
    by_hash = {sha(path): path for path in paths}
    if set(by_hash) != set(INPUT_HASHES.values()):
        raise ValueError("WetLinks input hashes differ from the frozen source tables")
    return {site: by_hash[digest] for site, digest in INPUT_HASHES.items()}


def inner_dev_split(frame: pd.DataFrame):
    """Three chronological source-terminal groups separated by embargoes."""
    groups = sorted(frame.calendar_block.astype(str).unique())
    if len(groups) < 8:
        raise ValueError(f"insufficient source development blocks: {len(groups)}")
    fit_end = max(2, int(np.floor(.60 * len(groups))))
    calibration_start = fit_end + 1
    calibration_end = max(calibration_start + 1, int(np.floor(.80 * len(groups))))
    calibration_end = min(calibration_end, len(groups) - 2)
    validation_start = calibration_end + 1
    fit_groups = set(groups[:fit_end])
    calibration_groups = set(groups[calibration_start:calibration_end])
    validation_groups = set(groups[validation_start:])
    if min(len(fit_groups), len(calibration_groups), len(validation_groups)) < 1:
        raise ValueError("inner terminal-only development split is empty")
    labels = frame.calendar_block.astype(str)
    return tuple(frame.loc[labels.isin(g)].copy().reset_index(drop=True)
                 for g in (fit_groups, calibration_groups, validation_groups)), {
                     "fit_blocks": sorted(fit_groups),
                     "embargo_1": groups[fit_end],
                     "calibration_blocks": sorted(calibration_groups),
                     "embargo_2": groups[calibration_end],
                     "validation_blocks": sorted(validation_groups),
                 }


def main():
    inputs = resolve_inputs(DATA)
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    dataset = build_wetlinks_episodes(DATA)
    frame = dataset.frame.copy()
    results, protocols, selections = [], {}, []
    for held_site in sorted(frame.site.unique()):
        source = frame.loc[frame.site.ne(held_site)].sort_values("start_time").reset_index(drop=True)
        held = frame.loc[frame.site.eq(held_site)].sort_values("start_time").reset_index(drop=True)
        train, calibration, _source_test = calendar_block_split(
            source, train_fraction=.60, calibration_fraction=.20, embargo_blocks=1
        )
        (dev_fit, dev_cal, dev_val), inner = inner_dev_split(train)
        selected, selected_c, selection = select_focal_model_configuration(
            dev_fit, dev_cal, dev_val, dataset.feature_columns,
            max_horizon=max(HORIZONS),
        )
        selection.insert(0, "held_out_site", held_site)
        selections.append(selection)
        model = CalibratedSurvivalModel(
            DiscreteHazardModel(dataset.feature_columns, max_horizon=max(HORIZONS),
                                nonlinear=True, competing=True,
                                random_state=17, hyperparameters=selected),
            HORIZONS, calibration_c=selected_c,
        )
        model.fit(train)
        model.calibrate(calibration)
        predictions = model.predict_survival(held, HORIZONS)
        result = evaluate_survival_predictions(held, predictions, HORIZONS)
        results.append(dict(held_out_site=held_site, model="calibrated_competing_risk",
                            **result, source_train_episodes=len(train),
                            source_calibration_episodes=len(calibration),
                            source_train_events=int(train.event.sum()),
                            source_calibration_events=int(calibration.event.sum()),
                            selected_hyperparameters=selected,
                            selected_calibration_c=selected_c))
        km = KaplanMeierModel().fit(train)
        km_result = evaluate_survival_predictions(held, km.predict_survival(held, HORIZONS), HORIZONS)
        results.append(dict(held_out_site=held_site, model="source_site_kaplan_meier",
                            **km_result, source_train_episodes=len(train),
                            source_calibration_episodes=len(calibration),
                            source_train_events=int(train.event.sum()),
                            source_calibration_events=int(calibration.event.sum()),
                            selected_hyperparameters=None, selected_calibration_c=None))
        cox = CoxPHModel(dataset.feature_columns, l2=5e-3).fit(train)
        cox_result = evaluate_survival_predictions(held, cox.predict_survival(held, HORIZONS), HORIZONS)
        results.append(dict(held_out_site=held_site, model="source_site_cox",
                            **cox_result, source_train_episodes=len(train),
                            source_calibration_episodes=len(calibration),
                            source_train_events=int(train.event.sum()),
                            source_calibration_events=int(calibration.event.sum()),
                            selected_hyperparameters=None, selected_calibration_c=None))
        protocols[held_site] = dict(
            source_site=source.site.iloc[0], held_out_site=held_site,
            source_train_blocks=sorted(train.calendar_block.astype(str).unique()),
            source_calibration_blocks=sorted(calibration.calendar_block.astype(str).unique()),
            inner_selection=inner,
            held_out_episodes=len(held), held_out_events=int(held.event.sum()),
            held_out_event_fraction=float(held.event.mean()),
            held_out_period=[str(held.start_time.min()), str(held.start_time.max())],
            held_out_target_not_used_for_fit_calibration_or_focal_hyperparameter_selection=True,
            site_calendar_may_overlap_source_calendar=True,
        )
    pd.DataFrame(results).to_csv(OUT / "metrics.csv", index=False)
    pd.concat(selections, ignore_index=True).to_csv(OUT / "development_selection.csv", index=False)
    source_manifest = dict(
        status="EXPLORATORY_WITHIN_DATASET_TERMINAL_HOLDOUT",
        date="2026-12-14", horizon_bins=list(HORIZONS),
        endpoint="same frozen two-bin, 5-minute WetLinks service-violation endpoint",
        censoring="censor-aware IPCW metric evaluation on held-out terminal rows",
        folds=protocols,
        n_total_episodes=len(frame),
        caveats=[
            "only two terminals from one WetLinks acquisition source",
            "not independent operator, provider, climate campaign, spacecraft RF, or mission outcome validation",
            "post-hoc terminal-transfer analysis; descriptive metrics without independent-campaign confidence intervals",
            "source and target calendars can overlap, so this tests terminal transfer rather than prospective time transfer",
        ],
        input_sha256=sha(inputs["Enschede"]),
        input_sha256_2=sha(inputs["Osnabrueck"]),
        driver_sha256=sha(Path(__file__)),
    )
    (OUT / "protocol.json").write_text(json.dumps(source_manifest, indent=2, default=str) + "\n")
    print(pd.DataFrame(results)[["held_out_site", "model", "n_test_episodes", "event_fraction",
                                 "integrated_brier", "c_index"]].to_string(index=False))


if __name__ == "__main__":
    main()
