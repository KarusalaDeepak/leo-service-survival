"""Fit, freeze and evaluate explicit service-hazard coefficients on WetLinks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "support/frozen_r61"
sys.path.insert(0, str(FROZEN / "scripts"))
sys.path.insert(0, str(FROZEN / "src"))
sys.path.insert(0, str(ROOT / "src/leo_service_survival"))
from learned_hazard_weights import LearnedServiceHazard
from leo_service_survival.data import build_wetlinks_episodes, calendar_block_split
from leo_service_survival.metrics import evaluate_survival_predictions, ipcw_survival_targets
from leo_service_survival.models import KaplanMeierModel
from run_all import truncate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/learned_hazard_weights_20261214")
    parser.add_argument("--data", type=Path, default=ROOT / "upstream/paper2/data/external/wetlinks_dataset/Preprocessed_Data")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    dump(out / "declared_protocol.json", dict(
        status="retrospective_measured_service_weight_fit",
        endpoint="existing frozen WetLinks RTT/loss endpoint; 12 five-minute horizons",
        model="multinomial logistic discrete hazard, no class balancing or hazard clipping",
        C_grid=grid, selection="last four calendar weeks within original training partition; preceding week embargoed",
        selected_objective="mean IPCW Brier across 12 horizons; ties prefer smaller C",
        final_fit="all original training episodes; original calibration and test excluded",
        boundary="QoS event weights; no physical geometry/beam/rain coefficient identification",
        final_evaluation="previously inspected original later cohort; no new untouched campaign",
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / "src/leo_service_survival/learned_hazard_weights.py",
                       FROZEN / "src/leo_service_survival/data.py", FROZEN / "src/leo_service_survival/metrics.py", FROZEN / "scripts/run_all.py"]},
        input_sha256={p.name: sha(p) for p in sorted(args.data.glob("analysis_data_*.csv"))},
    ))
    dataset = build_wetlinks_episodes(args.data)
    train, calibration, test = calendar_block_split(truncate(dataset.frame, 12))
    blocks = sorted(train.calendar_block.unique())
    fit = train[train.calendar_block.isin(blocks[:-5])].copy().reset_index(drop=True)
    validation = train[train.calendar_block.isin(blocks[-4:])].copy().reset_index(drop=True)
    if fit.empty or validation.empty or len(blocks) < 8:
        raise ValueError("insufficient training blocks for internal validation")
    if pd.to_datetime(fit.analysis_label_resolution_time).max() >= pd.to_datetime(validation.start_time).min():
        raise ValueError("training label information reaches validation period")
    horizons = tuple(range(1, 13))
    search = []
    for c in grid:
        model = LearnedServiceHazard(dataset.feature_columns, c=c).fit(fit, partition_role="development")
        score = evaluate_survival_predictions(validation, model.predict_survival(validation), horizons)
        search.append(dict(C=c, **score))
    pd.DataFrame(search).to_csv(out / "training_only_selection.csv", index=False)
    selected = min(search, key=lambda row: (row["integrated_brier"], row["C"]))["C"]
    model = LearnedServiceHazard(dataset.feature_columns, c=selected).fit(train)
    artifact = model.to_dict()
    artifact["provenance"] = dict(
        training_blocks=blocks, inner_fit_blocks=blocks[:-5], inner_embargo_block=blocks[-5],
        inner_validation_blocks=blocks[-4:], calibration_blocks=sorted(calibration.calendar_block.unique()),
        evaluation_blocks=sorted(test.calendar_block.unique()),
        counts=dict(training=len(train), calibration=len(calibration), evaluation=len(test)),
        training_partition_sha256=hashlib.sha256(train.to_csv(index=False).encode()).hexdigest(),
        selection_uses_calibration_or_evaluation=False,
        selected_C_at_grid_boundary=bool(selected in [grid[0], grid[-1]]),
    )
    # Freeze before computing evaluation outcomes or comparator scores.
    dump(out / "frozen_service_hazard_weights.json", artifact)
    frozen_digest = sha(out / "frozen_service_hazard_weights.json")
    restored = LearnedServiceHazard.from_dict(json.loads((out / "frozen_service_hazard_weights.json").read_text()))
    rows = []
    for k, cause in enumerate(model.causes):
        rows.append(dict(event_category=cause, term="intercept_vs_no_event", coefficient=model.intercepts[k]))
        rows.extend(dict(event_category=cause, term=name, coefficient=float(value))
                    for name, value in zip(model.coefficient_names, model.weights[k]))
    pd.DataFrame(rows).to_csv(out / "learned_coefficients.csv", index=False)
    pd.DataFrame(dict(feature=dataset.feature_columns, training_median=model.medians,
                      training_mean=model.means, training_scale=model.scales)).to_csv(out / "training_preprocessing.csv", index=False)
    predictions = restored.predict_survival(test)
    np.testing.assert_array_equal(predictions, model.predict_survival(test))
    incidence = restored.predict_cumulative_incidence(test)
    np.testing.assert_allclose(incidence.sum(axis=2) + predictions, 1.0, atol=1e-12)
    km = KaplanMeierModel().fit(train)
    forecast_sets = {model.name: predictions, "training_kaplan_meier": km.predict_survival(test, horizons)}
    # Existing benchmark is compared only after verifying episode identities.
    published = pd.read_csv(FROZEN / "results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz", float_precision="round_trip")
    for name in ("calibrated_competing_risk", "linear_discrete_hazard"):
        ref = published[published.pipeline.eq(name)]
        first = ref[ref.horizon_bins.eq(1)].sort_values("test_row_index")
        for column in ("episode_id", "duration_bins", "event", "cause"):
            if not np.array_equal(first[column].to_numpy(), test[column].to_numpy()):
                raise ValueError(f"original cohort alignment failed: {column}")
        forecast_sets["existing_" + name] = ref.pivot(index="test_row_index", columns="horizon_bins", values="predicted_survival").sort_index().to_numpy()
    metrics, horizon_rows = [], []
    for name, values in forecast_sets.items():
        metrics.append(dict(model=name, **evaluate_survival_predictions(test, values, horizons)))
        for j, h in enumerate(horizons):
            known, outcome, weights = ipcw_survival_targets(test, h)
            horizon_rows.append(dict(model=name, horizon_minutes=5*h, n_known=int(known.sum()),
                n_events=int((known & (outcome == 0)).sum()),
                ipcw_brier=float(np.mean(weights * (outcome-values[:, j])**2)),
                weighted_mean_prediction=float(weights @ values[:, j] / weights.sum()),
                weighted_observed_survival=float(weights @ outcome / weights.sum())))
    pd.DataFrame(metrics).to_csv(out / "evaluation_metrics.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(out / "horizon_metrics.csv", index=False)
    duration = restored.expected_usable_seconds(test)
    pd.DataFrame(dict(test_row_index=np.arange(len(test)),
                      predicted_usable_seconds_through_3600=duration,
                      predicted_drop_probability_60min=1-predictions[:, -1])).to_csv(out / "service_duration_predictions.csv", index=False)
    np.savez_compressed(out / "evaluation_survival_and_incidence.npz", survival=predictions, cumulative_incidence=incidence)
    dump(out / "run_summary.json", dict(
        selected_C=selected, fit_summary=model.fit_summary, counts=artifact["provenance"]["counts"],
        frozen_artifact_sha256=frozen_digest,
        max_probability_conservation_error=float(np.abs(incidence.sum(axis=2)+predictions-1).max()),
        exact_json_prediction_roundtrip=True, mean_predicted_restricted_duration_seconds=float(duration.mean()),
        metrics=metrics,
        interpretation="Executed learned service weights; does not fit original physical SPACE weights or replace scheduler experiment forecasts",
    ))
    dump(out / "output_manifest.json", {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(dict(output=str(out), selected_C=selected, fit=model.fit_summary, metrics=metrics), indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
