"""Training-only post-review regularization and coefficient stability audit.

No calibration or evaluation outcomes are scored by this program. Bootstrap
ranges are descriptive stability ranges, not coverage-guaranteed intervals.
"""
from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
from run_learned_hazard_weights import (
    ROOT, LearnedServiceHazard, build_wetlinks_episodes, calendar_block_split,
    truncate, evaluate_survival_predictions, dump, sha,
)


def common_coordinates(model, reference):
    """Express logits in reference standardized coordinates for observed inputs.

    Missing-input imputation still uses each fitted model's own medians.
    This transformation compares slopes, not an imputation sensitivity claim.
    """
    if model.features != reference.features or model.causes != reference.causes:
        raise ValueError("incompatible features or absent event category")
    n = len(model.features)
    shift = (reference.means - model.means) / model.scales
    ratio = reference.scales / model.scales
    weights = model.weights.copy()
    intercepts = model.intercepts + model.weights[:, :n] @ shift
    weights[:, :n] *= ratio
    if "latency_mean_ms" in model.features:
        rtt = model.features.index("latency_mean_ms")
        weights[:, n] += model.weights[:, -1] * shift[rtt]
        weights[:, -1] *= ratio[rtt]
    return np.column_stack([intercepts, weights])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "upstream/paper2/data/external/wetlinks_dataset/Preprocessed_Data")
    p.add_argument("--output", type=Path, default=ROOT / "results/learned_weight_review_20261214")
    p.add_argument("--bootstrap", type=int, default=100)
    args = p.parse_args()
    if args.bootstrap < 2:
        raise ValueError("at least two resamples required")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    grid = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1., 10., 100.]
    dump(out / "protocol.json", dict(
        status="post-review exploratory training-only diagnostic",
        C_grid=grid, selection="original inner chronological training validation; one-week embargo",
        bootstrap_replicates=args.bootstrap, seed=20261214,
        resampling="whole calendar training weeks with replacement; preprocessing refitted; original published C=0.01 fixed",
        stability="leave-one-training-week-out and calendar-week bootstrap; common full-training coordinate system",
        intervals="2.5/97.5 percentile descriptive stability ranges, not confidence bounds",
        heldout_scoring=False, primary_results_changed=False,
        source_sha256={str(Path(__file__).relative_to(ROOT)): sha(__file__),
            "src/leo_service_survival/learned_hazard_weights.py": sha(ROOT / "src/leo_service_survival/learned_hazard_weights.py")},
        input_sha256={f.name: sha(f) for f in sorted(args.data.glob("analysis_data_*.csv"))},
    ))
    dataset = build_wetlinks_episodes(args.data)
    train, _, _ = calendar_block_split(truncate(dataset.frame, 12))
    blocks = sorted(train.calendar_block.unique())
    if len(blocks) < 8:
        raise ValueError("insufficient training calendar support")
    fit = train[train.calendar_block.isin(blocks[:-5])].copy().reset_index(drop=True)
    validation = train[train.calendar_block.isin(blocks[-4:])].copy().reset_index(drop=True)
    if pd.to_datetime(fit.analysis_label_resolution_time).max() >= pd.to_datetime(validation.start_time).min():
        raise ValueError("label leakage across chronological boundary")
    search = []
    for c in grid:
        model = LearnedServiceHazard(dataset.feature_columns, c=c).fit(fit, partition_role="development")
        search.append(dict(C=c, **evaluate_survival_predictions(validation, model.predict_survival(validation), tuple(range(1, 13)))))
    pd.DataFrame(search).to_csv(out / "expanded_training_selection.csv", index=False)
    selected = min(search, key=lambda r: (r["integrated_brier"], r["C"]))["C"]
    reference = LearnedServiceHazard(dataset.feature_columns, c=selected).fit(train)
    artifact = reference.to_dict()
    artifact["provenance"] = dict(training_blocks=blocks, selected_on_training_only=True,
        evaluation_performed=False, purpose="additional regularization/stability audit; original model retained")
    dump(out / "expanded_grid_training_fit.json", artifact)
    # Assess the actual published coefficients, not the sensitivity fit.
    reference = LearnedServiceHazard(dataset.feature_columns, c=0.01).fit(train)
    terms = ["intercept_vs_no_event", *reference.coefficient_names]
    center = common_coordinates(reference, reference)
    rows, fits = [], []
    rng = np.random.default_rng(20261214)
    cases = [("leave_week_out", i, [b for b in blocks if b != omitted]) for i, omitted in enumerate(blocks)]
    cases += [("week_bootstrap", i, rng.choice(blocks, len(blocks), replace=True).tolist()) for i in range(args.bootstrap)]
    for kind, index, sampled in cases:
        sample = pd.concat([train[train.calendar_block.eq(b)] for b in sampled], ignore_index=True)
        model = LearnedServiceHazard(dataset.feature_columns, c=0.01).fit(sample)
        fits.append(dict(kind=kind, replicate=index, blocks=sampled, fit_summary=model.fit_summary))
        # Retain rather than silently redraw missing-category replicates.
        if model.causes != reference.causes:
            fits[-1]["coefficient_comparison"] = "missing_event_category"
            continue
        values = common_coordinates(model, reference)
        fits[-1]["coefficient_comparison"] = "complete"
        for k, cause in enumerate(reference.causes):
            for j, term in enumerate(terms):
                rows.append(dict(kind=kind, replicate=index, category=cause, term=term,
                    coefficient=float(values[k, j]), reference=float(center[k, j])))
        if index % 20 == 0:
            print(f"{kind} {index}: fitted", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "coefficient_replicates.csv", index=False)
    summaries = []
    for (kind, category, term), group in raw.groupby(["kind", "category", "term"]):
        values = group.coefficient.to_numpy()
        baseline = float(group.reference.iloc[0])
        summaries.append(dict(kind=kind, category=category, term=term, reference=baseline,
            n=len(values), minimum=float(values.min()), maximum=float(values.max()),
            percentile_025=float(np.quantile(values, .025)), percentile_975=float(np.quantile(values, .975)),
            same_sign_fraction=float(np.mean(np.sign(values) == np.sign(baseline)))))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "coefficient_stability.csv", index=False)
    dump(out / "fit_ledger.json", fits)
    flags = {}
    for kind in ("leave_week_out", "week_bootstrap"):
        s = summary[summary.kind.eq(kind) & summary.term.ne("intercept_vs_no_event")]
        flags[kind] = dict(slopes=len(s), sign_changes=int((s.same_sign_fraction < 1).sum()),
            ranges_cross_zero=int(((s.percentile_025 <= 0) & (s.percentile_975 >= 0)).sum()))
    dump(out / "summary.json", dict(selected_C=selected, stability_C=0.01, boundary=selected in (grid[0], grid[-1]),
        training_weeks=len(blocks), training_episodes=len(train), inner_fit_weeks=blocks[:-5],
        inner_validation_weeks=blocks[-4:], selection=search, stability=flags,
        missing_category_replicates=sum(f["coefficient_comparison"] != "complete" for f in fits),
        no_evaluation_scored=True, primary_forecasts_unchanged=True))
    dump(out / "manifest.json", {f.name: sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    print(json.dumps(dict(selected_C=selected, stability=flags), indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
