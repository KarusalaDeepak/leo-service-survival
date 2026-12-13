"""One forward validation split, followed by refit and descriptive scoring."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import run_r30_wetlinks_eo_trace as r30
from r36_recent_logistic import fit_logistic, add_updated_logistic
from run_r37_review_diagnostics import discrimination, METHODS

C_GRID = (.03, .1, .3, 1., 3., 10., 30., 100.)


def fit(part, h, c):
    known, y, w = r30.ipcw_survival_targets(part, h)
    if known.sum() < 25 or (known & (y == 0)).sum() < 5 or not (known & (y == 1)).any():
        return None
    theta, grad, _ = fit_logistic(logit(part.raw.to_numpy()[known]), y[known], w[known], c)
    if grad > 1e-5:
        raise ArithmeticError("logistic fit failed to converge")
    return theta


def logit(raw):
    p = np.clip(raw, 1e-6, 1-1e-6)
    return np.log(p / (1-p))


def predict(part, theta):
    if theta is None:
        return part.frozen_logistic.to_numpy()
    return 1 / (1 + np.exp(-np.clip(theta[0] + theta[1]*logit(part.raw.to_numpy()), -700, 700)))


def tune(frame):
    by_c = []
    dev = frame[frame.analysis_block.isin(r30.DEVELOPMENT_BLOCKS)]
    for c in C_GRID:
        errors = []
        for h, part in dev.groupby("horizon_bins"):
            train = part[part.analysis_block.eq(r30.DEVELOPMENT_BLOCKS[0])]
            valid = part[part.analysis_block.eq(r30.DEVELOPMENT_BLOCKS[1])]
            theta = fit(train, h, c)
            if theta is None:
                continue
            known, y, w = r30.ipcw_survival_targets(valid, h)
            if known.sum() >= 25 and (known & (y == 0)).sum() >= 5 and (known & (y == 1)).any():
                errors.append(np.mean(w*(y-predict(valid, theta))**2))
        if not errors:
            raise ValueError("no supported forward validation horizons")
        by_c.append(dict(c=c, brier=np.mean(errors), horizons=len(errors)))
    return pd.DataFrame(by_c).sort_values(["brier", "c"])


def refit(frame, c):
    out = frame.copy()
    coefficients = []
    for h, part in out.groupby("horizon_bins"):
        theta = fit(part[part.analysis_block.isin(r30.DEVELOPMENT_BLOCKS)], h, c)
        out.loc[part.index, "forward_logistic"] = predict(part, theta)
        coefficients.append(dict(minutes=h*5, c=c, intercept=theta[0] if theta is not None else np.nan,
                                 slope=theta[1] if theta is not None else np.nan))
    wide = out.pivot(index="test_row_index", columns="horizon_bins", values="forward_logistic")
    wide.loc[:, :] = np.minimum.accumulate(wide.to_numpy(), axis=1)
    out["forward_logistic"] = [wide.loc[i, h] for i, h in zip(out.test_row_index, out.horizon_bins)]
    return out, pd.DataFrame(coefficients)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    adjusted, _, _ = r30.calibrate_and_score(r30.load_frozen_predictions(a.predictions))
    adjusted, _, fixed = add_updated_logistic(adjusted)
    grid = tune(adjusted)
    adjusted, coef = refit(adjusted, grid.iloc[0].c)
    rows = []
    evaluation = adjusted[adjusted.analysis_block.isin(r30.EVALUATION_BLOCKS)]
    for h, part in evaluation.groupby("horizon_bins"):
        known, y, w = r30.ipcw_survival_targets(part, h)
        for name in (*METHODS, "forward_logistic"):
            scores = part[name].to_numpy()
            auc, ties = discrimination(scores[known], y[known], w[known])
            rows.append(dict(minutes=h*5, forecast=name, ipcw_auc=auc, cross_class_ties=ties,
                             brier=np.mean(w*(y-scores)**2), mean=scores.mean(),
                             observed=np.average(y, weights=w), pool_mean=scores[known].mean()))
    scores = pd.DataFrame(rows)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, data in (("forward_validation_grid", grid), ("forward_coefficients", coef),
                       ("fixed_coefficients", fixed), ("horizon_scores", scores)):
        data.to_csv(a.output / (name+".csv"), index=False)
    print(grid.to_string(index=False))
    print(coef[coef.minutes.eq(60)].to_string(index=False))
    print(fixed[fixed.horizon_bins.eq(12)].to_string(index=False))
    print(scores[scores.minutes.isin((15,30,60))].to_string(index=False))


if __name__ == "__main__":
    main()
