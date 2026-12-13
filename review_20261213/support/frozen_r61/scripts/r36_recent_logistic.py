"""Same-period logistic comparator; no evaluation labels in fitting."""
import numpy as np
import pandas as pd
import run_r30_wetlinks_eo_trace as r30


def fit_logistic(x, y, weight, c=0.03):
    """Newton fit of sum-weighted log loss + slope^2/(2C)."""
    x, y, weight = map(lambda z: np.asarray(z, dtype=float), (x, y, weight))
    design = np.column_stack((np.ones(len(x)), x))
    rate = np.clip(np.average(y, weights=weight), 1e-6, 1 - 1e-6)
    theta = np.array([np.log(rate / (1 - rate)), 0.0])
    penalty = np.diag([0.0, 1 / c])
    def loss(t):
        z = design @ t
        return np.sum(weight * (np.logaddexp(0, z) - y * z)) + t @ penalty @ t / 2
    for iteration in range(100):
        z = design @ theta
        prob = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
        grad = design.T @ (weight * (prob - y)) + penalty @ theta
        hessian = design.T @ ((weight * prob * (1 - prob))[:, None] * design) + penalty
        if np.max(np.abs(grad)) < 1e-8:
            break
        step = np.linalg.solve(hessian, grad)
        scale = 1.0
        current = loss(theta)
        while scale > 1e-10 and loss(theta - scale * step) > current:
            scale /= 2
        theta -= scale * step
    return theta, float(np.max(np.abs(grad))), iteration + 1


def add_updated_logistic(adjusted):
    out = adjusted.copy()
    out["updated_logistic"] = np.nan
    audits = []
    for h in r30.HORIZONS:
        part = out[out.horizon_bins == h]
        train = part[part.analysis_block.isin(r30.DEVELOPMENT_BLOCKS)]
        known, target, weights = r30.ipcw_survival_targets(train, h)
        failures = int(np.sum(known & (target == 0)))
        if int(known.sum()) < 25 or failures < 5:
            prediction = part.frozen_logistic.to_numpy(float)
            alpha = beta = gradient = np.nan
            iterations = 0
            status = "frozen_fallback"
        else:
            raw = np.clip(train.loc[known, "raw"].to_numpy(float), 1e-6, 1 - 1e-6)
            theta, gradient, iterations = fit_logistic(np.log(raw / (1 - raw)), target[known], weights[known])
            alpha, beta = theta
            raw_all = np.clip(part.raw.to_numpy(float), 1e-6, 1 - 1e-6)
            prediction = 1 / (1 + np.exp(-np.clip(alpha + beta * np.log(raw_all / (1 - raw_all)), -700, 700)))
            status = "updated_logistic"
        out.loc[part.index, "updated_logistic"] = prediction
        audits.append(dict(horizon_bins=h, known=int(known.sum()), failures=failures,
                           intercept=alpha, slope=beta, gradient_max=gradient,
                           iterations=iterations, status=status, c=0.03,
                           fit_blocks="W07-W08 only"))
    wide = out.pivot(index="test_row_index", columns="horizon_bins", values="updated_logistic")
    wide = wide.reindex(columns=r30.HORIZONS)
    wide.iloc[:, :] = np.minimum.accumulate(wide.to_numpy(), axis=1)
    out["updated_logistic"] = [wide.loc[rid, h] for rid, h in zip(out.test_row_index, out.horizon_bins)]
    rows = []
    evaluation = out[out.analysis_block.isin(r30.EVALUATION_BLOCKS)]
    for h, part in evaluation.groupby("horizon_bins"):
        known, target, weight = r30.ipcw_survival_targets(part, h)
        observed = np.sum(weight * target) / np.sum(weight)
        for method in ("frozen_logistic", "recent_rate", "updated_logistic", "temporal_isotonic"):
            p = part[method].to_numpy(float)
            rows.append(dict(horizon_bins=h, horizon_minutes=5*h, method=method,
                             episodes=len(part), evaluable=int(known.sum()),
                             observed_survival=observed, mean_prediction=p.mean(),
                             absolute_gap=abs(observed-p.mean()), ipcw_brier=np.mean(weight*(target-p)**2)))
    return out, pd.DataFrame(rows), pd.DataFrame(audits)
