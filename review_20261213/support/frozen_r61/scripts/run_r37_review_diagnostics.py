"""Descriptive calibration/pool diagnostics and paired assignment intervals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import run_r30_wetlinks_eo_trace as r30
from r36_recent_logistic import add_updated_logistic

METHODS = ("raw", "frozen_logistic", "recent_rate",
           "updated_logistic", "temporal_isotonic")


def discrimination(p, y, w):
    survivors, failures = y == 1, y == 0
    delta = p[survivors, None] - p[None, failures]
    weights = w[survivors, None] * w[None, failures]
    if not weights.sum():
        return np.nan, np.nan
    return (np.average((delta > 0) + .5 * (delta == 0), weights=weights),
            np.average(delta == 0, weights=weights))


def occupancy(root):
    rows = []
    rng = np.random.default_rng(3701)
    draws = rng.integers(0, 20, size=(20000, 20))
    for panel in ("native", "duration", "native_early", "duration_early"):
        runs = pd.read_csv(root / f"r36_information_{panel}_2026-11-20/runs.csv")
        for (load, overhead), group in runs.groupby(["load", "overhead"]):
            paired = group.pivot(index="seed", columns="policy", values="occupied_seconds").sort_index()
            if list(paired.index) != list(range(20)) or paired.isna().any().any():
                raise ValueError("incomplete assignment pairing")
            for comparator in ("edf", "frozen"):
                d = (paired["isotonic"] - paired[comparator]).to_numpy()
                lo, hi = np.quantile(d[draws].mean(axis=1), [.025, .975])
                rows.append(dict(panel=panel, load=load, overhead=overhead, comparator=comparator,
                                 mean_seconds=d.mean(), lower_seconds=lo, upper_seconds=hi))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    for arg in ("predictions", "results", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    adjusted, _, _ = r30.calibrate_and_score(r30.load_frozen_predictions(a.predictions))
    adjusted, _, _ = add_updated_logistic(adjusted)
    evaluation = adjusted[adjusted.analysis_block.isin(r30.EVALUATION_BLOCKS)]
    rows = []
    for h, part in evaluation.groupby("horizon_bins"):
        known, y, w = r30.ipcw_survival_targets(part, h)
        pool = part.evaluable_at_horizon.eq(True).to_numpy()
        if not np.array_equal(known, pool):
            raise ValueError("queue-pool filter disagrees with target evaluability")
        for name in METHODS:
            scores = part[name].to_numpy(float)
            auc, ties = discrimination(scores[known], y[known], w[known])
            rows.append(dict(minutes=5*h, forecast=name, n=len(part), pool_n=int(pool.sum()),
                             ipcw_survival=np.average(y, weights=w), pool_survival=y[pool].mean(),
                             population_mean=scores.mean(), pool_mean=scores[pool].mean(),
                             ipcw_auc=auc, cross_class_tie_fraction=ties))
    cal = pd.DataFrame(rows)
    paired = occupancy(a.results)
    a.output.mkdir(parents=True, exist_ok=False)
    cal.to_csv(a.output / "pool_and_discrimination.csv", index=False)
    paired.to_csv(a.output / "paired_occupancy_intervals.csv", index=False)
    print(cal[cal.minutes.eq(60)].to_string(index=False))
    print(paired[paired.load.eq(1.3) & paired.overhead.eq(10)].to_string(index=False))


if __name__ == "__main__":
    main()
