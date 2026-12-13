"""Audit the existing R47 experiment; do not refit on evaluation outcomes."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import run_r45_review as base

q = base.q
SEED, REPS = 48047, 20000


def crossed(data):
    # Shared draws across policies, comparators, endpoints and assignment laws.
    shapes = (20, 20)
    rng = np.random.default_rng(SEED)
    counts = [rng.multinomial(n, np.ones(n)/n, size=REPS) for n in shapes]
    out = []
    data = data.loc[data.pattern.str.startswith("new")]
    for law, frame in data.groupby("law"):
        for metric in ("completed", "goodput"):
            wide = frame.pivot(index=["pattern", "seed"], columns="policy", values=metric)
            for ref in ("edf", "frozen"):
                matrix = (wide.isotonic-wide[ref]).unstack("seed").sort_index().to_numpy()
                if metric == "goodput":
                    matrix *= 100
                assert matrix.shape == shapes and np.isfinite(matrix).all()
                reps = ((counts[0] @ matrix) * counts[1]).sum(axis=1)/matrix.size
                lo, hi = np.quantile(reps, [.025, .975])
                out.append(dict(law=law, metric=metric, reference=ref, mean=matrix.mean(),
                                ci_low=lo, ci_high=hi))
    return pd.DataFrame(out)


def diagnostics():
    f, _, _ = q.r30.calibrate_and_score(q.r30.load_frozen_predictions(
        q.ROOT/"results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"))
    f, _ = base.refit(f, base.tune(f).iloc[0].c)
    ev = f[f.analysis_block.isin(q.r30.EVALUATION_BLOCKS)]
    meta = ev[ev.horizon_bins.eq(12)]
    known, y, w = q.r30.ipcw_survival_targets(meta, 12)
    v = w[known]
    # Reconstruct the unbounded ratios at exactly the six landmark information states.
    maps = [base.curves(ev, name) for name in base.FORECASTS]
    ratios = []
    for a in (750,1650,2550):
        end = (a+600)//300
        for ack in (False,True):
            cutoff = (a if ack else a-300)//300
            for i in meta.loc[meta.duration_bins.gt(cutoff),"test_row_index"]:
                for m in maps:
                    curve = m[i]
                    ratios.append(curve[end-1]/max(1e-6,curve[cutoff-1]))
    return dict(episodes=len(meta), known=len(v), failures=int((y[known]==0).sum()),
                min_weight=float(v.min()), max_weight=float(v.max()), min_g=float(1/v.max()),
                effective_n=float(v.sum()**2/(v@v)), weighted_failure_mass=float(v@(1-y[known])/v.sum()),
                ratios=len(ratios), above_one=int((np.asarray(ratios)>1).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    dest = ap.parse_args().output
    dest.mkdir(parents=True, exist_ok=False)
    source = q.ROOT/"results/r47_sensitivity"
    summary = crossed(pd.read_csv(source/"runs.csv"))
    old = pd.read_csv(source/"contrasts.csv")
    keys = ["law","metric","reference"]
    np.testing.assert_allclose(summary.set_index(keys).sort_index()["mean"],
                               old.set_index(keys).sort_index()["mean"], atol=1e-12)
    summary.to_csv(dest/"paired_intervals.csv", index=False)
    (dest/"diagnostics.json").write_text(json.dumps(dict(**diagnostics(), bootstrap_seed=SEED,
                                                        replicates=REPS), indent=2)+"\n")
