"""Frozen-forecast censoring, site and monotonic-envelope sensitivity audit."""
from review_common import ROOT, FROZEN, sha, dump
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from leo_service_survival.metrics import ipcw_survival_targets
from leo_service_survival.stable_isotonic import StableIsotonicMap

def summarize(part, horizon, methods, scope):
    known, target, weights = ipcw_survival_targets(part, horizon)
    positive = weights[known]
    support = dict(scope=scope, horizon_minutes=5*horizon, episodes=len(part), known=int(known.sum()),
                   failures=int(np.sum(known & (target == 0))), unknown=int((~known).sum()),
                   weight_min=float(positive.min()), weight_median=float(np.median(positive)),
                   weight_p95=float(np.quantile(positive,.95)), weight_max=float(positive.max()),
                   effective_n=float(weights.sum()**2/(weights@weights)))
    rows=[]
    for cap in (None, 2., 5., 10., float(np.quantile(positive,.99))):
        w=weights if cap is None else np.minimum(weights,cap)
        for name in methods:
            p=part[name].to_numpy(float)
            rows.append(dict(**support, method=name, cap='none' if cap is None else cap,
                             weighted_brier=float(np.mean(w*(target-p)**2)),
                             normalized_brier=float(np.sum(w*(target-p)**2)/w.sum()),
                             observed=float(w@target/w.sum()), predicted=float(w@p/w.sum()),
                             auc=float(roc_auc_score(target[known],p[known],sample_weight=w[known]))
                             if len(np.unique(target[known]))==2 else None,
                             effective_n_after_cap=float(w.sum()**2/(w@w))))
    return support,rows

def main():
    out=ROOT/'results/reviewer_experiments_2026-12-13/forecast_diagnostics'
    out.mkdir(parents=True,exist_ok=True)
    source=FROZEN/'results/r59_calibration/validated/evaluation_predictions.csv.gz'
    df=pd.read_csv(source,float_precision='round_trip')
    methods=['frozen_logistic','recent_rate','forward_logistic','continuous_isotonic']
    supports=[];scores=[]
    groups=[('all383',df)]
    for site in sorted(df.site.unique()):
        groups.extend([(f'site:{site}',df[df.site.eq(site)]),(f'leave_out:{site}',df[df.site.ne(site)])])
    for block in sorted(df.analysis_block.unique()):groups.append((f'block:{block}',df[df.analysis_block.eq(block)]))
    for scope,group in groups:
        for h in range(1,13):
            s,r=summarize(group[group.horizon_bins.eq(h)],h,methods,scope);supports.append(s);scores.extend(r)
    pd.DataFrame(supports).to_csv(out/'weight_support.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'weight_cap_and_site_metrics.csv',index=False)
    rawsource=FROZEN/'results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz'
    raw=pd.read_csv(rawsource)
    original=raw[raw.pipeline.eq('calibrated_competing_risk')].rename(columns={'predicted_survival':'frozen_logistic'})
    original_support=[];original_scores=[]
    for h in range(1,13):
        s,r=summarize(original[original.horizon_bins.eq(h)],h,['frozen_logistic'],'original821')
        original_support.append(s);original_scores.extend(r)
    pd.DataFrame(original_support).to_csv(out/'original_cohort_weight_support.csv',index=False)
    pd.DataFrame(original_scores).to_csv(out/'original_cohort_weight_sensitivity.csv',index=False)
    raw=raw[raw.pipeline.eq('competing_risk_uncalibrated')][['test_row_index','horizon_bins','predicted_survival']]
    merged=df.merge(raw,on=['test_row_index','horizon_bins'],validate='one_to_one')
    maps=json.loads((FROZEN/'results/r52_stable_isotonic/stable_maps.json').read_text())['maps']
    merged['before_envelope']=0.
    for h in range(1,13):
        mask=merged.horizon_bins.eq(h)
        merged.loc[mask,'before_envelope']=(merged.loc[mask,'frozen_logistic'].to_numpy() if maps[str(h)] is None
            else StableIsotonicMap.from_dict(maps[str(h)]).predict(merged.loc[mask,'predicted_survival'].to_numpy()))
    wide=merged.pivot(index='test_row_index',columns='horizon_bins',values='before_envelope').sort_index()
    after=np.minimum.accumulate(wide.to_numpy(),axis=1)
    reference=df.pivot(index='test_row_index',columns='horizon_bins',values='continuous_isotonic').loc[wide.index]
    np.testing.assert_allclose(after,reference.to_numpy(),atol=1e-12,rtol=0)
    rows=[]
    for h in range(1,13):
        part=merged[merged.horizon_bins.eq(h)].sort_values('test_row_index')
        known,y,w=ipcw_survival_targets(part,h)
        before=part.before_envelope.to_numpy();post=after[:,h-1]
        bdiff=before[:,None]-before[None,:];adiff=post[:,None]-post[None,:]
        mask=np.triu(np.ones(bdiff.shape,dtype=bool),1)
        rows.append(dict(horizon_minutes=h*5,changed_predictions=int(np.sum(abs(before-post)>1e-12)),
                         brier_before=float(np.mean(w*(y-before)**2)),brier_after=float(np.mean(w*(y-post)**2)),
                         weighted_gap_before=float(w@(y-before)/w.sum()),weighted_gap_after=float(w@(y-post)/w.sum()),
                         strict_rank_reversals=int(np.sum(mask & (bdiff*adiff < -1e-20))),
                         pairs_tied_or_untied=int(np.sum(mask & ((abs(bdiff)<1e-12)!=(abs(adiff)<1e-12))))))
    pd.DataFrame(rows).to_csv(out/'envelope_effects.csv',index=False)
    # Identification bounds make no independent-censoring assumption.
    bounds=[]
    for h in range(1,13):
        part=df[df.horizon_bins.eq(h)];known,y,w=ipcw_survival_targets(part,h)
        bounds.append(dict(horizon_minutes=h*5,observed_successes=int(y[known].sum()),unknown=int((~known).sum()),
                           survival_all_unknown_fail=float(y[known].sum()/len(part)),
                           survival_all_unknown_survive=float((y[known].sum()+(~known).sum())/len(part))))
    pd.DataFrame(bounds).to_csv(out/'unknown_outcome_bounds.csv',index=False)
    # Report downlink-ready denominators from the original, recovered results.
    historical=FROZEN/'results/r61_rolling_repeat/runs.csv'
    if historical.exists():
        runs=pd.read_csv(historical)
        focal=runs[runs.load.eq(10.4)&runs.law.eq('ipcw')&runs.rho.eq(0)]
        denom=focal.groupby('arm')[['completed','released','ready']].mean().reset_index()
        denom['completion_percent_released']=100*denom.completed/denom.released
        denom['completion_percent_ready']=100*denom.completed/denom.ready
        denom.to_csv(out/'original_focal_denominators.csv',index=False)
    else:
        denom=pd.read_csv(out/'original_focal_denominators.csv')
    dump(out/'manifest.json',dict(status='EXECUTED',prediction_sha256=sha(source),
         raw_prediction_sha256=sha(rawsource),refitting=False,episodes=383,
         sites=sorted(df.site.unique()),envelope_reconstruction='matches archived output to 1e-12',
         historical_denominators_recomputed=historical.exists(),
         limitations=['site stratification is not leave-one-site-out training',
                      'weight truncation does not resolve informative censoring',
                      'previously inspected temporal cohort; exploratory diagnostics']))
    print(pd.DataFrame(rows).to_string(index=False))
    print(denom.to_string(index=False))

if __name__=='__main__':
    import json
    main()
