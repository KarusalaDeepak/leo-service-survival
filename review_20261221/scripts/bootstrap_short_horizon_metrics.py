"""Conditional as-recorded-day intervals for frozen 5/10/15-min forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from review_common import ROOT, FROZEN, dump, sha
from leo_service_survival.metrics import ipcw_survival_targets

OUT=ROOT/'results/space_measured_bridge_20261216_v2/short_horizon_bootstrap.csv'
N=5000

def main():
    path=FROZEN/'results/r59_calibration/validated/evaluation_predictions.csv.gz'
    cal=pd.read_csv(FROZEN/'results/r59_calibration/validated/verified_episode_calendar.csv')
    allp=pd.read_csv(path,float_precision='round_trip').merge(
        cal[['test_row_index','as_recorded_day']],on='test_row_index',how='left',validate='many_to_one')
    rows=[];rng=np.random.default_rng(16122026)
    for h in (1,2,3):
        part=allp[allp.horizon_bins.eq(h)].reset_index(drop=True)
        known,y,w=ipcw_survival_targets(part,h)
        known=np.asarray(known,bool);y=np.asarray(y);w=np.asarray(w,float)
        p=part.frozen_logistic.to_numpy(float);days=part.as_recorded_day.to_numpy()
        day_values=sorted(set(days));indices={day:np.flatnonzero(days==day) for day in day_values}
        briers=[];aucs=[]
        for _ in range(N):
            sampled=rng.choice(day_values,size=len(day_values),replace=True)
            ix=np.concatenate([indices[d] for d in sampled if len(indices[d])])
            if not len(ix):continue
            # Match the frozen scoring code: divide the weighted Brier sum by
            # the full cohort size, including unknown outcomes with zero weight.
            briers.append(float(np.mean(w[ix]*(y[ix]-p[ix])**2)))
            eligible=known[ix]
            if len(np.unique(y[ix][eligible]))==2:
                aucs.append(float(roc_auc_score(y[ix][eligible],p[ix][eligible],
                                                sample_weight=w[ix][eligible])))
        auc_point=float(roc_auc_score(y[known],p[known],sample_weight=w[known]))
        brier_point=float(np.mean(w*(y-p)**2))
        rows.extend([
          dict(horizon_min=5*h,metric='IPCW Brier',point=brier_point,
               lo95=float(np.quantile(briers,.025)),hi95=float(np.quantile(briers,.975)),
               valid_bootstrap_draws=len(briers),resampled_days=len(day_values),known=int(known.sum()),
               failures=int(np.sum(known&(y==0))),unknown=int((~known).sum())),
          dict(horizon_min=5*h,metric='weighted AUC',point=auc_point,
               lo95=float(np.quantile(aucs,.025)),hi95=float(np.quantile(aucs,.975)),
               valid_bootstrap_draws=len(aucs),resampled_days=len(day_values),known=int(known.sum()),
               failures=int(np.sum(known&(y==0))),unknown=int((~known).sum()))])
    pd.DataFrame(rows).to_csv(OUT,index=False)
    dump(OUT.with_name('short_horizon_bootstrap_protocol.json'),{
        'status':'EXECUTED_CONDITIONAL_DAY_CLUSTER_BOOTSTRAP','replicates':N,
        'model':'frozen logistic forecast; no refitting',
        'interpretation':'Intervals resample as-recorded evaluation days within one 14-day span; they are not independent-campaign intervals. AUC intervals use only replicates containing both outcome classes.',
        'source_sha256':sha(path)})
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
