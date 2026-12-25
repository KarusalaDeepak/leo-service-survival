"""Summarize frozen WetLinks service forecasts at the two collection sites."""
from pathlib import Path
import numpy as np,pandas as pd
from review_common import ROOT

BASE=ROOT/'results/space_measured_bridge_20261216_v2/same_site_geometry'
SRC=ROOT/'support/frozen_r61/results/r59_calibration/validated'
OUT=BASE/'measured_site_forecasts_420s.csv'

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d=pd.read_csv(SRC/'evaluation_predictions.csv.gz')
    c=pd.read_csv(SRC/'verified_episode_calendar.csv')
    d=d.merge(c[['episode_id','as_recorded_day']],on='episode_id',how='left')
    d=d[d.horizon_bins.isin([1,2])].pivot(index=['episode_id','site','as_recorded_day'],
        columns='horizon_bins',values='frozen_logistic').reset_index()
    d['eust_420_s']=300*d[1]+120*d[2]
    d['isc_420_s']=300*d[1]*(1-d[1])+120*d[2]*(1-d[2])
    d['utility_420_s']=d.eust_420_s-.6*d.isc_420_s
    rng=np.random.default_rng(20261216);rows=[]
    for site,g in d.groupby('site'):
        days=sorted(g.as_recorded_day.unique())
        estimates={k:[] for k in ['eust_420_s','utility_420_s']}
        byday={day:g[g.as_recorded_day.eq(day)] for day in days}
        for _ in range(5000):
            chosen=rng.choice(days,len(days),replace=True)
            z=pd.concat([byday[x] for x in chosen],ignore_index=True)
            for k in estimates: estimates[k].append(float(z[k].mean()))
        for k,v in estimates.items():
            rows.append(dict(site=site,metric=k,n_episodes=len(g),n_days=len(days),mean=float(g[k].mean()),
                lo95=float(np.quantile(v,.025)),hi95=float(np.quantile(v,.975)),
                interpretation='conditional as-recorded-day bootstrap; service data Feb-Mar 2024'))
    pd.DataFrame(rows).to_csv(OUT,index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
