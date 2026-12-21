"""Recompute SPACE assumed-hazard E1 metrics at their native 15-s grid.

Measured WetLinks forecasts remain left-step integrated at 300 s.  The
engineering proxy is evaluated at the 15-s orbital integration grid used by
SPACE, avoiding an unnecessary 300-s quantization of the assumed model.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from review_common import ROOT, dump, sha

BASE=ROOT/'results/space_measured_bridge_20261216_v2'
PROFILE=BASE/'contact_profiles.csv'
INPUT=BASE/'e1_contact_metrics.csv'
OUT=BASE/'e1_native15_metrics.csv'
SUMMARY=BASE/'e1_native15_summary.csv'
ASSUMED={'alpha_geo':.001,'alpha_beam':.002,'alpha_rain':.005,
         'lambda_risk':.6,'geo_cap':.05}

def main():
    p=pd.read_csv(PROFILE,dtype={'sat':str}).set_index('key')
    d=pd.read_csv(INPUT,dtype={'sat':str})
    assumed=d.model.eq('assumed')
    for idx in d.index[assumed]:
        key=d.at[idx,'key'];r=p.loc[key]
        t=np.asarray(json.loads(r.profile_seconds),float)
        g=np.asarray(json.loads(r.profile_geo_basis),float)
        b=np.asarray(json.loads(r.profile_beam_base),float)
        rain=np.asarray(json.loads(r.profile_rain_base),float)
        h=np.clip(ASSUMED['alpha_geo']*g,0,ASSUMED['geo_cap'])+ASSUMED['alpha_beam']*b+ASSUMED['alpha_rain']*rain
        H=np.r_[0.,np.cumsum((h[:-1]+h[1:])*.5*np.diff(t))]
        s=np.exp(-H);dur=float(d.at[idx,'duration_s'])
        grid=np.r_[t[t<dur],dur];sv=np.interp(grid,t,s)
        eust=float(np.trapz(sv,x=grid));isc=float(np.trapz(sv*(1-sv),x=grid))
        d.at[idx,'eust_s']=eust;d.at[idx,'isc_s']=isc
        d.at[idx,'utility_s']=eust-ASSUMED['lambda_risk']*isc
        d.at[idx,'overestimation']=(dur-eust)/dur
        d.at[idx,'drop_probability']=1-float(np.interp(dur,t,s))
    d.to_csv(OUT,index=False)
    summary=d.groupby('model').agg(n=('key','nunique'),duration_mean_s=('duration_s','mean'),
        eust_mean_s=('eust_s','mean'),overestimation_mean=('overestimation','mean'),
        drop_probability_mean=('drop_probability','mean'),isc_mean_s=('isc_s','mean'),
        utility_mean_s=('utility_s','mean')).reset_index()
    summary.to_csv(SUMMARY,index=False)
    dump(BASE/'e1_native15_protocol.json',{
      'status':'RECOMPUTED_NATIVE_RESOLUTION',
      'assumed_model':'SPACE engineering hazard proxies; alpha_geo=.001, alpha_beam=.002, alpha_rain=.005, lambda=.6',
      'assumed_resolution':'15-s orbital grid, trapezoidal survival integration, actual contact start phase for periodic beam proxy',
      'measured_resolution':'frozen WetLinks forecast is held in left-step 300-s bins; no sub-bin inference',
      'evidence_boundary':'WetLinks episodes are assigned to contacts by hashed weighted sampling; asynchronous synthetic bridge, not paired RF observation',
      'source_sha256':{'contacts':sha(ROOT/'results/orbit_refresh_20261213/contacts.csv'),'profiles':sha(PROFILE),'input_metrics':sha(INPUT)}})
    print(summary.to_string(index=False))

if __name__=='__main__':main()
