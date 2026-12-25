"""Check archived arm-by-arm reproduction and report descriptive paired effects."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]/'results'
metrics=['completed','high_completed','delivered_percent','high_delivered_percent','chunk_actions']
key=['workload','assignment','arm']
data=pd.concat([pd.read_csv(f) for f in sorted((root/'alarm_joint').glob('72*.csv'))])
baseline=root/'space_measured_setup_overhead_20261221_v2/case_results.csv'
ref=pd.read_csv(baseline if baseline.exists() else root/'setup_sensitivity/case_results.csv')
def indexed(df):
    return df.set_index(key)[metrics].sort_index()
pd.testing.assert_frame_equal(indexed(data.query('alarm==300 and rho==0')),indexed(ref.query('setup_overhead_s==10')),check_dtype=False,rtol=0,atol=1e-9)
print('Original setting matches all 96 runs',flush=True)
assert len(data)==480 and not data.duplicated(key+['alarm','rho']).any()
out=[]
def report(name,df,n):
    g=indexed(df).xs('geometry_only',level='arm')
    assert len(g)==n
    for arm in ['space_assumed','measured_frozen']:
        d=indexed(df).xs(arm,level='arm')-g
        assert len(d)==n and d.notna().all().all()
        out.append(dict(setting=name,arm=arm,pairs=n,**d.mean().to_dict(),changed_outcomes=int(d[metrics[:4]].abs().gt(1e-9).any(axis=1).sum())))
for (lag,rho),df in data.groupby(['alarm','rho']):
    report(f'lag={lag} rho={rho}',df,32)
for day in ('2026-12-14','2026-12-15'):
    report(day,pd.read_csv(root/('day_'+day)/'runs.csv'),8)
result=pd.DataFrame(out)
result.to_csv(root/'alarm_day_contrasts.csv',index=False)
print(result.round(5).to_string(index=False))
