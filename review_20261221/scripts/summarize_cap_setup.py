"""Pair the new capped replay to the archived default rolling setup sweep."""
from pathlib import Path
import pandas as pd
import numpy as np

results=Path(__file__).resolve().parents[1]/'results'
out=results/'cap_setup_dec25'
cap=pd.concat([pd.read_csv(f) for f in sorted(out.glob('72*_*.csv'))])
ref=pd.read_csv(results/'setup_sensitivity/case_results.csv')
keys=['workload','assignment','setup_overhead_s','arm']
metrics=['completed','high_completed','delivered_percent','high_delivered_percent','chunk_actions']
assert len(cap)==288 and not cap.duplicated(keys).any()
assert set(cap.setup_overhead_s)=={0,10,20}
data=pd.concat([cap.assign(limit=300),ref[ref.setup_overhead_s!=5].assign(limit=900)])
assert len(data)==576 and not data.duplicated(keys+['limit']).any()
data.groupby(['setup_overhead_s','limit','arm'])[metrics].mean().to_csv(out/'means.csv')
rng=np.random.default_rng(20261225)
w=rng.integers(8,size=(20000,8,1))
a=rng.integers(4,size=(20000,1,4))
rows=[]
for setup,group in data.groupby('setup_overhead_s'):
    for metric in metrics:
        frame=group.pivot(index=['workload','assignment'],columns=['limit','arm'],values=metric)
        assert frame.shape==(32,6) and not frame.isna().any().any()
        for k in frame:
            for control in sorted({(900,'geometry_only'),(k[0],'geometry_only'),(900,k[1])}):
                if control==k: continue
                diff=(frame[k]-frame[control]).to_numpy().reshape(8,4)
                lo,hi=np.quantile(diff[w,a].mean(axis=(1,2)),[.025,.975])
                rows.append([setup,*k,*control,metric,diff.mean(),lo,hi])
df=pd.DataFrame(rows,columns=['setup','cap','arm','base_cap','base_arm','metric','delta','lo','hi'])
df.sort_values(list(df.columns[:6])).to_csv(out/'paired.csv',index=False)
print(df.query('cap==300 and base_cap==900 and arm=="geometry_only"').round(4).to_string(index=False))
