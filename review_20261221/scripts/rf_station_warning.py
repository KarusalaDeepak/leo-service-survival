"""Exploratory: two low RF samples, not an outage. One eligible origin per pass."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from run_l2d2_rf_link_quality import aligned_passes

root=Path(__file__).resolve().parents[1]
rows=[]
for archive in sorted((root/'data/external/validation_candidates_20261213/l2d2/SatelliteLinkData').glob('*_metadata.tar.gz')):
    for f in aligned_passes(archive)[0]:
        s=f.groupby('epoch').ebno_db.mean().dropna()
        if len(s)<3: continue
        t=s.index.to_numpy()-s.index[0]
        y=s.to_numpy()
        # Fixed forecast origin 60 s; require readings through 120 s.
        z=t[t<=120]
        if z[-1]<120 or np.diff(z).max()>5: continue
        x=y[t<=60][-1]
        future=y[(t>60)&(t<=120)]
        for cut in (8,10,12):
            if x<cut: continue
            low=future<cut
            rows.append([f.station.iloc[0],cut,y[0],x,int(any(low[:-1]&low[1:]))])
    print(archive.name,len(rows),flush=True)
df=pd.DataFrame(rows,columns=['site','cut','stale','fresh','event'])
out=[]
for (site,cut),test in df.groupby(['site','cut']):
    train=df[(df.site!=site)&(df.cut==cut)]
    rec=dict(site=site,cut=cut,n=len(test),events=test.event.sum(),training=len(train))
    for col in ['stale','fresh']:
        model=LogisticRegression(C=1).fit(train[[col]],train.event)
        p=model.predict_proba(test[[col]])[:,1]
        rec[col+'_auc']=roc_auc_score(test.event,p) if test.event.nunique()>1 else np.nan
        rec[col+'_brier']=np.mean((test.event-p)**2)
    rec['base_brier']=np.mean((test.event-train.event.mean())**2)
    out.append(rec)
assert len(out)==12
pd.DataFrame(out).to_csv(root/'results/rf_station_warning.csv',index=False)
