"""Descriptive rank agreement inside the 30-minute choice windows."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from review_common import ROOT, dump, sha

BASE=ROOT/'results/space_measured_bridge_20261216_v2'
OUT=BASE/'within_window_rank_agreement'
SITES=('fairbanks','kiruna','hyderabad','canberra')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():raise FileExistsError(f'Output already exists: {OUT}')
    protocol=dict(status='DESCRIPTIVE_FOLLOWUP_FROZEN_BEFORE_COMPUTATION',
      candidate_rule='top 20 satellites at Fairbanks, Kiruna, Hyderabad and Canberra; 10-degree elevation mask; candidates start in the next 30 minutes.',
      epochs='5-minute start grid across the same generated orbital day.',
      criteria={'geometry':'contact duration','SPACE':'risk-adjusted SPACE utility','measured':'frozen logistic EUST minus 0.6 integrated uncertainty penalty'},
      outputs='Within-window Spearman/Kendall rank correlations and top-1 identity agreement; windows with fewer than five candidates are omitted for correlation.',
      uncertainty='Descriptive windows overlap and share one generated orbital day; no inferential interval is claimed.')
    dump(protocol_path,protocol)
    contacts=pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str})
    contacts=contacts[(contacts['rank']<20)&contacts.gs.isin(SITES)&contacts['mask'].eq(10)].copy()
    e1=pd.read_csv(BASE/'e1_native15_metrics.csv')
    e1=e1[e1.model.isin(['assumed','measured_frozen'])].pivot(index=['key','assignment'],columns='model',values='utility_s').reset_index()
    contacts=contacts.merge(e1,on='key',how='inner');contacts['geometry']=contacts.end-contacts.start
    rows=[]
    for assignment,g in contacts.groupby('assignment'):
      starts=g.start.to_numpy(float)
      for epoch in np.arange(0,86400,300,dtype=float):
        w=g[(g.start>=epoch)&(g.start<epoch+1800)]
        if len(w)<5:continue
        pairs=[('geometry','assumed'),('geometry','measured_frozen'),('assumed','measured_frozen')]
        for left,right in pairs:
          x=w[left].to_numpy(float);y=w[right].to_numpy(float)
          rows.append(dict(assignment=int(assignment),epoch_start_s=epoch,n_candidates=len(w),left=left,right=right,
            spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic),
            top1_same=bool(w.iloc[int(np.argmax(x))].key==w.iloc[int(np.argmax(y))].key)))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'window_metrics.csv',index=False)
    summary=frame.groupby(['left','right']).agg(windows=('epoch_start_s','nunique'),
      assignment_window_rows=('assignment','size'),mean_spearman=('spearman','mean'),median_spearman=('spearman','median'),
      mean_kendall=('kendall','mean'),median_kendall=('kendall','median'),top1_agreement=('top1_same','mean'),
      mean_candidates=('n_candidates','mean')).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    dump(OUT/'manifest.json',dict(status='EXECUTED_DESCRIPTIVE',window_rows=len(frame),
      protocol_sha256=sha(protocol_path),results_sha256={'window_metrics.csv':sha(OUT/'window_metrics.csv'),'summary.csv':sha(OUT/'summary.csv')},
      claim_boundary=protocol['uncertainty']))
    print(summary.to_string(index=False))

if __name__=='__main__':main()
