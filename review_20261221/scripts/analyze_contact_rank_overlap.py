"""Top-k contact-preference overlap by decision epoch (conditional bootstrap)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from review_common import ROOT, prediction_pool

BASE=ROOT/'results/space_measured_bridge_20261216_v2'
OUT=BASE/'e1_rank_overlap'
SITES=('fairbanks','kiruna','hyderabad','canberra')
N_BOOT=1000

def util(duration,curve,lam=.6):
    left=float(duration);e=0.;v=0.
    for p in curve:
        w=min(300.,left)
        if w<=0:break
        p=float(np.clip(p,0,1));e+=w*p;v+=w*p*(1-p);left-=w
    if left>0:
        p=float(curve[-1]);e+=left*p;v+=left*p*(1-p)
    return e-lam*v

def overlap(scores_a,scores_b,candidate_sets):
    vals=[];keys=np.arange(len(scores_a))
    for idx in candidate_sets:
        if len(idx)<3:continue
        # Stable deterministic tie-breaking by contact row index.
        order_a=np.lexsort((keys[idx],-scores_a[idx]));order_b=np.lexsort((keys[idx],-scores_b[idx]))
        a=set(idx[order_a[:3]]);b=set(idx[order_b[:3]])
        vals.append((int(idx[order_a[0]]==idx[order_b[0]]),len(a&b)/len(a|b)))
    return np.asarray(vals,float)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    contacts=pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str})
    contacts=contacts[(contacts['rank']<20)&contacts.gs.isin(SITES)&contacts['mask'].eq(10)].copy()
    e1=pd.read_csv(BASE/'e1_native15_metrics.csv')
    fixed=e1[e1.model.eq('assumed')].drop_duplicates('key')[['key','utility_s']].rename(columns={'utility_s':'u_assumed_s'})
    contacts=contacts.merge(fixed,on='key',how='inner')
    contacts['duration_s']=contacts.end-contacts.start
    contacts=contacts.sort_values('key').reset_index(drop=True)
    starts=contacts.start.to_numpy(float)
    candidate_sets=[np.where((starts>=epoch)&(starts<epoch+1800))[0] for epoch in np.arange(0,86400,300)]
    pool=prediction_pool()
    # Replace the model-week label with verified as-recorded calendar day.
    calendar=pd.read_csv(ROOT/'support/frozen_r61/results/r59_calibration/validated/verified_episode_calendar.csv')
    pool=pool.merge(calendar[['episode_id','as_recorded_day']],on='episode_id',how='left')
    days=sorted(pool.as_recorded_day.dropna().unique())
    day_groups={d:g for d,g in pool.groupby('as_recorded_day')}
    point=[]
    for assignment in range(7201,7205):
        subset=e1[(e1.assignment.eq(assignment))&(e1.model.eq('measured_frozen'))].set_index('key')
        measured=np.array([subset.loc[k,'utility_s'] for k in contacts.key])
        score_map={'duration_s':contacts.duration_s.to_numpy(float),
                   'u_assumed_s':contacts.u_assumed_s.to_numpy(float),
                   'u_measured':measured}
        for a,b in [('duration_s','u_assumed_s'),('duration_s','u_measured'),('u_assumed_s','u_measured')]:
            z=overlap(score_map[a],score_map[b],candidate_sets)
            point.append(dict(assignment=assignment,left=a,right=b,epochs=len(z),
                top1_overlap=float(z[:,0].mean()) if len(z) else float('nan'),
                top3_jaccard=float(z[:,1].mean()) if len(z) else float('nan')))
    pd.DataFrame(point).to_csv(OUT/'assignment_point_estimates.csv',index=False)
    rng=np.random.default_rng(20261216);boots=[]
    for b in range(N_BOOT):
        selected_days=rng.choice(days,size=len(days),replace=True)
        sample=pd.concat([day_groups[d] for d in selected_days],ignore_index=True)
        values=[]
        for key,duration in zip(contacts.key,contacts.duration_s):
            h=hashlib.sha256(f'{b}:{key}'.encode()).digest()
            ep=sample.iloc[int.from_bytes(h[:8],'big')%len(sample)]
            values.append(util(duration,ep.frozen_logistic_curve))
        score_map={'duration_s':contacts.duration_s.to_numpy(float),
                   'u_assumed_s':contacts.u_assumed_s.to_numpy(float),
                   'u_measured':np.asarray(values)}
        for a,c in [('duration_s','u_assumed_s'),('duration_s','u_measured'),('u_assumed_s','u_measured')]:
            z=overlap(score_map[a],score_map[c],candidate_sets)
            if len(z):boots.append(dict(draw=b,left=a,right=c,top1_overlap=float(z[:,0].mean()),top3_jaccard=float(z[:,1].mean())))
    boot=pd.DataFrame(boots);boot.to_csv(OUT/'bootstrap_draws.csv',index=False)
    summary=[]
    for (a,b),g in boot.groupby(['left','right']):
        summary.append(dict(left=a,right=b,draws=g.draw.nunique(),
            top1_lo95=g.top1_overlap.quantile(.025),top1_hi95=g.top1_overlap.quantile(.975),
            top3_jaccard_lo95=g.top3_jaccard.quantile(.025),top3_jaccard_hi95=g.top3_jaccard.quantile(.975),
            interpretation='conditional as-recorded-day bootstrap over one 14-day evaluation span; synthetic contact assignment'))
    pd.DataFrame(summary).to_csv(OUT/'bootstrap_intervals.csv',index=False)
    protocol={'status':'EXECUTED_CONDITIONAL_RANK_AUDIT','epoch_definition':'every 300 seconds; candidates are anchor-setting contacts starting within the next 1800 seconds; all four anchor sites and top-20 satellites, 10-degree mask',
      'top1':'indicator that the highest-ranked contact is identical under both criteria',
      'top3':'Jaccard overlap of the top-three contact sets',
      'bootstrap':'1000 draws resampling 14 as-recorded service-data days; conditional on one orbital day and synthetic hashed assignment; not independent campaign uncertainty'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(pd.DataFrame(point).groupby(['left','right'])[['top1_overlap','top3_jaccard']].mean().to_string())
    print(pd.DataFrame(summary).to_string(index=False))

if __name__=='__main__':main()
