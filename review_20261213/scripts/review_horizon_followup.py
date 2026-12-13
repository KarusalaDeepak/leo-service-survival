"""Post-review diagnostics on frozen forecasts and action logs; no policy tuning."""
from review_common import ROOT, FROZEN, dump, sha
import gzip, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from leo_service_survival.metrics import ipcw_survival_targets

OUT=ROOT/'results/reviewer_experiments_2026-12-13'

def main():
    dest=OUT/'horizon_followup';dest.mkdir(exist_ok=True)
    source=FROZEN/'results/r59_calibration/validated/evaluation_predictions.csv.gz'
    df=pd.read_csv(source,float_precision='round_trip');rows=[]
    for h in (1,2,3,4,6,12):
        part=df[df.horizon_bins.eq(h)]
        known,y,w=ipcw_survival_targets(part,h)
        for method in ('frozen_logistic','recent_rate','forward_logistic','continuous_isotonic'):
            p=part[method].to_numpy();x=logit(np.clip(p[known],1e-8,1-1e-8))
            yy=y[known];ww=w[known]
            slope=None
            if np.ptp(x)>1e-10 and len(np.unique(yy))==2:
                def objective(b):
                    eta=b[0]+b[1]*x
                    return np.sum(ww*(np.logaddexp(0,eta)-yy*eta))/ww.sum()
                fit=minimize(objective,[0.,1.],method='BFGS',tol=1e-9)
                if np.isfinite(fit.fun) and np.linalg.norm(fit.jac)<1e-5:slope=float(fit.x[1])
            rows.append(dict(minutes=5*h,method=method,total=len(part),known=int(known.sum()),
                failures=int(np.sum(known&(y==0))),unknown=int((~known).sum()),
                brier=float(np.mean(w*(y-p)**2)),gap=float(w@(p-y)/w.sum()),
                slope=slope,auc=float(roc_auc_score(yy,p[known],sample_weight=ww))))
    pd.DataFrame(rows).to_csv(dest/'horizon_metrics.csv',index=False)
    contacts=pd.read_csv(OUT/'geometry/contacts.csv').set_index('key')
    traces={}
    with gzip.open(OUT/'geometry/primary/traces.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line)
            if r['arm'] in ('rolling_nominal','rolling_isotonic'):traces.setdefault(r['case'],{})[r['arm']]=r
    actions=[]
    for case,pair in traces.items():
        a=pair['rolling_isotonic'];b=pair['rolling_nominal']
        first=next(((x,y) for x,y in zip(a['actions'],b['actions']) if x!=y),None)
        if first is None:continue
        x,y=first
        same=x[:3]==y[:3]
        c=contacts.loc[x[2]]
        fit=same and x[0]+10+max(x[3],y[3])<=c.end+1e-6
        actions.append(dict(case=case,scenario=a['scenario'],same_time_job_contact=same,
            duration_changed=x[3]!=y[3],both_fit_contact=bool(fit),
            isotonic_seconds=x[3],nominal_seconds=y[3],remaining_seconds=c.end-x[0],
            contact_minutes=(c.end-c.start)/60))
    action_frame=pd.DataFrame(actions)
    assert len(traces)==320
    comparable=action_frame.same_time_job_contact & action_frame.duration_changed
    assert action_frame.loc[comparable,'both_fit_contact'].all()
    assert len(rows)==24 and all(r['known']+r['unknown']==383 for r in rows)
    pd.DataFrame(actions).to_csv(dest/'first_action_feasibility.csv',index=False)
    dump(dest/'manifest.json',dict(status='EXECUTED',post_review=True,refitting=False,
        forecast_sha256=sha(source),script_sha256=sha(__file__),
        slope='Unpenalized IPCW weighted logistic diagnostic; not model recalibration; constant forecasts not identifiable',
        gap='IPCW weighted predicted minus observed survival; signed calibration-in-the-large error',
        interpretation='Same reused cohort and action logs; no new independent evaluation'))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(actions).groupby('scenario')[['same_time_job_contact','duration_changed','both_fit_contact']].sum())

if __name__=='__main__':main()
