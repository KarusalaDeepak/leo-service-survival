"""Paired, crossed-workload/assignment summaries; never treat runs as missions."""
from review_common import ROOT, dump, sha
from pathlib import Path
import json
import gzip
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT=ROOT/'results/reviewer_experiments_2026-12-13'
METRICS=['completed','high_completed','delivered_percent','high_delivered_percent']

def contrast(frame, candidate, reference, metric, adjusted=False):
    wide=frame.pivot(index=['workload','assignment'],columns='arm',values=metric)
    delta=(wide[candidate]-wide[reference]).unstack('assignment').to_numpy()
    assert np.isfinite(delta).all()
    rng=np.random.default_rng(72113)
    wi=rng.integers(delta.shape[0],size=(20000,delta.shape[0]))
    ai=rng.integers(delta.shape[1],size=(20000,delta.shape[1]))
    boot=delta[wi[:,:,None],ai[:,None,:]].mean(axis=(1,2))
    alpha=.05/4 if adjusted else .05
    lo,hi=np.quantile(boot,[alpha/2,1-alpha/2])
    return dict(candidate=candidate,reference=reference,metric=metric,estimate=float(delta.mean()),
                low=float(lo),high=float(hi),adjusted_family_four=adjusted,
                workloads=delta.shape[0],assignments=delta.shape[1],paired_cases=delta.size,
                cases_positive=int((delta>1e-9).sum()),cases_negative=int((delta< -1e-9).sum()))

def main():
    target=OUT/'summary';target.mkdir(exist_ok=True)
    primary=pd.read_csv(OUT/'geometry/primary/runs.csv')
    sens=pd.read_csv(OUT/'geometry/sensitivity/runs.csv')
    assert json.loads((OUT/'geometry/primary/manifest.json').read_text())['runs']==len(primary)
    assert json.loads((OUT/'geometry/sensitivity/manifest.json').read_text())['runs']==len(sens)
    metrics=METRICS+['occupied_seconds','setup_seconds','post_onset_seconds','storage_rejections',
                     'runtime_seconds','milp_solves','milp_nonoptimal','milp_dispatch_rejections']
    means=primary.groupby(['scenario','arm'])[metrics].mean().reset_index()
    means.to_csv(target/'primary_means.csv',index=False)
    comparisons=[('rolling_isotonic','rolling_nominal'),('rolling_isotonic','rolling_recent'),
                 ('rolling_nominal','link_edf'),('rolling_nominal','rolling_milp'),
                 ('link_edf','geometry_edf'),('rolling_nominal','caed')]
    rows=[]
    for scenario,part in primary.groupby('scenario',sort=False):
        for candidate,reference in comparisons:
            for metric in METRICS:
                rows.append(dict(scenario=scenario,**contrast(part,candidate,reference,metric,
                     adjusted=scenario=='anchor' and (candidate,reference) in comparisons[:2])))
    contrasts=pd.DataFrame(rows);contrasts.to_csv(target/'primary_contrasts.csv',index=False)
    sensitivities=[]
    base=primary[primary.scenario.eq('anchor')&primary.workload.lt(7205)&primary.arm.isin(['rolling_nominal','rolling_isotonic'])]
    extended=pd.concat([sens,base],ignore_index=True)
    for key,part in extended.groupby(['rho','ack_delay','law','world']):
        for metric in METRICS:
            sensitivities.append(dict(zip(['rho','ack_delay','law','world'],key),
                 **contrast(part,'rolling_isotonic','rolling_nominal',metric)))
    pd.DataFrame(sensitivities).to_csv(target/'sensitivity_contrasts.csv',index=False)
    extended.groupby(['rho','ack_delay','law','world','arm'])[metrics].mean().to_csv(target/'sensitivity_means.csv')
    decisions=[]
    for scenario,part in primary.groupby('scenario'):
        wide=part.pivot(index=['workload','assignment'],columns='arm',values='action_sha256')
        for candidate,reference in comparisons[:2]:
            decisions.append(dict(scenario=scenario,candidate=candidate,reference=reference,
                                  changed_traces=int(wide[candidate].ne(wide[reference]).sum()),cases=len(wide)))
    pd.DataFrame(decisions).to_csv(target/'decision_changes.csv',index=False)
    # Compare paired complete action traces. These are descriptions, not
    # per-decision causal effects once the controllers' histories diverge.
    traces={}
    with gzip.open(OUT/'geometry/primary/traces.jsonl.gz','rt') as f:
        for line in f:
            record=json.loads(line)
            if record['arm'] in ('rolling_nominal','rolling_isotonic','rolling_recent'):
                traces.setdefault(record['case'],{})[record['arm']]=record
    details=[]
    for case,arms in traces.items():
        for reference in ('rolling_nominal','rolling_recent'):
            a=arms['rolling_isotonic'];b=arms[reference]
            def normalized(actions):
                return [(round(x[0],6),x[1],x[2],round(x[3],6)) for x in actions]
            aa=normalized(a['actions']);bb=normalized(b['actions'])
            first=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x!=y),None)
            if first is None and len(aa)!=len(bb):first=min(len(aa),len(bb))
            x=aa[first] if first is not None and first<len(aa) else None
            y=bb[first] if first is not None and first<len(bb) else None
            details.append(dict(case=case,scenario=a['scenario'],reference=reference,changed=aa!=bb,
                 first_divergent_action=first,
                 first_time_changed=x is not None and y is not None and x[0]!=y[0],
                 first_job_changed=x is not None and y is not None and x[1]!=y[1],
                 first_contact_changed=x is not None and y is not None and x[2]!=y[2],
                 first_duration_changed=x is not None and y is not None and x[3]!=y[3],
                 transmission_count_delta=len(aa)-len(bb),
                 reservation_release_count_delta=len(a['reservation_releases'])-len(b['reservation_releases'])))
    detailframe=pd.DataFrame(details)
    detailframe.to_csv(target/'paired_action_changes.csv',index=False)
    detailframe.groupby(['scenario','reference'])[['changed','first_time_changed','first_job_changed',
        'first_contact_changed','first_duration_changed','transmission_count_delta','reservation_release_count_delta']].agg(['sum','mean']).to_csv(target/'action_change_summary.csv')
    contacts=pd.read_csv(OUT/'geometry/contacts.csv')
    contactrows=[]
    for mask,part in contacts.groupby('mask'):
        duration=(part.end-part.start)/60
        contactrows.append(dict(elevation_mask=mask,contacts=len(part),minimum_minutes=duration.min(),
             median_minutes=duration.median(),maximum_minutes=duration.max(),
             fraction_under_5min=(duration<5).mean(),fraction_under_10min=(duration<10).mean(),
             budget_eligible_fraction=part.link_eligible.mean()))
    pd.DataFrame(contactrows).to_csv(target/'contact_support.csv',index=False)
    # Distinct panels prevent pooled metrics or unlike evidence units being conflated.
    focus=contrasts[(contrasts.candidate=='rolling_isotonic')&(contrasts.reference=='rolling_nominal')]
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.35),layout='constrained')
    for ax,metric,title in zip(axes,['completed','delivered_percent'],['Completed requests','Delivered bytes (percentage points)']):
        part=focus[focus.metric==metric].reset_index(drop=True);y=np.arange(len(part))
        ax.errorbar(part.estimate,y,xerr=[part.estimate-part.low,part.high-part.estimate],fmt='o',capsize=2,color='#14658b',markersize=3)
        ax.axvline(0,color='0.4',lw=.8);ax.set_yticks(y,part.scenario.str.replace('_',' '),fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.invert_yaxis();ax.set_title(title,fontsize=9);ax.set_xlabel('Isotonic minus nominal-service',fontsize=8)
        ax.grid(axis='x',alpha=.2);ax.tick_params(axis='x',labelsize=7)
    fig.savefig(target/'geometry_forecast_contrast.pdf');fig.savefig(target/'geometry_forecast_contrast.png',dpi=180);plt.close(fig)
    manifest=dict(primary_runs=len(primary),sensitivity_runs=len(sens),total_new_policy_runs=len(primary)+len(sens),
          primary_source=sha(OUT/'geometry/primary/runs.csv'),sensitivity_source=sha(OUT/'geometry/sensitivity/runs.csv'),
          analysis_code=sha(Path(__file__)),bootstrap_seed=72113,bootstrap_draws=20000,
          intervals='Two focal four-outcome families separately Bonferroni adjusted; other intervals pointwise exploratory',
          independence='8 generated workloads by 4 assignments; one orbital day and reused 208 episodes, not independent missions')
    dump(target/'manifest.json',manifest)
    print(means[means.scenario=='anchor'].to_string(index=False))
    print(contrasts[(contrasts.scenario=='anchor')&contrasts.adjusted_family_four].to_string(index=False))

if __name__=='__main__':main()
