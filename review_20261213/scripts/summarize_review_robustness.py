"""Paired, crossed-cluster summaries of the frozen fixed-demand panels."""
from review_common import ROOT, dump, sha
from pathlib import Path
import numpy as np
import pandas as pd
import json

OUT=ROOT/'results/review_robustness_20261213'
METRICS=['completed','high_completed','delivered_percent','high_delivered_percent']

def interval(values, adjusted=True):
    values=values.pivot(index='workload',columns='assignment',values='difference').sort_index().sort_index(axis=1)
    assert values.shape==(8,20) and values.notna().all().all()
    rng=np.random.default_rng(72131)
    draws=values.to_numpy()[rng.integers(0,8,(20000,8,1)),rng.integers(0,20,(20000,1,20))].mean(axis=(1,2))
    alpha=.05/4 if adjusted else .05
    return float(values.to_numpy().mean()),*np.quantile(draws,[alpha/2,1-alpha/2])

def main():
    frames=[]
    for p in sorted(OUT.glob('*/stations*/runs.csv')):
        assert (p.parent/'manifest.json').exists(),p
        f=pd.read_csv(p);assert len(f)==640
        f['day']=p.parent.parent.name;f['stations']=int(p.parent.name.replace('stations',''))
        frames.append(f)
    assert len(frames)==5
    runs=pd.concat(frames,ignore_index=True)
    old=pd.read_csv(ROOT/'results/orbit_refresh_20261213/primary/runs.csv')
    old=old[old.scenario.eq('anchor') & old.arm.isin(runs.arm.unique())]
    overlap=runs[runs.day.eq('2026-12-13') & runs.stations.eq(4) & runs.assignment.le(7204)]
    keys=['workload','assignment','arm'];checks=METRICS+['action_sha256']
    assert len(overlap)==128
    pd.testing.assert_frame_equal(old.set_index(keys)[checks].sort_index(),overlap.set_index(keys)[checks].sort_index(),check_exact=False,rtol=1e-13,atol=1e-13)
    runs.to_csv(OUT/'all_runs.csv',index=False)
    means=runs.groupby(['day','stations','arm'])[METRICS].mean().reset_index()
    means.to_csv(OUT/'means.csv',index=False)
    contrasts=[]
    for (day,station),part in runs.groupby(['day','stations']):
        for candidate,reference in [('rolling_isotonic','rolling_nominal'),('rolling_isotonic','rolling_recent'),('rolling_nominal','link_edf')]:
            for metric in METRICS:
                wide=part.pivot(index=['workload','assignment'],columns='arm',values=metric)
                d=(wide[candidate]-wide[reference]).rename('difference').reset_index()
                value,low,high=interval(d)
                contrasts.append(dict(day=day,stations=station,candidate=candidate,reference=reference,
                    metric=metric,estimate=value,low=low,high=high,adjusted_four_outcome_family=True))
    contrasts=pd.DataFrame(contrasts);contrasts.to_csv(OUT/'contrasts.csv',index=False)
    hardware=[]
    part=runs[runs.day.eq('2026-12-13')]
    for arm in part.arm.unique():
        for metric in METRICS:
            wide=part[part.arm.eq(arm)].pivot(index=['workload','assignment'],columns='stations',values=metric)
            for n in [2,8]:
                d=(wide[n]-wide[4]).rename('difference').reset_index();value,low,high=interval(d)
                hardware.append(dict(arm=arm,stations=n,reference_stations=4,metric=metric,estimate=value,low=low,high=high))
    pd.DataFrame(hardware).to_csv(OUT/'fixed_demand_station_contrasts.csv',index=False)
    # Verify exact demand invariance across all five panels, not only means.
    demand=[]
    for p in sorted(OUT.glob('*/stations*/workloads.json')):
        specs=json.loads(p.read_text())
        demand.append([{k:s[k] for k in ['tasks','jobs','storage','fixed']} for s in specs])
    assert all(d==demand[0] for d in demand)
    text=r'''\subsection*{Fixed demand, twenty assignments and three orbital dates}
The additional protocol is frozen before these runs, after the earlier
four-assignment results. It changes no forecasts or controller settings.
Each of the same eight workload seeds retains exactly the December 13
anchor's 100 requests, payloads, priorities, spacecraft ownership, readiness
times, deadlines, storage and per-spacecraft rates. Twenty episode-assignment
seeds are crossed with those workloads. Four controllers are retained:
budget EDF and rolling with nominal service, population recent-rate, or
individualized isotonic forecasts. The slot MILP and other baseline arms
are not rerun in this extension.

Three panels propagate the same retained element set over December 13,
14 and 15 at four stations. Two further December 13 panels use two and
eight stations. Only the eligible geometry changes; demand is not rescaled.
These five panels give 3,200 additional simulated policy runs, not new
measured episodes or independent mission trials. They include 128 repeated
anchor policy cases from the original panel; their
actions and delivery metrics match, while 3,072 executions use additional
policy cases. Shared contact identifiers
couple assignments across panels; date-specific opportunities still differ.
All traces pass the same receipt, deadline and radio-exclusion checks.
The archive verifies exact equality of request records across panels.

Approximate intervals resample the eight workload and twenty assignment labels
separately, using 20,000 draws. Each named within-panel comparison has a
four-outcome Bonferroni family (all/high-priority completion and bytes).
There is no adjustment across dates, panels or comparison families; these
are post-review robustness analyses. Dates are fixed sensitivity points,
not a random sample used to infer population-wide orbital uncertainty.
Increasing assignments does not increase the 208-episode source pool.

\begin{center}\small
\inlinecaption{Fixed-demand robustness: mean completed requests and delivered-byte percentage. Each row summarizes 160 paired workload/assignment cases. N: nominal-service rolling; R: population recent-rate rolling; I: individualized isotonic rolling.}{tab:fixedemand}
\begin{tabular}{@{}lrlrrrr@{}}\toprule
Date & Sites & Outcome & Budget EDF & N & R & I\\\midrule
'''
    for (day,station),part in means.groupby(['day','stations']):
        p=part.set_index('arm')
        for metric,label in [('completed','Requests'),('delivered_percent','Bytes (\%)')]:
            text+=f'{day[5:]} & {station} & {label} & '+' & '.join(f'{p.loc[a,metric]:.3f}' for a in ['link_edf','rolling_nominal','rolling_recent','rolling_isotonic'])+r'\\'+'\n'
    text+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    text+=r'''\begin{center}\small
\inlinecaption{Individualized isotonic minus nominal-service rolling under fixed demand. Intervals control the four endpoints within each panel only; the complete four-outcome contrasts against both forecast comparators are archived.}{tab:fixedcontrast}
\begin{tabular}{@{}lrrr@{}}\toprule Date & Sites & Completed requests & Delivered bytes (pp)\\\midrule
'''
    for (day,station),part in contrasts[contrasts.reference.eq('rolling_nominal')].groupby(['day','stations']):
        p=part.set_index('metric')
        text+=f'{day[5:]} & {station} & '+' & '.join(f'${p.loc[m,"estimate"]:+.3f}$ $[{p.loc[m,"low"]:+.3f},{p.loc[m,"high"]:+.3f}]$' for m in ['completed','delivered_percent'])+r'\\'+'\n'
    text+=r'\bottomrule\end{tabular}\end{center}'+'\n'
    text+=r'''Across all five panels, the completion intervals against nominal-service
rolling include zero. Individualized isotonic has lower mean delivered-byte
percentage in every panel; the adjusted intervals are wholly negative for
eight stations and for both additional dates. This supports neither joint
forecast benefit nor equivalence. The large two-to-eight-station completion
change belongs to added contact opportunities under fixed demand, not to
forecast improvement. The archive also supplies the matched hardware-count
contrasts and all four endpoints against population recent-rate rolling.
'''
    text=text.replace(r'\begin{center}\small',r'\begin{center}\begin{minipage}{\linewidth}\centering\small').replace(r'\end{center}',r'\end{minipage}\end{center}')
    (ROOT.parents[1]/'latex code for papers/source/review_robustness_tables.tex').write_text(text)
    dump(OUT/'analysis_manifest.json',dict(status='EXECUTED',runs=len(runs),panels=5,workloads=8,assignments=20,
        exact_demand_invariance=True,repeated_original_policy_cases=128,new_policy_cases=3072,
        bootstrap=20000,seed=72131,protocol_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(__file__),interval_scope='four outcomes per comparator per panel; no cross-panel adjustment'))
    print(means.to_string(index=False));print(contrasts[contrasts.reference.eq('rolling_nominal')].to_string(index=False))

if __name__=='__main__':main()
