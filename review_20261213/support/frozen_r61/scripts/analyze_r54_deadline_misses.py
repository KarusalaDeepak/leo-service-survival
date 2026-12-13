#!/usr/bin/env python3
"""Diagnose fixed R53 misses using optimistic per-request capacity bounds.

Recorded stop times are retrospective diagnostic inputs, never policy inputs.
Capacity feasibility is necessary, not sufficient, for shared-resource delivery.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_r53_headroom as baseline

ROOT=Path(__file__).resolve().parents[1]
TOL=1e-7  # Same completion-byte tolerance as the original queue.


def available_spans(start, end, blocked):
    """Subtract a union of public fixed resource reservations."""
    cursor=float(start)
    for left,right in sorted(blocked):
        if right<=cursor or left>=end:continue
        if left>cursor:yield cursor,min(float(left),float(end))
        cursor=max(cursor,float(right))
        if cursor>=end:return
    if cursor<end:yield cursor,float(end)


def capacity_bound(job, contacts, fixed, hidden=None):
    """Max-rate envelope: relax other jobs/setup, preserve own radio and fixed busy."""
    changes=defaultdict(list); usable_contacts=0
    for c in contacts:
        if c.sat!=job['sat']:continue
        left=max(c.start,job['ready']);right=min(c.end,job['deadline'])
        if hidden is not None:right=min(right,hidden[c.key])
        if left>=right:continue
        blocks=(*fixed.get('sat:'+c.sat,()),*fixed.get('gs:'+c.gs,()))
        spans=list(available_spans(left,right,blocks))
        if spans:usable_contacts+=1
        for a,b in spans:
            changes[a].append((c.rate_gb_s,1));changes[b].append((c.rate_gb_s,-1))
    active=Counter();last=None;capacity=0.;seconds=0.
    for t,updates in sorted(changes.items()):
        if last is not None and active:
            capacity+=(t-last)*max(active);seconds+=t-last
        for rate,delta in updates:
            active[rate]+=delta
            if active[rate]==0:del active[rate]
        last=t
    assert not active
    return dict(capacity_gb=capacity,usable_seconds=seconds,contacts=usable_contacts)


def classify(ready, completed, requested, delivered, nominal, actual):
    if requested<=0 or delivered < -1e-10 or delivered>requested+TOL:
        raise ValueError('invalid requested/delivered bytes')
    if not ready:
        if completed or delivered>1e-10:raise ValueError('unready request has delivery')
        return 'not_ready_upstream'
    if delivered>actual['capacity_gb']+TOL:
        raise AssertionError('observed delivery exceeds optimistic actual-stop capacity')
    if completed:return 'completed'
    if nominal['contacts']==0:return 'no_nominal_contact'
    if nominal['capacity_gb']+TOL<requested:return 'nominal_capacity_shortfall'
    if actual['capacity_gb']+TOL<requested:return 'observed_stop_capacity_shortfall'
    return 'individual_bound_sufficient_but_unfinished'


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hidden_for(context, seed, law):
    z=('uniform','ipcw').index(law)
    choices=[baseline.old.panel.assignment(seed,c,context['weights'],context['residual'])[z] for c in context['contacts']]
    return {c.key:c.start+int(context['steps'][i])*300 if context['failed'][i] else float('inf') for c,i in zip(context['contacts'],choices)}



def plot_categories(output, categories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    order=['ample','original','additional_20','load_2.6','load_5.2','load_10.4','load_20.8','offered_load']
    names=['Ample, load 1.3','Original mask, 1.3','20 masks, 1.3','All contacts, 2.6','All contacts, 5.2','All contacts, 10.4','All contacts, 20.8','Engineered, 27.17']
    labels=[('completed','Completed','#4c956c'),
            ('individual_bound_sufficient_but_unfinished','Individual bound sufficient, unfinished','#5f87b0'),
            ('observed_stop_capacity_shortfall','Recorded-stop capacity shortfall','#c26d73'),
            ('nominal_capacity_shortfall','Nominal capacity shortfall','#d6ab60'),
            ('no_nominal_contact','No nominal contact','#aeb2b8')]
    fig,axes=plt.subplots(1,2,figsize=(7.2,4.1),sharey=True,layout='constrained')
    for ax,law in zip(axes,['uniform','ipcw']):
        table=categories[categories.law.eq(law)].pivot(index='group',columns='category',values='requests_per_run').loc[order]
        assert np.allclose(table[[k for k,_,_ in labels]].sum(axis=1),59.)
        left=np.zeros(len(order))
        for key,label,color in labels:
            values=table[key].to_numpy(float)
            ax.barh(np.arange(len(order)),values,left=left,color=color,label=label,height=.72)
            left+=values
        ax.set(xlim=(0,59),xticks=[0,10,20,30,40,50,59],xlabel='Ready requests per run (59 of 100 released)',
               title='Uniform assignment' if law=='uniform' else 'IPCW-weighted assignment')
        ax.set_yticks(range(len(order)),names);ax.invert_yaxis()
        ax.spines[['top','right']].set_visible(False)
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='outside lower center',ncol=2,fontsize=7.5)
    fig.suptitle('Retrospective individual capacity bounds; 41 upstream-not-ready requests per run',fontsize=9)
    fig.savefig(output/'fig_r54_deadline_causes.pdf')
    fig.savefig(output/'fig_r54_deadline_causes.png',dpi=200)
    plt.close(fig)


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    c=baseline.build_context()
    assert baseline.q.STOP_OFFSET==0
    jobs={j['task']:j for j in c['jobs']}
    assert len(jobs)==len(c['jobs'])==59 and len(c['tasks'])==100
    maxload=max(c['stress'],20.8)
    # Even storing every ready payload simultaneously cannot reject any request.
    upper_stored=defaultdict(float)
    for j in jobs.values():upper_stored[j['sat']]+=j['volume']*maxload
    assert all(v<=c['storage'][sat] for sat,v in upper_stored.items())
    nominal={}
    for pattern in list(c['masks']):
        if pattern=='offered_load':continue
        cs=[v for v in c['contacts'] if v.key in c['masks'][pattern]]
        nominal[pattern]={t:capacity_bound(j,cs,c['fixed']) for t,j in jobs.items()}
    source=ROOT/'results/r53_headroom'
    expected=pd.read_csv(source/'cells.csv')
    expected=expected[expected.policy.eq('stable_native')].set_index(['panel','seed','law','pattern'])
    rows=[];seen=set();cache={};request_specs=[]
    for t,task in c['tasks'].items():
        j=jobs.get(t)
        request_specs.append(dict(task=t,ready=j is not None,base_volume_gb=sum(a['volume'] for a in task['atoms']),
                                  spacecraft=None if j is None else j['sat'],ready_time=None if j is None else j['ready'],
                                  deadline=task['deadline'],priority=task['priority']))
    pd.DataFrame(request_specs).sort_values('task').to_csv(output/'request_specs.csv',index=False)
    for line in (source/'isotonic_traces.jsonl').open():
        trace=json.loads(line)
        if trace['policy']!='stable_native':continue
        key=tuple(trace[k] for k in ('panel','seed','law','pattern'))
        assert key not in seen;seen.add(key)
        ref=expected.loc[key];load=float(ref.load)
        assert hashlib.sha256(baseline.canonical_trace(trace).encode()).hexdigest()==ref.trace_sha256
        assert set(trace['requests'])==set(c['tasks'])
        pattern=trace['pattern'];mask='ample' if pattern=='offered_load' or pattern.startswith('load_') else pattern
        cachekey=(trace['seed'],trace['law'],mask)
        if cachekey not in cache:
            cs=[v for v in c['contacts'] if v.key in c['masks'][mask]]
            hidden=hidden_for(c,trace['seed'],trace['law'])
            cache[cachekey]={t:capacity_bound(j,cs,c['fixed'],hidden) for t,j in jobs.items()}
        actual=cache[cachekey]
        total_delivered=0.;complete=0
        for t,task in c['tasks'].items():
            outcome=trace['requests'][t];j=jobs.get(t)
            requested=sum(a['volume'] for a in task['atoms'])*load
            delivered=float(outcome['delivered_gb']);completed=bool(outcome['completed'])
            assert j is None or abs(requested-j['volume']*load)<1e-10
            n=nominal[mask].get(t,dict(capacity_gb=0.,usable_seconds=0.,contacts=0))
            a=actual.get(t,dict(capacity_gb=0.,usable_seconds=0.,contacts=0))
            category=classify(j is not None,completed,requested,delivered,n,a)
            rows.append(dict(panel=trace['panel'],seed=trace['seed'],law=trace['law'],pattern=pattern,load=load,
                             task=t,ready=j is not None,completed=completed,category=category,
                             requested_gb=requested,delivered_gb=delivered,remaining_gb=max(0.,requested-delivered),
                             delivered_fraction=delivered/requested,partial=(not completed and delivered>1e-10),
                             untouched=(not completed and delivered<=1e-10),
                             nominal_capacity_gb=n['capacity_gb'],actual_stop_capacity_gb=a['capacity_gb'],
                             nominal_contacts=n['contacts'],actual_stop_contacts=a['contacts'],
                             nominal_usable_seconds=n['usable_seconds'],actual_stop_usable_seconds=a['usable_seconds'],
                             deadline_slack_seconds=None if j is None else j['deadline']-j['ready']))
            total_delivered+=delivered;complete+=completed
        assert complete==ref.completed
        offered=sum(sum(a['volume'] for a in t['atoms']) for t in c['tasks'].values())*load
        np.testing.assert_allclose(total_delivered,ref.volume*offered,atol=1e-9,rtol=0)
    assert seen==set(expected.index) and len(seen)==1080 and len(rows)==108000
    frame=pd.DataFrame(rows)
    frame.to_csv(output/'request_diagnoses.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cells=frame.groupby(['panel','law','pattern','seed','category']).agg(requests=('task','size'),delivered_gb=('delivered_gb','sum'),remaining_gb=('remaining_gb','sum'),partial=('partial','sum'),untouched=('untouched','sum')).reset_index()
    cells.to_csv(output/'cell_categories.csv',index=False)
    frame['group']=frame.pattern.where(~frame.pattern.str.startswith('new'),'additional_20')
    aggregate=[]
    for (panel,law,group),g in frame.groupby(['panel','law','group']):
        nruns=g[['seed','pattern']].drop_duplicates().shape[0]
        for category in ['not_ready_upstream','completed','no_nominal_contact','nominal_capacity_shortfall','observed_stop_capacity_shortfall','individual_bound_sufficient_but_unfinished']:
            f=g[g.category.eq(category)]
            aggregate.append(dict(panel=panel,law=law,group=group,category=category,runs=nruns,
                                  requests_per_run=len(f)/nruns,partial_per_run=f.partial.sum()/nruns,
                                  untouched_per_run=f.untouched.sum()/nruns,delivered_gb_per_run=f.delivered_gb.sum()/nruns,
                                  remaining_gb_per_run=f.remaining_gb.sum()/nruns))
    category_table=pd.DataFrame(aggregate)
    category_table.to_csv(output/'category_means.csv',index=False)
    plot_categories(output,category_table)
    misses=frame[frame.ready & ~frame.completed]
    distributions=[]
    for (panel,law,group),g in misses.groupby(['panel','law','group']):
        distributions.append(dict(panel=panel,law=law,group=group,ready_misses=len(g),
            partial=int(g.partial.sum()),untouched=int(g.untouched.sum()),
            median_delivered_fraction=float(g.delivered_fraction.median()),
            p90_delivered_fraction=float(g.delivered_fraction.quantile(.9)),
            median_remaining_gb=float(g.remaining_gb.median()),
            total_stranded_partial_gb=float(g.delivered_gb.sum())))
    pd.DataFrame(distributions).to_csv(output/'miss_distributions.csv',index=False)
    # Cases for interpretation only, chosen by stable keys and category, no policy tuning.
    exemplars=[]
    for category,g in misses.groupby('category'):
        exemplars.extend(g.sort_values(['panel','law','pattern','seed','task']).head(3).to_dict('records'))
    pd.DataFrame(exemplars).to_csv(output/'miss_examples.csv',index=False)
    manifest=dict(scope='1080 unique existing R53 headroom/load cells, corrected-native baseline only',
        task_rows=108000,ready_per_run=59,not_ready_per_run=41,
        retrospective_hidden_stops='diagnostic upper bound only, never policy input',
        upper_bound='single-request max-rate envelope; preserve own satellite/ground-station fixed reservations; ignore other requests and all setup',
        inference='insufficient bound proves individual impossibility under these assigned traces; sufficient bound does not prove a feasible shared schedule or preventability',
        storage_rejection_impossible=True,max_load=maxload,max_possible_stored_gb_by_sat=dict(sorted(upper_stored.items())),
        deadlines=sorted({j['deadline'] for j in jobs.values()}),priorities=sorted({j['priority'] for j in jobs.values()}),
        sources={str(p.relative_to(ROOT)):sha256(p) for p in [source/'cells.csv',source/'isotonic_traces.jsonl',ROOT/'scripts/analyze_r54_deadline_misses.py',ROOT/'scripts/run_r53_headroom.py']})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(cells=len(seen),request_rows=len(frame),categories=frame.category.value_counts().to_dict(),storage_rejection_impossible=True),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);run(p.parse_args().output)
