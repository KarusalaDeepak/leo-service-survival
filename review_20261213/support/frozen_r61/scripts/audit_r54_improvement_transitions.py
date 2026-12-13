#!/usr/bin/env python3
"""Independent R54 trace, request-transition, capacity and priority audit.

Recorded stops are used only to check retrospective feasibility of saved
outcomes. This program neither runs nor selects a scheduler policy.
"""
from __future__ import annotations
import argparse
from collections import defaultdict,deque
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_r53_headroom as reference
from analyze_r54_deadline_misses import capacity_bound,hidden_for

ROOT=Path(__file__).resolve().parents[1]
BASE='r53_isotonic'
PRIMARY='completion_isotonic'
ARMS=(BASE,'remaining_isotonic',PRIMARY,'completion_edf')
PARSED='completion_isotonic_parsed'
CASE=['seed','law','panel','pattern']
TOL=1e-7


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def canonical_hash(trace):
    return digest({name:trace[name] for name in ['actions','acknowledgements']})


def transitions(left,right,tasks,ready):
    assert set(left)==set(right)==set(tasks)
    gained=sorted(t for t in tasks if left[t]['completed'] and not right[t]['completed'])
    lost=sorted(t for t in tasks if right[t]['completed'] and not left[t]['completed'])
    assert set(gained)<=set(ready) and set(lost)<=set(ready)
    return gained,lost,sum(tasks[t]['priority'] for t in gained),sum(tasks[t]['priority'] for t in lost)


def nonoverlap(intervals):
    previous=None
    for start,end in sorted((float(a),float(b)) for a,b in intervals if b>a):
        assert end>=start
        if previous is not None:assert previous<=start+TOL,'overlapping resource reservations'
        previous=end


def self_checks():
    tasks={'a':dict(priority=1),'b':dict(priority=10)}
    old={'a':dict(completed=False),'b':dict(completed=True)}
    new={'a':dict(completed=True),'b':dict(completed=False)}
    assert transitions(new,old,tasks,set(tasks))==(['a'],['b'],1,10)
    try:transitions(new,old,tasks,{'b'})
    except AssertionError:pass
    else:raise AssertionError('unready gain fixture was not rejected')
    nonoverlap([(0,10),(10,20)])
    try:nonoverlap([(0,10),(9,20)])
    except AssertionError:pass
    else:raise AssertionError('overlap fixture was not rejected')


def validate_trace(trace,context,contacts,hidden,row=None):
    by_contact={c.key:c for c in contacts};jobs={j['id']:j for j in context['jobs']}
    ready={j['task'] for j in jobs.values()};load=float(trace['load'])
    assert set(trace['requests'])==set(context['tasks'])
    actions=defaultdict(deque)
    for start,jid,key,duration in trace['actions']:
        j,c=jobs[jid],by_contact[key]
        assert c.sat==j['sat'] and duration>0
        assert max(c.start,j['ready'])<=start+TOL
        assert start+10+duration<=min(c.end,j['deadline'])+TOL
        actions[key].append((float(start),jid,float(duration)))
    delivered=defaultdict(float);intervals=defaultdict(list)
    occupied=payload=setup=poststop=0.;stalls=0
    for ack in trace['acknowledgements']:
        key=ack['contact'];assert actions[key],'ACK without active action'
        start,jid,duration=actions[key].popleft();c=by_contact[key]
        end=float(ack['time']);amount=float(ack['acknowledged_bytes'])
        assert start-TOL<=end<=start+10+duration+TOL
        remaining=jobs[jid]['volume']*load-delivered[jid]
        planned=min(remaining,duration*c.rate_gb_s)
        good=max(0.,min(end,hidden[key])-(start+10))
        assert abs(amount-min(remaining,planned,good*c.rate_gb_s))<=1e-9
        assert bool(ack['full_progress'])==(amount>=planned-1e-8)
        stalls+=not bool(ack['full_progress'])
        delivered[jid]+=amount
        occupied+=end-start;payload+=good
        setup+=max(0.,min(end,start+10,hidden[key])-start)
        poststop+=max(0.,end-max(start,hidden[key]))
        for resource in ['sat:'+c.sat,'gs:'+c.gs]:intervals[resource].append((start,end))
    assert not any(actions.values()),'unacknowledged selected action'
    for resource,reservations in intervals.items():
        nonoverlap([*reservations,*context['fixed'].get(resource,())])
    weighted=0;completed=0;bytes_delivered=0.
    for task,outcome in trace['requests'].items():
        specs=[j for j in jobs.values() if j['task']==task]
        assert len(specs)<=1
        expected=0. if not specs else delivered[specs[0]['id']]
        assert abs(outcome['delivered_gb']-expected)<=1e-9
        if not specs:assert not outcome['completed'] and expected==0
        else:
            j=specs[0];final=trace['job_outcomes'][j['id']]
            assert final['task']==task and final['sat']==j['sat']
            assert abs(final['volume']-j['volume']*load)<=1e-9
            assert abs(final['remaining']-(j['volume']*load-expected))<=1e-9
            assert final['status'] not in ['active','unready','queued','rejected']
            assert bool(outcome['completed'])==(final['status']=='done')
            assert bool(outcome['completed'])==(final['remaining']<=TOL)
        completed+=bool(outcome['completed'])
        weighted+=context['tasks'][task]['priority']*bool(outcome['completed'])
        bytes_delivered+=outcome['delivered_gb']
    np.testing.assert_allclose(occupied,payload+setup+poststop,atol=1e-6,rtol=0)
    offered=sum(sum(a['volume'] for a in t['atoms']) for t in context['tasks'].values())*load
    denominator=sum(t['priority'] for t in context['tasks'].values())
    actual=dict(completed=completed,weighted_completed=weighted,priority_fraction=weighted/denominator,
                goodput=bytes_delivered/offered,offered_gb=offered,delivered_gb=bytes_delivered,
                occupied_seconds=occupied,payload_seconds=payload,setup_seconds=setup,
                post_stop_seconds=poststop,chunks=len(trace['actions']),stalled_acks=stalls,
                trace_sha256=canonical_hash(trace),requests_sha256=digest(trace['requests']))
    if row is not None:
        for name in ['completed','chunks','stalled_acks']:assert actual[name]==row[name]
        for name in ['priority_fraction','goodput']:np.testing.assert_allclose(actual[name],row[name],atol=1e-12,rtol=0)
        for name in ['occupied_seconds','payload_seconds','setup_seconds','post_stop_seconds']:
            np.testing.assert_allclose(actual[name],row[name],atol=1e-6,rtol=0)
        assert actual['trace_sha256']==row.trace_sha256 and actual['requests_sha256']==row.requests_sha256
        assert row.storage_rejections==0
        assert actual['completed']<=row.ceiling
    return actual



def request_timeline(trace,task,context):
    """Extract one prespecified request's actions/ACKs from a saved trace."""
    jobs={j['id']:j for j in context['jobs']};queues=defaultdict(deque)
    spec=next(j for j in jobs.values() if j['task']==task)
    requested=spec['volume']*float(trace['load']);delivered=0.;records=[];completion_time=None
    for start,jid,contact,duration in trace['actions']:
        queues[contact].append((start,jid,duration))
    for ack in trace['acknowledgements']:
        start,jid,duration=queues[ack['contact']].popleft()
        if jobs[jid]['task']!=task:continue
        delivered+=ack['acknowledged_bytes'];remaining=max(0.,requested-delivered)
        if completion_time is None and remaining<=TOL:completion_time=float(ack['time'])
        records.append(dict(start=float(start),contact=ack['contact'],payload_seconds=float(duration),planned_finish=float(start+10+duration),ack_time=float(ack['time']),acknowledged_gb=float(ack['acknowledged_bytes']),cumulative_delivered_gb=float(delivered),remaining_gb=float(remaining),full_progress=bool(ack['full_progress'])))
    np.testing.assert_allclose(delivered,trace['requests'][task]['delivered_gb'],atol=1e-10,rtol=0)
    return dict(task=task,priority=int(context['tasks'][task]['priority']),ready_time=float(spec['ready']),deadline=float(spec['deadline']),requested_gb=float(requested),completed=bool(trace['requests'][task]['completed']),delivered_gb=float(delivered),remaining_at_deadline_gb=float(max(0.,requested-delivered)),chunks=len(records),completion_time=completion_time,last_ack_time=None if not records else records[-1]['ack_time'],timeline=records)


def run(output,source):
    self_checks();output.mkdir(parents=True,exist_ok=False)
    runs=pd.read_csv(source/'runs.csv',float_precision='round_trip').set_index(CASE+['arm']).sort_index()
    changes=pd.read_csv(source/'request_changes.csv',float_precision='round_trip').set_index(CASE+['arm']).sort_index()
    priority=pd.read_csv(source/'priority_outcomes.csv').set_index(CASE+['arm','task_priority']).sort_index()
    precision=pd.read_csv(source/'precision_checks.csv').set_index(CASE).sort_index()
    diagnoses_path=ROOT/'results/r54_deadline_misses/request_diagnoses.csv.gz'
    diagnoses=pd.read_csv(diagnoses_path,float_precision='round_trip').set_index(CASE+['task']).sort_index()
    old=pd.read_csv(ROOT/'results/r53_headroom/cells.csv',float_precision='round_trip')
    old=old[old.policy.eq('stable_native')].set_index(CASE)
    assert len(runs)==8640 and len(changes)==6480 and len(precision)==2160
    context=reference.build_context();jobs={j['task']:j for j in context['jobs']}
    ready=set(jobs);denominator=sum(t['priority'] for t in context['tasks'].values())
    assert len(jobs)==59 and len(context['tasks'])==100
    hidden_cache={};bound_cache={};seen=set();records=[];transitions_rows=[];class_counts=defaultdict(int)
    precision_records=[];group={};current=None;traces_checked=0;original_baselines=0
    examples={};fallback_key=None;fallback_example=None

    def audit_cell(key,traces):
        nonlocal traces_checked,original_baselines,fallback_key,fallback_example
        assert key not in seen;seen.add(key)
        assert set(traces)==set(ARMS)|{PARSED}
        seed,law,panel,pattern=key;mask='ample' if pattern.startswith('load_') or pattern=='offered_load' else pattern
        contacts=[c for c in context['contacts'] if c.key in context['masks'][mask]]
        if (seed,law) not in hidden_cache:hidden_cache[(seed,law)]=hidden_for(context,seed,law)
        hidden=hidden_cache[(seed,law)]
        actual={}
        for arm,trace in traces.items():
            row=None if arm==PARSED else runs.loc[(*key,arm)]
            actual[arm]=validate_trace(trace,context,contacts,hidden,row);traces_checked+=1
            if arm==PARSED:continue
            pri=priority.loc[(*key,arm)]
            for p,r in pri.iterrows():
                tids=[t for t,v in context['tasks'].items() if v['priority']==p]
                assert r.released==len(tids) and r.ready==len(set(tids)&ready)
                assert r.completed==sum(trace['requests'][t]['completed'] for t in tids)
        base=traces[BASE]['requests'];baseline_metrics=actual[BASE]
        if seed<20:
            original_baselines+=1
            assert baseline_metrics['trace_sha256']==old.loc[key].trace_sha256
            for task,before in base.items():
                d=diagnoses.loc[(*key,task)]
                assert bool(d.completed)==bool(before['completed'])
                np.testing.assert_allclose(d.delivered_gb,before['delivered_gb'],atol=1e-10,rtol=0)
        for arm in ARMS[1:]:
            after=traces[arm]['requests'];gained,lost,gp,lp=transitions(after,base,context['tasks'],ready)
            check=changes.loc[(*key,arm)]
            assert gained==json.loads(check.gained_ids) and lost==json.loads(check.lost_ids)
            assert len(gained)==check.gained and len(lost)==check.lost
            assert gp==check.gained_priority and lp==check.lost_priority
            if arm==PRIMARY and seed>=20 and gained:
                task=gained[0]
                example=dict(seed=seed,law=law,panel=panel,pattern=pattern,load=float(traces[arm]['load']),task=task,baseline=request_timeline(traces[BASE],task,context),improved=request_timeline(traces[arm],task,context))
                example_key=(*key,task)
                if fallback_key is None or example_key<fallback_key:fallback_key,fallback_example=example_key,example
                if key==(20,'uniform','ladder','load_10.4'):examples['preferred']=example
            delta=actual[arm]['completed']-baseline_metrics['completed']
            assert delta==len(gained)-len(lost)
            np.testing.assert_allclose(actual[arm]['priority_fraction']-baseline_metrics['priority_fraction'],(gp-lp)/denominator,atol=1e-12,rtol=0)
            for direction,tids in [('gained',gained),('lost',lost)]:
                for task in tids:
                    j=jobs[task];requested=j['volume']*float(traces[arm]['load'])
                    if seed<20:
                        d=diagnoses.loc[(*key,task)];category=d.category
                        n,a=float(d.nominal_capacity_gb),float(d.actual_stop_capacity_gb)
                    else:
                        bk=(seed,law,mask,task)
                        if bk not in bound_cache:
                            bound_cache[bk]=(capacity_bound(j,contacts,context['fixed'])['capacity_gb'],capacity_bound(j,contacts,context['fixed'],hidden)['capacity_gb'])
                        n,a=bound_cache[bk]
                        category='completed' if base[task]['completed'] else 'individual_bound_sufficient_but_unfinished'
                    if direction=='gained':
                        assert category=='individual_bound_sufficient_but_unfinished'
                        assert n+TOL>=requested and a+TOL>=requested
                    else:assert category=='completed'
                    class_counts[(arm,direction,category)]+=1
                    transitions_rows.append(dict(seed=seed,seed_group='original' if seed<20 else 'fresh',law=law,panel=panel,pattern=pattern,load=float(traces[arm]['load']),arm=arm,task=task,direction=direction,priority=context['tasks'][task]['priority'],baseline_category=category,requested_gb=requested,nominal_capacity_gb=n,actual_stop_capacity_gb=a,before_delivered_gb=base[task]['delivered_gb'],after_delivered_gb=after[task]['delivered_gb']))
            volume_delta=100*(actual[arm]['goodput']-baseline_metrics['goodput'])
            records.append(dict(seed=seed,seed_group='original' if seed<20 else 'fresh',law=law,panel=panel,pattern=pattern,arm=arm,gained=len(gained),lost=len(lost),completion_delta=delta,gained_priority=gp,lost_priority=lp,weighted_fraction_delta=(gp-lp)/denominator,offered_volume_pp_delta=volume_delta,occupied_seconds_delta=actual[arm]['occupied_seconds']-baseline_metrics['occupied_seconds']))
        p=precision.loc[key];parsed=actual[PARSED];native=actual[PRIMARY]
        changed_trace=parsed['trace_sha256']!=native['trace_sha256'];changed_requests=parsed['requests_sha256']!=native['requests_sha256']
        assert changed_trace==p.changed_trace and changed_requests==p.changed_requests
        assert parsed['completed']-native['completed']==p.completed_delta
        assert parsed['trace_sha256']==p.trace_sha256 and parsed['requests_sha256']==p.requests_sha256
        precision_records.append(dict(seed=seed,law=law,panel=panel,pattern=pattern,changed_trace=changed_trace,changed_requests=changed_requests,completed_delta=int(p.completed_delta)))

    with gzip.open(source/'full_traces.jsonl.gz','rt') as stream:
        for line in stream:
            trace=json.loads(line);key=tuple(trace[k] for k in CASE)
            if current is not None and key!=current:
                audit_cell(current,group);group={}
            current=key;arm=trace['arm'];assert arm not in group;group[arm]=trace
        if current is not None:audit_cell(current,group)
    assert len(seen)==2160 and original_baselines==1080 and traces_checked==10800
    assert seen==set(runs.reset_index()[CASE].itertuples(index=False,name=None))
    transitions_frame=pd.DataFrame(transitions_rows,columns=['seed','seed_group','law','panel','pattern','load','arm','task','direction','priority','baseline_category','requested_gb','nominal_capacity_gb','actual_stop_capacity_gb','before_delivered_gb','after_delivered_gb'])
    transitions_frame.to_csv(output/'request_transitions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cells=pd.DataFrame(records);cells.to_csv(output/'cell_transition_audit.csv',index=False)
    pd.DataFrame(precision_records).to_csv(output/'precision_audit.csv',index=False)
    class_frame=pd.DataFrame([dict(arm=k[0],direction=k[1],baseline_category=k[2],request_transitions=v) for k,v in sorted(class_counts.items())],columns=['arm','direction','baseline_category','request_transitions'])
    class_frame.to_csv(output/'transition_classes.csv',index=False)
    transitions_frame['group']=transitions_frame.pattern.where(~transitions_frame.pattern.str.startswith('new'),'additional_20')
    transitions_frame.groupby(['seed_group','law','group','arm','priority','direction']).size().rename('request_transitions').to_csv(output/'priority_transitions.csv')
    inputs=[source/p for p in ['runs.csv','request_changes.csv','priority_outcomes.csv','precision_checks.csv','full_traces.jsonl.gz']]
    inputs+=[diagnoses_path,ROOT/'results/r54_deadline_misses/manifest.json',source/'manifest.json',ROOT/'results/r53_headroom/cells.csv',ROOT/'results/r52_stable_isotonic/forecast_curves.csv',Path(__file__),ROOT/'scripts/analyze_r54_deadline_misses.py',ROOT/'scripts/run_r53_headroom.py']
    chosen_example=examples.get('preferred',fallback_example)
    selection=dict(rule='Preferred: fresh seed20/uniform/load10.4, lexicographically first newly completed request. If none, lexicographically first fresh (seed,law,panel,pattern,task) with a gain; never choose largest gain.',preferred_case_had_gain='preferred' in examples,fallback_used='preferred' not in examples,example=chosen_example)
    (output/'predeclared_request_example.json').write_text(json.dumps(selection,indent=2)+'\n')
    summary=dict(cells_verified=len(seen),complete_traces_verified=traces_checked,original_r53_baselines_verified=original_baselines,all_saved_request_transitions_verified=True,
                 all_gains_ready_and_individually_capacity_sufficient=True,all_priority_and_byte_metrics_verified=True,
                 all_action_window_deadline_resource_and_assigned_stop_byte_checks_passed=True,
                 priority_denominator_all_released=denominator,
                 primary_transition_totals=cells[cells.arm.eq(PRIMARY)].groupby('seed_group')[['gained','lost','completion_delta','gained_priority','lost_priority']].sum().to_dict('index'),
                 parsed_query_changes=pd.DataFrame(precision_records)[['changed_trace','changed_requests','completed_delta']].sum().to_dict(),
                 notes='Changed request counts are paired simulation transitions, not independent field observations. Sufficient individual capacity does not establish a jointly schedulable set.',
                 sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='sources'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--input-dir',type=Path,default=ROOT/'results/r54_scheduler_improvement')
    args=p.parse_args();run(args.output,args.input_dir)
