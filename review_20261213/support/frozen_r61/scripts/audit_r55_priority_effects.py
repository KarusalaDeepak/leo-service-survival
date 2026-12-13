#!/usr/bin/env python3
"""Independent R55 priority, request-transition and complete-trace audit.

This audit reads stored outcomes, not candidate policies. Actual assigned stops
are used only to verify saved simulator physics; they never enter dispatch.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_r54_improvement_transitions import validate_trace, transitions, digest, request_timeline
import run_r53_headroom as reference
from analyze_r54_deadline_misses import hidden_for

ROOT=Path(__file__).resolve().parents[1]
CASE=['seed','law','panel','pattern']
BASE='r53_isotonic'
REMAINING='remaining_isotonic'
TOL=1e-7


def priority_effects(after: dict, before: dict, tasks: dict, ready: set,
                     load: float) -> list[dict]:
    """Every exact priority and every >= threshold; never select a cutoff."""
    assert set(after)==set(before)==set(tasks)
    assert load>0 and np.isfinite(load)
    denominator=sum(t['priority'] for t in tasks.values())
    rows=[]
    for kind in ('class','at_least'):
        for level in range(1,11):
            members=sorted(t for t,s in tasks.items() if
                           (s['priority']==level if kind=='class' else s['priority']>=level))
            old=[t for t in members if before[t]['completed']]
            new=[t for t in members if after[t]['completed']]
            gained=sorted(set(new)-set(old));lost=sorted(set(old)-set(new))
            assert set(new)<=ready and set(old)<=ready
            gp=sum(tasks[t]['priority'] for t in gained)
            lp=sum(tasks[t]['priority'] for t in lost)
            offered=sum(sum(a['volume'] for a in tasks[t]['atoms']) for t in members)*load
            before_gb=sum(before[t]['delivered_gb'] for t in members)
            after_gb=sum(after[t]['delivered_gb'] for t in members)
            rows.append(dict(priority_kind=kind,priority_level=level,released=len(members),ready=len(set(members)&ready),
                             before_completed=len(old),after_completed=len(new),completed_delta=len(new)-len(old),
                             gained=len(gained),lost=len(lost),gained_ids=json.dumps(gained),lost_ids=json.dumps(lost),
                             gained_priority=gp,lost_priority=lp,priority_points_delta=gp-lp,
                             global_priority_pp_delta=100*(gp-lp)/denominator,
                             offered_gb=offered,before_delivered_gb=before_gb,after_delivered_gb=after_gb,
                             delivered_gb_delta=after_gb-before_gb,
                             within_group_volume_pp_delta=100*(after_gb-before_gb)/offered if offered else 0.,
                             within_group_completion_pp_delta=100*(len(new)-len(old))/len(members) if members else 0.))
    allrow=next(r for r in rows if r['priority_kind']=='at_least' and r['priority_level']==1)
    classes=[r for r in rows if r['priority_kind']=='class']
    assert sum(r['completed_delta'] for r in classes)==allrow['completed_delta']
    assert sum(r['priority_points_delta'] for r in classes)==allrow['priority_points_delta']
    np.testing.assert_allclose(sum(r['delivered_gb_delta'] for r in classes),allrow['delivered_gb_delta'],atol=1e-10,rtol=0)
    return rows


def protection_flags(rows: list[dict]) -> dict:
    """Strict finite-case nonloss bookkeeping, not a population guarantee."""
    allrow=next(r for r in rows if r['priority_kind']=='at_least' and r['priority_level']==1)
    class_ok=all(r['completed_delta']>=0 for r in rows if r['priority_kind']=='class')
    threshold_ok=all(r['completed_delta']>=0 for r in rows if r['priority_kind']=='at_least')
    no_byte_loss=allrow['delivered_gb_delta']>=0.
    return dict(no_total_count_loss=allrow['completed_delta']>=0,no_net_class_loss=class_ok,
                no_net_threshold_loss=threshold_ok,no_completed_identity_loss=allrow['lost']==0,
                raw_no_byte_loss=no_byte_loss,simultaneous_count_class_threshold_and_raw_byte_nonloss=(class_ok and threshold_ok and no_byte_loss),
                min_class_count_delta=min(r['completed_delta'] for r in rows if r['priority_kind']=='class'),
                min_threshold_count_delta=min(r['completed_delta'] for r in rows if r['priority_kind']=='at_least'))


def r54_references() -> dict:
    """Compact independent hashes, retaining both R54 baseline policies."""
    result={}
    source=ROOT/'results/r54_scheduler_improvement/full_traces.jsonl.gz'
    with gzip.open(source,'rt') as stream:
        for line in stream:
            t=json.loads(line)
            if 20<=t['seed']<40 and t['arm'] in (BASE,REMAINING):
                key=tuple(t[k] for k in CASE)+(t['arm'],)
                assert key not in result
                result[key]=dict(trace_sha256=digest({k:t[k] for k in ('actions','acknowledgements')}),requests_sha256=digest(t['requests']))
    assert len(result)==2160
    return result


def run(output: Path, source: Path) -> None:
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((source/'manifest.json').read_text())
    arms=tuple(manifest['arms']);primary=manifest['primary'];parsed=primary+'_parsed'
    assert BASE in arms and REMAINING in arms and primary in arms and len(arms)==4
    runs=pd.read_csv(source/'runs.csv',float_precision='round_trip').set_index(CASE+['arm']).sort_index()
    precision=pd.read_csv(source/'precision_checks.csv',float_precision='round_trip').set_index(CASE).sort_index()
    priority=pd.read_csv(source/'priority_outcomes.csv').set_index(CASE+['arm','task_priority']).sort_index()
    context=reference.build_context();jobs={j['task']:j for j in context['jobs']};ready=set(jobs)
    assert len(context['tasks'])==100 and len(jobs)==59
    old=r54_references();seen=set();group={};current=None;verified=0;old_verified=0;fixed_example=None
    cells=[];effects=[];precision_rows=[];hidden_cache={};transition_totals=defaultdict(lambda:defaultdict(int))
    comparisons=[tuple(x) for x in manifest['contrasts']]
    assert len(comparisons)==6 and len(set(comparisons))==6
    # Final runner may retain additional comparison rows; these are audited separately.
    changes_path=source/'request_changes.csv'
    changes=pd.read_csv(changes_path,float_precision='round_trip').set_index(CASE+['arm','reference']).sort_index()
    assert len(changes)==12960 and not changes.index.duplicated().any()

    def audit_cell(key,traces):
        nonlocal verified,old_verified,fixed_example
        assert key not in seen;seen.add(key)
        assert set(traces)==set(arms)|{parsed}
        seed,law,panel,pattern=key
        mask='ample' if pattern.startswith('load_') or pattern=='offered_load' else pattern
        cs=[c for c in context['contacts'] if c.key in context['masks'][mask]]
        if (seed,law) not in hidden_cache:hidden_cache[seed,law]=hidden_for(context,seed,law)
        hidden=hidden_cache[seed,law];actual={}
        for arm,t in traces.items():
            row=None if arm==parsed else runs.loc[(*key,arm)]
            actual[arm]=validate_trace(t,context,cs,hidden,row);verified+=1
            if arm==parsed:continue
            assert int(row.screen_skips)==0,'R55 remaining-work policies must not screen jobs'
            for p,r in priority.loc[(*key,arm)].iterrows():
                tids=[tid for tid,s in context['tasks'].items() if s['priority']==p]
                assert r.released==len(tids) and r.ready==len(set(tids)&ready)
                assert r.completed==sum(t['requests'][tid]['completed'] for tid in tids)
                np.testing.assert_allclose(r.delivered_gb,sum(t['requests'][tid]['delivered_gb'] for tid in tids),atol=1e-9,rtol=0)
                expected_offered=float(t['load'])*sum(sum(a['volume'] for a in context['tasks'][tid]['atoms']) for tid in tids)
                np.testing.assert_allclose(r.offered_gb,expected_offered,atol=1e-9,rtol=0)
            if seed<40 and arm in (BASE,REMAINING):
                ref=old[(*key,arm)]
                assert actual[arm]['trace_sha256']==ref['trace_sha256']
                assert actual[arm]['requests_sha256']==ref['requests_sha256'];old_verified+=1
        cohort=traces[primary]['seed_group']
        assert 20<=seed<60 and cohort==('retrospective' if seed<40 else 'confirmation')
        for arm,comparator in comparisons:
            after,before=traces[arm]['requests'],traces[comparator]['requests']
            gained,lost,gp,lp=transitions(after,before,context['tasks'],ready)
            if key==(40,'ipcw','ladder','load_10.4') and arm==primary and comparator==REMAINING:
                def chosen(tids):
                    if not tids:return None
                    task=min(tids,key=lambda t:(-context['tasks'][t]['priority'],t))
                    return dict(task=task,priority=int(context['tasks'][task]['priority']),
                                remaining_reference=request_timeline(traces[REMAINING],task,context),
                                priority_aware=request_timeline(traces[primary],task,context))
                fixed_example=dict(rule='Fixed confirmation seed40/IPCW/load10.4; highest-priority gained and highest-priority lost task, lexicographic ID tie; literal null if absent, no fallback search.',
                                   seed=40,law='ipcw',pattern='load_10.4',primary=primary,reference=REMAINING,
                                   newly_completed=chosen(gained),newly_missed=chosen(lost))
            stored=changes.loc[(*key,arm,comparator)]
            assert gained==json.loads(stored.gained_ids) and lost==json.loads(stored.lost_ids)
            assert len(gained)==stored.gained and len(lost)==stored.lost
            assert gp==stored.gained_priority and lp==stored.lost_priority
            assert bool(stored.changed_trace)==(actual[arm]['trace_sha256']!=actual[comparator]['trace_sha256'])
            assert len(gained)-len(lost)==actual[arm]['completed']-actual[comparator]['completed']
            denominator=sum(s['priority'] for s in context['tasks'].values())
            np.testing.assert_allclose((gp-lp)/denominator,actual[arm]['priority_fraction']-actual[comparator]['priority_fraction'],atol=1e-12,rtol=0)
            keyrow=dict(seed=seed,seed_group=cohort,law=law,panel=panel,pattern=pattern,load=float(traces[arm]['load']),arm=arm,comparator=comparator)
            rows=priority_effects(after,before,context['tasks'],ready,float(traces[arm]['load']))
            effects.extend(dict(**keyrow,**r) for r in rows)
            cells.append(dict(**keyrow,gained=len(gained),lost=len(lost),gained_ids=json.dumps(gained),lost_ids=json.dumps(lost),
                              completed_delta=len(gained)-len(lost),priority_points_delta=gp-lp,
                              offered_volume_pp_delta=100*(actual[arm]['goodput']-actual[comparator]['goodput']),
                              occupied_seconds_delta=actual[arm]['occupied_seconds']-actual[comparator]['occupied_seconds'],**protection_flags(rows)))
            if arm==primary:
                totals=transition_totals[(cohort,comparator)]
                for name,v in [('gained',len(gained)),('lost',len(lost)),('completed_delta',len(gained)-len(lost)),('gained_priority',gp),('lost_priority',lp)]:totals[name]+=v
        p=precision.loc[key];a,b=actual[parsed],actual[primary]
        ct=a['trace_sha256']!=b['trace_sha256'];cr=a['requests_sha256']!=b['requests_sha256']
        assert ct==bool(p.changed_trace) and cr==bool(p.changed_requests)
        assert a['completed']-b['completed']==p.completed_delta
        assert a['trace_sha256']==p.trace_sha256 and a['requests_sha256']==p.requests_sha256
        precision_rows.append(dict(seed=seed,law=law,panel=panel,pattern=pattern,changed_trace=ct,changed_requests=cr,completed_delta=int(p.completed_delta)))

    with gzip.open(source/'full_traces.jsonl.gz','rt') as stream:
        for line in stream:
            t=json.loads(line);key=tuple(t[k] for k in CASE)
            if current is not None and key!=current:audit_cell(current,group);group={}
            current=key;assert t['arm'] not in group;group[t['arm']]=t
        if current is not None:audit_cell(current,group)
    assert len(seen)==2160 and verified==10800 and old_verified==2160
    assert seen==set(runs.reset_index()[CASE].itertuples(index=False,name=None))
    assert fixed_example is not None
    (output/'fixed_priority_transition_example.json').write_text(json.dumps(fixed_example,indent=2)+'\n')
    cf=pd.DataFrame(cells);pf=pd.DataFrame(effects)
    cf.to_csv(output/'cell_effects.csv',index=False)
    flag_columns=['no_total_count_loss','no_net_class_loss','no_net_threshold_loss','no_completed_identity_loss','raw_no_byte_loss','simultaneous_count_class_threshold_and_raw_byte_nonloss']
    cf.groupby(['seed_group','arm','comparator'])[flag_columns].agg(['sum','count']).to_csv(output/'simultaneous_protection_cells.csv')
    pf.to_csv(output/'priority_effects.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    pd.DataFrame(precision_rows).to_csv(output/'precision_audit.csv',index=False)
    pf['group']=pf.pattern.where(~pf.pattern.str.startswith('new'),'additional_20')
    means=pf.groupby(['seed_group','law','group','arm','comparator','priority_kind','priority_level'])[[n for n in ['released','ready','before_completed','after_completed','completed_delta','gained','lost','priority_points_delta','global_priority_pp_delta','delivered_gb_delta','within_group_volume_pp_delta','within_group_completion_pp_delta']]].mean().reset_index()
    means.to_csv(output/'priority_effect_means.csv',index=False)
    scope_path=source/'priority_scope_means.csv'
    scope=pd.read_csv(scope_path,float_precision='round_trip').set_index(['seed_group','law','group','arm','scope_kind','priority_level']).sort_index()
    assert len(scope)==2560 and not scope.index.duplicated().any()
    for r in means.itertuples():
        common=(r.seed_group,r.law,r.group)
        a=scope.loc[(*common,r.arm,r.priority_kind,r.priority_level)]
        b=scope.loc[(*common,r.comparator,r.priority_kind,r.priority_level)]
        np.testing.assert_allclose(r.completed_delta,a.completed-b.completed,atol=1e-12,rtol=0)
        np.testing.assert_allclose(r.delivered_gb_delta,a.delivered_gb-b.delivered_gb,atol=1e-10,rtol=0)
        np.testing.assert_allclose(r.within_group_volume_pp_delta,100*(a.delivered_fraction-b.delivered_fraction),atol=1e-10,rtol=0)

    counts=pf.assign(net_count_loss=pf.completed_delta.lt(0),any_identity_loss=pf.lost.gt(0),byte_loss=pf.delivered_gb_delta.lt(-1e-9)).groupby(['seed_group','arm','comparator','priority_kind','priority_level'])[['net_count_loss','any_identity_loss','byte_loss']].sum()
    counts.to_csv(output/'priority_regression_cells.csv')
    files=[source/n for n in ['runs.csv','manifest.json','priority_outcomes.csv','precision_checks.csv','request_changes.csv','priority_scope_means.csv','full_traces.jsonl.gz']]+[Path(__file__),ROOT/'scripts/audit_r54_improvement_transitions.py',ROOT/'results/r54_scheduler_improvement/full_traces.jsonl.gz']
    summary=dict(cells_verified=len(seen),complete_traces_verified=verified,r54_retrospective_policy_baselines_verified=old_verified,
                 all_priorities_and_all_at_least_thresholds=list(range(1,11)),no_capacity_screen_verified=True,priority_scope_mean_contrasts_verified=len(means),
                 primary_transition_totals=[dict(seed_group=k[0],comparator=k[1],**dict(v)) for k,v in sorted(transition_totals.items())],
                 parsed_query_changes=pd.DataFrame(precision_rows)[['changed_trace','changed_requests','completed_delta']].sum().to_dict(),
                 note='All priority thresholds are reported. Net gains and aggregate priority utility do not guarantee class, identity or byte protection; non-significance is not noninferiority.',
                 sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='sources'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--input-dir',type=Path,default=ROOT/'results/r55_priority_remaining')
    a=p.parse_args();run(a.output,a.input_dir)
