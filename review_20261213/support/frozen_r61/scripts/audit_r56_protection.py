#!/usr/bin/env python3
"""Independent R56 resource certificates and observed protection audit.

Private assigned stops are retrospective physics-audit inputs only. They never
enter reservation reconstruction or the public scheduler certificate checks.
"""
from __future__ import annotations
from collections import defaultdict, deque
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from audit_r54_improvement_transitions import TOL, nonoverlap, validate_trace, digest
import run_r53_headroom as reference
from analyze_r54_deadline_misses import hidden_for, capacity_bound
from audit_r55_priority_effects import priority_effects, protection_flags

ROOT = Path(__file__).resolve().parents[1]
PROTECTED_THRESHOLD = 8


def observed_protection(after, before, tasks, ready, load, threshold=PROTECTED_THRESHOLD):
    """Report exact protected identity, count and bytes, without admitting away failures."""
    rows = priority_effects(after, before, tasks, ready, load)
    protected = sorted(t for t in ready if tasks[t]['priority'] >= threshold)
    gained = [t for t in protected if after[t]['completed'] and not before[t]['completed']]
    lost = [t for t in protected if before[t]['completed'] and not after[t]['completed']]
    missed = [t for t in protected if not after[t]['completed']]
    byte_delta = sum(after[t]['delivered_gb'] - before[t]['delivered_gb'] for t in protected)
    return dict(protected_threshold=threshold, protected_ready=len(protected),
                protected_completed=sum(bool(after[t]['completed']) for t in protected),
                protected_missed=len(missed), protected_missed_ids=json.dumps(missed),
                protected_gained=len(gained), protected_gained_ids=json.dumps(gained),
                protected_lost=len(lost), protected_lost_ids=json.dumps(lost),
                protected_completed_delta=len(gained)-len(lost),
                protected_delivered_gb_delta=byte_delta,
                protected_identity_nonloss=not lost,
                protected_count_nonloss=len(gained)>=len(lost),
                protected_raw_byte_nonloss=byte_delta>=0.,
                **protection_flags(rows)), rows


def verify_public_reservations(segments, jobs, contacts, fixed, load, admitted,
                               threshold=PROTECTED_THRESHOLD, overhead=10.):
    """Verify an explicit nominal service calendar independent of its constructor.

    Each segment is {job, contact, start, end, service_gb}. Its interval includes
    setup; service follows setup at public contact rate. Certificates cannot use
    assigned future stop times. Coverage is checked against full loaded demand
    for every admitted job. Unadmitted H jobs stay visible in the return value.
    """
    jobmap = {j['id']: j for j in jobs}
    contactmap = {c.key: c for c in contacts}
    admitted = set(admitted)
    protected = {j['id'] for j in jobs if j['priority'] >= threshold}
    assert admitted <= protected, 'admitted set contains nonprotected/unknown job'
    resource_intervals = defaultdict(list)
    service = defaultdict(float)
    for segment in segments:
        assert set(segment) == {'job', 'contact', 'start', 'end', 'service_gb'}, 'unexpected/private reservation field'
        jid = segment['job']; assert jid in admitted
        j = jobmap[jid]; c = contactmap[segment['contact']]
        start, end = float(segment['start']), float(segment['end'])
        amount = float(segment['service_gb'])
        assert c.sat == j['sat']
        assert max(c.start, j['ready']) <= start + TOL
        assert end <= min(c.end, j['deadline']) + TOL
        assert end > start + overhead and amount > 0
        assert abs(amount - (end-start-overhead)*c.rate_gb_s) <= 1e-9
        service[jid] += amount
        for resource in ('sat:'+c.sat, 'gs:'+c.gs):
            resource_intervals[resource].append((start, end))
    for resource, spans in resource_intervals.items():
        nonoverlap([*spans, *fixed.get(resource, ())])
    for jid in admitted:
        assert service[jid] + 1e-9 >= jobmap[jid]['volume'] * load, 'admitted service deficit'
    return dict(protected_jobs=len(protected), admitted_jobs=len(admitted),
                unadmitted_jobs=len(protected-admitted),
                unadmitted_ids=sorted(protected-admitted),
                reserved_service_gb=sum(service.values()),
                admitted_demand_gb=sum(jobmap[j]['volume']*load for j in admitted))


def verify_slot_noninterference(trace, jobs, contacts, fixed, admitted, hidden=None):
    """Reconstruct reserved service and check exact planned occupied intervals.

    A forced reserved action is recognized by exact slot job/contact/start. It
    may be shorter when remaining bytes are lower. Every other action is an
    opportunistic action and cannot overlap any retained slot on either radio.
    An actual completed owner ACK releases its later/residual slots; a partial
    or failed ACK cannot excuse crossing another unfinished owner reservation.
    """
    contacts_by_id = {c.key:c for c in contacts}
    slots = trace['reservation_slots']
    jobmap={j['id']:j for j in jobs}
    queues=defaultdict(deque)
    for start,jid,key,duration in trace['actions']:
        queues[key].append(jid)
    delivered=defaultdict(float); completed_at={}
    for ack in trace.get('acknowledgements',[]):
        jid=queues[ack['contact']].popleft()
        delivered[jid]+=ack['acknowledged_bytes']
        if delivered[jid]>=jobmap[jid]['volume']*float(trace['load'])-TOL:
            completed_at.setdefault(jid,float(ack['time']))
    segments=[]
    for slot in slots:
        assert set(slot)=={'start','end','job','contact','duration'}
        assert abs(slot['end']-slot['start']-10.-slot['duration']) <= TOL
        segments.append(dict(job=slot['job'],contact=slot['contact'],
                             start=slot['start'],end=slot['end'],
                             service_gb=slot['duration']*contacts_by_id[slot['contact']].rate_gb_s))
    result=verify_public_reservations(segments,jobs,contacts,fixed,float(trace['load']),admitted)
    forced=opportunistic=0
    for start,jid,key,duration in trace['actions']:
        contact=contacts_by_id[key];end=start+10.+duration
        own=[s for s in slots if s['job']==jid and s['contact']==key and abs(s['start']-start)<=TOL]
        if own:
            assert len(own)==1 and end<=own[0]['end']+TOL
            forced+=1
        else:
            opportunistic+=1
            for slot in slots:
                if completed_at.get(slot['job'],float('inf'))<=start+TOL:
                    continue  # only an actual completed ACK can release this owner
                reserved=contacts_by_id[slot['contact']]
                if reserved.sat==contact.sat or reserved.gs==contact.gs:
                    assert end<=slot['start']+TOL or start>=slot['end']-TOL, 'opportunistic action encroaches protected slot'
    events=trace.get('reservation_events')
    if events is not None:
        assert len(events)==len(slots)
        seen_indices=set();executed=skipped=released=0
        action_keys={(float(a),j,c,float(d)) for a,j,c,d in trace['actions']}
        for event in events:
            index=event['slot_index'];assert index not in seen_indices;seen_indices.add(index)
            slot=slots[index];now=float(event['time'])
            assert abs(now-slot['start'])<=TOL
            status=event['status']
            if status=='executed':
                executed+=1
                assert (now,slot['job'],slot['contact'],float(event['executed_duration'])) in action_keys
                assert completed_at.get(slot['job'],float('inf'))>now-TOL
            else:
                assert event['executed_duration']==0.
                if status=='released_complete':
                    released+=1
                    assert completed_at.get(slot['job'],float('inf'))<=now+TOL
                else:
                    skipped+=1
                    assert status in ('contact_blocked','job_unavailable')
                    assert completed_at.get(slot['job'],float('inf'))>now-TOL
                    if status=='contact_blocked' and hidden is not None:
                        c=contacts_by_id[slot['contact']]
                        detected=hidden[c.key]<c.end and hidden[c.key]+300<=now+TOL
                        prior_bad_ack=any(a['contact']==c.key and not a['full_progress'] and a['time']<=now+TOL for a in trace['acknowledgements'])
                        assert detected or prior_bad_ack,'blocked slot without observed evidence'
        assert seen_indices==set(range(len(slots))) and executed==forced
        protection=trace.get('protection',{})
        if protection:
            assert protection['skipped_forced_slots']==skipped
            assert protection['released_slot_events']==released
            actual_released=sum(completed_at.get(slot['job'],float('inf'))<slot['end'] for slot in slots)
            assert protection['causally_released_slots']==actual_released
    return dict(**result,reservation_slots=len(slots),forced_actions=forced,
                opportunistic_actions=opportunistic)


def protected_byte_budgets(trace,jobs,contacts):
    """Separate nominal reserved capacity from ACK-confirmed actual service."""
    by_contact={c.key:c for c in contacts};reserved=defaultdict(float)
    forced={(s['start'],s['job'],s['contact']) for s in trace['reservation_slots']}
    for s in trace['reservation_slots']:
        reserved[s['job']]+=s['duration']*by_contact[s['contact']].rate_gb_s
    queues=defaultdict(deque)
    for start,jid,key,duration in trace['actions']:
        queues[key].append((start,jid))
    actual=defaultdict(float);from_reserved=defaultdict(float)
    for ack in trace['acknowledgements']:
        start,jid=queues[ack['contact']].popleft();amount=ack['acknowledged_bytes']
        actual[jid]+=amount
        if (start,jid,ack['contact']) in forced:from_reserved[jid]+=amount
    admitted=set(trace['protection']['admitted_job_ids'])
    rows=[]
    for j in jobs:
        if j['priority']<8:continue
        demand=j['volume']*float(trace['load'])
        rows.append(dict(job=j['id'],task=j['task'],priority=j['priority'],admitted=j['id'] in admitted,
                         required_gb=demand,nominal_reserved_gb=reserved[j['id']],
                         actual_reserved_gb=from_reserved[j['id']],
                         actual_opportunistic_gb=actual[j['id']]-from_reserved[j['id']],
                         total_actual_gb=actual[j['id']],remaining_gb=max(0.,demand-actual[j['id']]),
                         completed=bool(trace['requests'][j['task']]['completed'])))
    return rows


def write_findings(output):
    """Reproducible descriptive reductions of the independently verified tables."""
    c=pd.read_csv(output/'cell_effects.csv');p=pd.read_csv(output/'priority_effects.csv.gz')
    n=pd.read_csv(output/'nominal_individual_capacity_bounds.csv')
    cert=pd.read_csv(output/'reservation_certificates.csv')
    b=pd.read_csv(output/'protected_request_byte_budgets.csv.gz')
    primary='protected_remaining_isotonic';f=c[c.arm.eq(primary)];summaries=[]
    for (cohort,comparator),g in f.groupby(['seed_group','comparator']):
        summaries.append(dict(cohort=cohort,comparator=comparator,cases=len(g),total_count_loss=int(g.completed_delta.lt(0).sum()),
            numerical_byte_loss=int(g.delivered_gb_delta.lt(-1e-9).sum()),raw_byte_loss=int((~g.raw_no_byte_loss).sum()),
            any_class_net_loss=int((~g.no_net_class_loss).sum()),any_threshold_net_loss=int((~g.no_net_threshold_loss).sum()),
            any_completed_identity_loss=int((~g.no_completed_identity_loss).sum()),
            protected_count_loss=int(g.protected_completed_delta.lt(0).sum()),protected_identity_loss_cases=int(g.protected_lost.gt(0).sum()),
            protected_lost_identities=int(g.protected_lost.sum()),protected_gained_identities=int(g.protected_gained.sum()),
            protected_byte_loss=int(g.protected_delivered_gb_delta.lt(-1e-9).sum()),
            simultaneous_count_class_threshold_raw_byte_nonloss=int(g.simultaneous_count_class_threshold_and_raw_byte_nonloss.sum())))
    classes=p[p.arm.eq(primary)&p.seed_group.eq('confirmation')&p.priority_kind.eq('class')];classloss=[]
    for (comparator,level),g in classes.groupby(['comparator','priority_level']):
        classloss.append(dict(comparator=comparator,priority=int(level),net_count_loss_cases=int(g.completed_delta.lt(0).sum()),
                              lost_identities=int(g.lost.sum()),gained_identities=int(g.gained.sum())))
    nominal=n.groupby('pattern').agg(protected=('job','size'),admitted=('nominal_admitted','sum'),
        bound_impossible=('individual_bound_proves_impossible','sum'),
        unadmitted_with_sufficient_bound=('unadmitted_despite_individually_sufficient_bound','sum')).reset_index().to_dict('records')
    misses=cert.groupby(['seed_group','law','pattern'])[['actual_admitted_missed','admitted_jobs']].sum().reset_index().to_dict('records')
    result=dict(primary_case_regressions=summaries,confirmation_exact_class_regressions=classloss,
        nominal_admission_and_individual_bounds=nominal,admission_shortfalls_across_27=int((~n.nominal_admitted).sum()),
        individual_bound_impossibilities_across_27=int(n.individual_bound_proves_impossible.sum()),
        unadmitted_sufficient_bound_across_27=int(n.unadmitted_despite_individually_sufficient_bound.sum()),
        admitted_actual_misses_by_cell_group=misses,protected_request_cases=len(b),
        protected_jobs_per_case=sorted(b.groupby(['seed','law','panel','pattern']).size().unique().tolist()))
    (output/'findings.json').write_text(json.dumps(result,indent=2)+'\n')


def audit_dataset(output, source, expected_seeds=range(40,80)):
    """Independently reconcile all saved traces, controls and protection outcomes."""
    source=source.resolve();output=output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((source/'manifest.json').read_text())
    arms=tuple(manifest['arms']);primary=manifest['primary'];parsed=primary+'_parsed'
    case=['seed','law','panel','pattern']
    comparisons=[tuple(x) for x in manifest['contrasts']]
    runs=pd.read_csv(source/'runs.csv',float_precision='round_trip').set_index(case+['arm']).sort_index()
    precision=pd.read_csv(source/'precision_checks.csv',float_precision='round_trip').set_index(case).sort_index()
    changes=pd.read_csv(source/'request_changes.csv',float_precision='round_trip').set_index(case+['arm','reference']).sort_index()
    priority=pd.read_csv(source/'priority_outcomes.csv',float_precision='round_trip').set_index(case+['arm','task_priority']).sort_index()
    old=pd.read_csv(ROOT/'results/r55_priority_remaining/runs.csv',float_precision='round_trip').set_index(case+['arm'])
    context=reference.build_context();ready={j['task'] for j in context['jobs']}
    nominal_records=json.loads((source/'public_certificates.json').read_text())
    assert len(nominal_records)==27
    nominal_plans={};nominal_checks=[];nominal_bounds=[]
    for record in nominal_records:
        pattern=record['pattern'];load=float(record['load'])
        mask='ample' if pattern.startswith('load_') or pattern=='offered_load' else pattern
        contacts=[c for c in context['contacts'] if c.key in context['masks'][mask]]
        jobs=record['job_outcomes']
        request={}
        for tid in context['tasks']:
            members=[j for j in jobs.values() if j['task']==tid]
            request[tid]=dict(completed=bool(members) and all(j['status']=='done' for j in members),
                              delivered_gb=sum(j['volume']-j['remaining'] for j in members))
        trace=dict(record,load=load,requests=request,reservation_slots=record['plan']['slots'])
        physical=validate_trace(trace,context,contacts,{c.key:float('inf') for c in contacts})
        admitted=record['plan']['admitted_job_ids']
        certificate=verify_slot_noninterference(trace,context['jobs'],contacts,context['fixed'],admitted,
                                                {c.key:float('inf') for c in contacts})
        assert all(jobs[j]['status']=='done' for j in admitted)
        static=dict(metadata={k:v for k,v in record['plan'].items() if k!='slots'},slots=record['plan']['slots'])
        nominal_plans[(pattern,load)]=digest(static)
        for job in context['jobs']:
            if job['priority']<8:continue
            bound=capacity_bound(job,contacts,context['fixed'])['capacity_gb'];demand=job['volume']*load
            nominal_bounds.append(dict(pattern=pattern,load=load,job=job['id'],task=job['task'],priority=job['priority'],
                nominal_admitted=job['id'] in admitted,required_gb=demand,individual_nominal_capacity_upper_bound_gb=bound,
                individual_bound_proves_impossible=bound+TOL<demand,
                unadmitted_despite_individually_sufficient_bound=job['id'] not in admitted and bound+TOL>=demand))
        nominal_checks.append(dict(pattern=pattern,load=load,completed=physical['completed'],
                                   all_admitted_completed=True,**certificate))
    expected_seeds=set(expected_seeds)
    assert expected_seeds and expected_seeds<=set(range(40,80))
    expected_cases=len(expected_seeds)*2*27
    assert len(runs)==expected_cases*len(arms) and len(precision)==expected_cases
    assert not runs.index.duplicated().any() and len(arms)==4
    cells=[];effects=[];certificates=[];precision_rows=[];physics=[];request_budgets=[]
    seen=set();hidden_cache={};plans={};current=None;group={};verified=old_verified=0

    def audit_case(key,traces):
        nonlocal verified,old_verified
        assert key not in seen;seen.add(key)
        assert set(traces)==set(arms)|{parsed}
        seed,law,panel,pattern=key
        assert seed in expected_seeds
        cohort='retrospective' if seed<60 else 'confirmation'
        mask='ample' if pattern.startswith('load_') or pattern=='offered_load' else pattern
        contacts=[c for c in context['contacts'] if c.key in context['masks'][mask]]
        if (seed,law) not in hidden_cache:hidden_cache[seed,law]=hidden_for(context,seed,law)
        actual={}
        for arm,trace in traces.items():
            assert trace['seed_group']==cohort
            row=None if arm==parsed else runs.loc[(*key,arm)]
            actual[arm]=validate_trace(trace,context,contacts,hidden_cache[seed,law],row);verified+=1
            if arm!=parsed:
                for p,r in priority.loc[(*key,arm)].iterrows():
                    tids=[tid for tid,t in context['tasks'].items() if t['priority']==p]
                    assert r.released==len(tids) and r.ready==len(ready&set(tids))
                    assert r.completed==sum(trace['requests'][tid]['completed'] for tid in tids)
                    np.testing.assert_allclose(r.delivered_gb,sum(trace['requests'][tid]['delivered_gb'] for tid in tids),atol=1e-9,rtol=0)
                physics.append(dict(zip(case,key),arm=arm,**actual[arm]))
                if seed<60 and arm!=primary:
                    archived=old.loc[(*key,arm)]
                    assert actual[arm]['trace_sha256']==archived.trace_sha256
                    assert actual[arm]['requests_sha256']==archived.requests_sha256
                    old_verified+=1
            if arm in (primary,parsed):
                protection=trace['protection']
                assert protection['priority_threshold']==8 and protection['planner_policy']=='edf'
                target={j['id'] for j in context['jobs'] if j['priority']>=8}
                admitted=protection['admitted_job_ids'];unadmitted=protection['unadmitted_job_ids']
                assert set(protection['target_job_ids'])==target
                assert protection['target_jobs']==len(target)
                assert len({j['task'] for j in context['jobs'] if j['id'] in target})==len(target)
                assert protection['target_released_requests']==sum(t['priority']>=8 for t in context['tasks'].values())
                assert set(admitted).isdisjoint(unadmitted) and set(admitted)|set(unadmitted)==target
                assert len(admitted)==protection['admitted_jobs'] and len(unadmitted)==protection['unadmitted_jobs']
                audit=verify_slot_noninterference(trace,context['jobs'],contacts,context['fixed'],admitted,hidden_cache[seed,law])
                assert audit['forced_actions']==protection['forced_actions']
                completed=sum(trace['job_outcomes'][j]['status']=='done' for j in admitted)
                assert completed==protection['actual_admitted_jobs_completed']
                public=dict(metadata={k:v for k,v in protection.items() if k not in
                    ('forced_actions','skipped_forced_slots','released_slot_events','causally_released_slots','actual_admitted_jobs_completed')},slots=trace['reservation_slots'])
                plan_key=(pattern,float(trace['load']))
                signature=digest(public)
                assert signature==nominal_plans[plan_key], 'saved trace differs from public nominal certificate'
                if plan_key in plans:assert plans[plan_key]==signature,'plan varies with private assignment/precision'
                else:plans[plan_key]=signature
                if arm==primary:
                    request_budgets.extend(dict(zip(case,key),seed_group=cohort,load=trace['load'],**r)
                        for r in protected_byte_budgets(trace,context['jobs'],contacts))
                    certificates.append(dict(zip(case,key),seed_group=cohort,load=trace['load'],**audit,
                        actual_admitted_completed=completed,actual_admitted_missed=len(admitted)-completed,
                        unadmitted_completed=sum(trace['job_outcomes'][j]['status']=='done' for j in unadmitted),
                        skipped_forced_slots=protection['skipped_forced_slots'],
                        released_slot_events=protection['released_slot_events'],
                        causally_released_slots=protection['causally_released_slots'],
                        public_certificate_sha256=signature))
        for arm,comparator in comparisons:
            result,rows=observed_protection(traces[arm]['requests'],traces[comparator]['requests'],
                                           context['tasks'],ready,float(traces[arm]['load']))
            stored=changes.loc[(*key,arm,comparator)]
            allrow=next(r for r in rows if r['priority_kind']=='at_least' and r['priority_level']==1)
            assert json.loads(stored.gained_ids)==json.loads(allrow['gained_ids'])
            assert json.loads(stored.lost_ids)==json.loads(allrow['lost_ids'])
            meta=dict(zip(case,key),seed_group=cohort,load=traces[arm]['load'],arm=arm,comparator=comparator)
            cells.append(dict(**meta,**result,completed_delta=allrow['completed_delta'],
                              delivered_gb_delta=allrow['delivered_gb_delta'],
                              offered_volume_pp_delta=allrow['within_group_volume_pp_delta']))
            effects.extend(dict(**meta,**r) for r in rows)
        native,other=actual[primary],actual[parsed];p=precision.loc[key]
        ct=native['trace_sha256']!=other['trace_sha256'];cr=native['requests_sha256']!=other['requests_sha256']
        assert ct==bool(p.changed_trace) and cr==bool(p.changed_requests)
        assert other['completed']-native['completed']==p.completed_delta
        assert other['trace_sha256']==p.trace_sha256 and other['requests_sha256']==p.requests_sha256
        precision_rows.append(dict(zip(case,key),changed_trace=ct,changed_requests=cr,completed_delta=int(p.completed_delta)))

    with gzip.open(source/'full_traces.jsonl.gz','rt') as stream:
        for line in stream:
            trace=json.loads(line);key=tuple(trace[k] for k in case)
            if current is not None and current!=key:
                audit_case(current,group);group={}
            current=key;assert trace['arm'] not in group;group[trace['arm']]=trace
        if current is not None:audit_case(current,group)
    assert len(seen)==expected_cases and verified==expected_cases*5 and old_verified==len([s for s in expected_seeds if s<60])*2*27*3
    assert len(plans)==27
    assert {key[0] for key in seen}==expected_seeds
    pd.DataFrame(physics).to_csv(output/'physical_trace_audit.csv',index=False)
    pd.DataFrame(nominal_checks).to_csv(output/'nominal_public_replay_audit.csv',index=False)
    pd.DataFrame(nominal_bounds).to_csv(output/'nominal_individual_capacity_bounds.csv',index=False)
    pd.DataFrame(request_budgets).to_csv(output/'protected_request_byte_budgets.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cf=pd.DataFrame(cells);pf=pd.DataFrame(effects);cert=pd.DataFrame(certificates)
    cf.to_csv(output/'cell_effects.csv',index=False)
    pf.to_csv(output/'priority_effects.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cert.to_csv(output/'reservation_certificates.csv',index=False)
    pd.DataFrame(precision_rows).to_csv(output/'precision_audit.csv',index=False)
    numeric=['protected_completed_delta','protected_gained','protected_lost','protected_delivered_gb_delta',
             'completed_delta','delivered_gb_delta','offered_volume_pp_delta']
    cf.groupby(['seed_group','law','pattern','arm','comparator'])[numeric].mean().reset_index().to_csv(output/'effect_means.csv',index=False)
    pf.assign(count_regression=pf.completed_delta.lt(0),identity_regression=pf.lost.gt(0),byte_regression=pf.delivered_gb_delta.lt(-1e-9)).groupby(
        ['seed_group','arm','comparator','priority_kind','priority_level'])[['count_regression','identity_regression','byte_regression']].sum().to_csv(output/'priority_regression_cells.csv')
    summary=dict(cells_verified=len(seen),complete_traces_verified=verified,
                 archived_r55_control_traces_verified=old_verified,public_plans_verified=len(plans),
                 no_failure_public_replays_verified=len(nominal_checks),storage_rejections_verified_zero=True,
                 reservation_traces_verified=expected_cases*2,native_certificate_rows=len(cert),
                 all_exact_classes_and_cumulative_thresholds=list(range(1,11)),
                 actual_admitted_misses_native=int(cert.actual_admitted_missed.sum()),
                 actual_admitted_misses_native_by_cohort={str(k):int(v) for k,v in cert.groupby('seed_group').actual_admitted_missed.sum().items()},
                 native_case_counts_by_cohort={str(k):int(v) for k,v in cert.groupby('seed_group').size().items()},
                 parsed_query_changes=pd.DataFrame(precision_rows)[['changed_trace','changed_requests','completed_delta']].sum().to_dict(),
                 note='Nominal admitted service, admission shortfalls, actual protected deadline outcomes and bytes are separate. Causal release requires an actual completed owner ACK. No global infeasibility or noninferiority inferred.',
                 source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [source/'manifest.json',source/'runs.csv',source/'full_traces.jsonl.gz',source/'public_certificates.json',Path(__file__),
                     ROOT/'scripts/audit_r54_improvement_transitions.py',ROOT/'scripts/audit_r55_priority_effects.py',
                     ROOT/'scripts/analyze_r54_deadline_misses.py',ROOT/'scripts/r56_protected_scheduler.py']})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_findings(output)
    print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path)
    parser.add_argument('--input-dir',type=Path,default=ROOT/'results/r56_protected_remaining')
    args=parser.parse_args();audit_dataset(args.output,args.input_dir)
