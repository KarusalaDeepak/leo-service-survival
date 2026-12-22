#!/usr/bin/env python3
"""Account for historical static-calendar occupancy without causal byte claims.

One pair-second means one satellite and one ground-station second concurrently;
resource-seconds sum the two radios. Private onsets, if provided, reconstruct
already-observed alarm times for retrospective classification only.
"""
from collections import defaultdict, deque
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

TOL=1e-7


def union_length(intervals):
    spans=sorted((float(a),float(b)) for a,b in intervals if b>a)
    length=0.;end=-math.inf
    for a,b in spans:
        assert math.isfinite(a) and math.isfinite(b)
        length+=max(0.,b-max(a,end));end=max(end,b)
    return length


def _overlap(a,b,c,d):
    return max(0.,min(b,d)-max(a,c))


def cohort_means(metric_rows,metric_names):
    """Keep zero-overhead controls out of the named reservation cohort mean."""
    reserved=[row for row in metric_rows if row['reservation_enabled']]
    controls=[row for row in metric_rows if not row['reservation_enabled']]
    def mean(rows):
        return {name:math.fsum(row[name] for row in rows)/len(rows) if rows else None
                for name in metric_names}
    return dict(mean_over_analyzed_traces=mean(metric_rows),
                mean_over_reservation_traces=mean(reserved),
                mean_over_unreserved_control_traces=mean(controls))


def analyze_trace(trace, public_context, hidden_onsets=None, alarm_delay=300., overhead=10.):
    """Return metrics and per-slot rows reconstructed from exact actions/ACKs.

    Traces must have already passed the independent physical validator. All
    static slots remain live until owner completion or their planned end;
    failure/expiry/rejection alone does not release them. Adaptive calendars
    require a different event model and must not use this accounting silently.
    """
    assert alarm_delay>=0 and overhead>=0
    design=trace.get('phase1',{}).get('reservation_design','frozen_R56_static')
    assert design=='frozen_R56_static', 'adaptive calendar needs its own accounting model'
    slots=trace.get('reservation_slots',[])
    contacts={c['key'] if isinstance(c,dict) else c.key:c for c in public_context['contacts']}
    def field(contact,name):
        return contact[name] if isinstance(contact,dict) else getattr(contact,name)
    jobs={str(j['id']):j for j in public_context['jobs']}
    load=float(trace.get('load',1.))
    queues=defaultdict(deque)
    for index,(start,jid,key,duration) in enumerate(trace['actions']):
        queues[key].append((index,float(start),str(jid),float(duration)))
    delivered=defaultdict(float);completed_at={};blocked_at={};actions=[]
    for ack in trace['acknowledgements']:
        key=ack['contact'];assert queues[key], 'ACK without action'
        index,start,jid,duration=queues[key].popleft()
        end=float(ack['time']);assert start-TOL<=end<=start+overhead+duration+TOL
        delivered[jid]+=float(ack['acknowledged_bytes'])
        if delivered[jid]>=jobs[jid]['volume']*load-TOL:
            completed_at.setdefault(jid,end)
        if not ack['full_progress']:
            blocked_at[key]=min(blocked_at.get(key,math.inf),end)
        actions.append(dict(index=index,start=start,end=end,job=jid,contact=key,duration=duration))
    assert not any(queues.values()), 'action without ACK'
    if hidden_onsets is not None:
        for key,c in contacts.items():
            onset=hidden_onsets[key]
            if onset<field(c,'end'):
                blocked_at[key]=min(blocked_at.get(key,math.inf),onset+alarm_delay)
    by_start=defaultdict(list)
    for action in actions:
        by_start[action['job'],action['contact']].append(action)
    rows=[]
    for index,slot in enumerate(slots):
        jid,key=str(slot['job']),slot['contact']
        assert jid in jobs and key in contacts
        start,end=float(slot['start']),float(slot['end'])
        assert end>=start+overhead-TOL
        assert abs(end-start-overhead-float(slot['duration']))<=TOL
        completion=completed_at.get(jid,math.inf)
        live_end=max(start,min(end,completion))
        live=max(0.,live_end-start)
        own=[a for a in by_start[jid,key] if abs(a['start']-start)<=TOL]
        assert len(own)<=1,'multiple actions at one forced slot'
        own_indices={a['index'] for a in own}
        c=contacts[key]
        for action in actions:
            other=contacts[action['contact']]
            shared=(field(c,'sat')==field(other,'sat') or field(c,'gs')==field(other,'gs'))
            if shared and action['index'] not in own_indices:
                assert _overlap(start,live_end,action['start'],action['end'])<=TOL, 'competing action inside live reservation'
        occupied=union_length([(max(start,a['start']),min(live_end,a['end'])) for a in own])
        setup=union_length([(max(start,a['start']),min(live_end,a['end'],a['start']+overhead)) for a in own])
        idle=max(0.,live-occupied)
        block=blocked_at.get(key,math.inf)
        blocked_start=max(start,min(live_end,block))
        blocked_live=max(0.,live_end-blocked_start)
        blocked_occupied=union_length([(max(blocked_start,a['start']),min(live_end,a['end'])) for a in own])
        blocked_idle=max(0.,blocked_live-blocked_occupied)
        assert occupied<=live+TOL and setup<=occupied+TOL and blocked_idle<=idle+TOL
        row=dict(slot_index=index,job=jid,contact=key,start=start,end=end,
                 nominal_reserved_pair_seconds=end-start,live_reserved_pair_seconds=live,
                 causally_released_pair_seconds=end-start-live,
                 actual_reserved_occupied_pair_seconds=occupied,
                 actual_reserved_setup_pair_seconds=setup,
                 retained_idle_pair_seconds=idle,
                 retained_idle_after_observed_block_pair_seconds=blocked_idle,
                 retained_idle_before_observed_block_pair_seconds=idle-blocked_idle,
                 forced_action_executed=bool(own))
        rows.append(row)
    metric_names=('nominal_reserved_pair_seconds','live_reserved_pair_seconds',
                  'causally_released_pair_seconds','actual_reserved_occupied_pair_seconds',
                  'actual_reserved_setup_pair_seconds','retained_idle_pair_seconds',
                  'retained_idle_after_observed_block_pair_seconds',
                  'retained_idle_before_observed_block_pair_seconds')
    metrics={name:math.fsum(row[name] for row in rows) for name in metric_names}
    metrics.update(reservation_slots=len(rows),forced_slots_executed=sum(row['forced_action_executed'] for row in rows),
                   reservation_enabled=trace.get('phase1',{}).get('reserve',
                       trace.get('protection',{}).get('planner_assumption')!='no_reservations'),
                   retained_idle_satellite_seconds=metrics['retained_idle_pair_seconds'],
                   retained_idle_ground_station_seconds=metrics['retained_idle_pair_seconds'],
                   retained_idle_resource_seconds=2*metrics['retained_idle_pair_seconds'],
                   observed_block_includes_alarms=hidden_onsets is not None)
    assert abs(metrics['nominal_reserved_pair_seconds']-metrics['live_reserved_pair_seconds']-
               metrics['causally_released_pair_seconds'])<=1e-6
    assert abs(metrics['live_reserved_pair_seconds']-metrics['actual_reserved_occupied_pair_seconds']-
               metrics['retained_idle_pair_seconds'])<=1e-6
    return dict(metrics=metrics,slots=rows)


def run(results,output):
    """Read frozen trace/public-input archives; write new accounting artifacts."""
    import run_r53_headroom as reference
    from audit_r58_validation import validate_trace
    contexts=json.loads((results/'public_inputs.json').read_text())
    base=reference.build_context();hidden_cache={}
    metric_rows=[];slot_rows=[];seen=set();total_traces=0
    with gzip.open(results/'full_traces.jsonl.gz','rt') as handle:
        for line in handle:
            trace=json.loads(line);total_traces+=1
            if 'reservation_slots' not in trace:
                continue
            context=contexts[trace['workload']]
            seed,law=int(trace['seed']),trace['law']
            assert law in ('uniform','ipcw')
            if (seed,law) not in hidden_cache:
                z=0 if law=='uniform' else 1
                hidden_cache[seed,law]={
                    c.key:c.start+int(base['steps'][i])*300 if base['failed'][i] else math.inf
                    for c in base['contacts']
                    for i in [reference.old.panel.assignment(seed,c,base['weights'],base['residual'])[z]]}
            hidden=hidden_cache[seed,law]
            rho=float(trace.get('rho',trace.get('actual_rho',0.)))
            validate_trace(trace,context,hidden,residual_rate=rho)
            result=analyze_trace(trace,context,hidden)
            metadata={k:trace[k] for k in ('workload','seed','law','rho','actual_rho','assumed_rho','arm','load') if k in trace}
            key=tuple(metadata.items());assert key not in seen;seen.add(key)
            metrics=result['metrics']
            protection=trace.get('protection',{})
            if 'reserved_occupied_seconds' in protection:
                assert abs(metrics['nominal_reserved_pair_seconds']-protection['reserved_occupied_seconds'])<=1e-6
            if 'forced_actions' in protection:
                assert metrics['forced_slots_executed']==protection['forced_actions']
            metric_rows.append(dict(**metadata,**metrics))
            slot_rows.extend(dict(**metadata,**row) for row in result['slots'])
    assert metric_rows,'no reservation traces in archive'
    output.mkdir(parents=True,exist_ok=False)
    for name,rows in [('per_trace.csv',metric_rows),('per_slot.csv.gz',slot_rows)]:
        if not rows:
            continue
        opener=gzip.open if name.endswith('.gz') else open
        with opener(output/name,'wt',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    metric_names=[k for k,v in metric_rows[0].items() if k.endswith('seconds')]
    group_keys=[k for k in ('workload','law','rho','actual_rho','assumed_rho','arm','load') if k in metric_rows[0]]
    groups=defaultdict(list)
    for row in metric_rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    means=[]
    for key,rows in sorted(groups.items()):
        means.append(dict(**dict(zip(group_keys,key)),traces=len(rows),
                          **{name:math.fsum(row[name] for row in rows)/len(rows) for name in metric_names}))
    with (output/'group_means.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(means[0]));writer.writeheader();writer.writerows(means)
    report=dict(source_traces=total_traces,analyzed_traces=len(metric_rows),
                reservation_traces=sum(row['reservation_enabled'] for row in metric_rows),
                unreserved_control_traces=sum(not row['reservation_enabled'] for row in metric_rows),
                reservation_slots=len(slot_rows),
                units='pair-seconds: satellite and ground station concurrently; resource-seconds: sum of both radios',
                interpretation='retained idle capacity accounting; not lost bytes or causal opportunity cost',
                **cohort_means(metric_rows,metric_names),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_sha256={n:hashlib.sha256((results/n).read_bytes()).hexdigest() for n in ('public_inputs.json','full_traces.jsonl.gz')})
    (output/'manifest.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    (output/'analyzer_source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(report,sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.results,args.output)
