#!/usr/bin/env python3
"""Independent causal-calendar accounting; no scheduler imports or byte-value claims."""
from collections import defaultdict, deque
import argparse,csv,gzip,hashlib,json,math
from pathlib import Path

TOL=1e-7


def field(value,name):
    return value[name] if isinstance(value,dict) else getattr(value,name)


def union_length(spans):
    end=-math.inf;total=0.
    for a,b in sorted((float(a),float(b)) for a,b in spans if b>a):
        assert math.isfinite(a) and math.isfinite(b)
        total+=max(0.,b-max(a,end));end=max(end,b)
    return total


def _close(a,b,tol=TOL):
    assert math.isfinite(float(a)) and math.isfinite(float(b))
    assert abs(a-b)<=tol,(a,b)


def public_history(trace,context,hidden_onsets,overhead=10.):
    """Reconstruct receipts and observable evidence independently of engine state."""
    contacts={field(c,'key'):c for c in context['contacts']}
    jobs={str(j['id']):j for j in context['jobs']}
    queues=defaultdict(deque)
    for index,(start,jid,key,duration) in enumerate(trace['actions']):
        queues[key].append((index,float(start),str(jid),float(duration)))
    completed={};received=defaultdict(float);partial={};actions=[]
    for ack in trace['acknowledgements']:
        key=ack['contact'];assert queues[key],'ACK without action'
        index,start,jid,duration=queues[key].popleft();end=float(ack['time'])
        assert start-TOL<=end<=start+overhead+duration+TOL
        received[jid]+=float(ack['acknowledged_bytes'])
        if received[jid]>=jobs[jid]['volume']*float(trace.get('load',1.))-TOL:
            completed.setdefault(jid,end)
        if not ack['full_progress']:partial[key]=min(partial.get(key,math.inf),end)
        actions.append(dict(index=index,start=start,end=end,job=jid,contact=key,duration=duration))
    assert not any(queues.values()),'action without ACK'
    alarms={key:float(hidden_onsets[key])+300. for key,c in contacts.items()
            if hidden_onsets[key]<field(c,'end')}
    # Private onsets reconstruct when a public alarm actually arrives. They are
    # not used to shorten the guard at physical onset or predict future release.
    return dict(contacts=contacts,jobs=jobs,completed=completed,partial=partial,
                alarms=alarms,actions=actions)


def analyze_trace(trace,public_context,hidden_onsets,overhead=10.):
    """Check causal releases/live guards and account pair and resource seconds.

    Measured reuse is intersection with actual transmissions, not a counterfactual
    lost-byte or recovered-byte benefit. The physical replay must also be checked.
    """
    history=public_history(trace,public_context,hidden_onsets,overhead)
    contacts,jobs=history['contacts'],history['jobs']
    mode=trace.get('phase2',{}).get('reclaim','none');assert mode in ('none','alarm','observed')
    slots=trace.get('reservation_slots',[]);releases=trace.get('reservation_releases',[])
    if mode=='none':assert not releases,'static calendar cannot log observed-block releases'
    saved={}
    for release in releases:
        index=int(release['slot_index']);assert index not in saved and 0<=index<len(slots),'duplicate/unknown release'
        assert math.isfinite(float(release['time']))
        saved[index]=release
    blocked={key:min(history['alarms'].get(key,math.inf),history['partial'].get(key,math.inf)) for key in contacts}
    expected={};rows=[];events=defaultdict(list)
    for event in trace.get('reservation_events',[]):events[int(event['slot_index'])].append(event)
    all_reused=defaultdict(list)
    for index,slot in enumerate(slots):
        jid,key=str(slot['job']),slot['contact'];assert jid in jobs and key in contacts
        start,end=float(slot['start']),float(slot['end']);assert end>start+overhead-TOL
        _close(end-start,overhead+float(slot['duration']))
        c=contacts[key];assert field(c,'sat')==jobs[jid]['sat']
        assert start+TOL>=max(jobs[jid]['ready'],field(c,'start'))
        assert end<=min(jobs[jid]['deadline'],field(c,'end'))+TOL
        complete=history['completed'].get(jid,math.inf)
        alarm=history['alarms'].get(key,math.inf);partial=history['partial'].get(key,math.inf)
        evidence=alarm if mode=='alarm' else min(alarm,partial) if mode=='observed' else math.inf
        eligible=math.isfinite(evidence) and evidence<end and complete>evidence
        if eligible:
            reason='observed_alarm' if alarm<=partial or mode=='alarm' else 'partial_ack'
            expected[index]=dict(time=evidence,reason=reason,evidence_contact=key)
            assert index in saved,'missing causally required block release'
            actual=saved[index];_close(float(actual['time']),evidence)
            assert actual['reason']==reason and actual['evidence_contact']==key,'false release evidence'
        else:assert index not in saved,'release without live unfinished slot and public block'
        cutoff=min(end,complete,evidence)
        live_end=max(start,cutoff);live=live_end-start
        release_seconds=end-live_end
        released_block=release_seconds if evidence<min(end,complete) else 0.
        released_complete=release_seconds if complete<=min(end,evidence) else 0.
        own=[a for a in history['actions'] if a['job']==jid and a['contact']==key and abs(a['start']-start)<=TOL]
        assert len(own)<=1,'multiple owner actions in forced slot'
        own_indices={a['index'] for a in own}
        sat='sat:'+field(c,'sat');gs='gs:'+field(c,'gs')
        reused=defaultdict(list)
        for action in history['actions']:
            other=contacts[action['contact']]
            shared=[]
            if field(c,'sat')==field(other,'sat'):shared.append(sat)
            if field(c,'gs')==field(other,'gs'):shared.append(gs)
            if shared and action['index'] not in own_indices:
                assert min(live_end,action['end'])-max(start,action['start'])<=TOL,'competing action inside live guard'
            if released_block>0:
                left=max(start,evidence,action['start']);right=min(end,action['end'])
                if right>left:
                    for resource in shared:reused[resource].append((left,right));all_reused[resource].append((left,right))
        occupied=union_length((max(start,a['start']),min(live_end,a['end'])) for a in own)
        setup=union_length((max(start,a['start']),min(live_end,a['end'],a['start']+overhead)) for a in own)
        idle=max(0.,live-occupied)
        block_start=max(start,min(live_end,blocked[key]))
        block_occupied=union_length((max(block_start,a['start']),min(live_end,a['end'])) for a in own)
        blocked_idle=max(0.,live_end-block_start-block_occupied)
        _close(end-start,live+released_block+released_complete,1e-6)
        assert 0<=setup<=occupied+TOL and occupied<=live+TOL and blocked_idle<=idle+TOL
        # All original slot boundaries are wake events, even after reclamation.
        assert len(events[index])==1,'missing/duplicate slot-start event'
        event=events[index][0];_close(float(event['time']),start)
        if complete<=start:assert event['status']=='released_complete'
        elif eligible and evidence<=start:assert event['status']=='released_observed_block'
        elif blocked[key]<=start:assert event['status']=='contact_blocked'
        elif own:assert event['status']=='executed'
        else:assert event['status'] in ('job_unavailable','no_remaining_payload')
        assert (event['status']=='executed')==bool(own),'forced event/action mismatch'
        rows.append(dict(slot_index=index,job=jid,contact=key,start=start,end=end,
            nominal_reserved_pair_seconds=end-start,live_reserved_pair_seconds=live,
            completed_release_pair_seconds=released_complete,observed_block_release_pair_seconds=released_block,
            causally_released_pair_seconds=release_seconds,actual_reserved_occupied_pair_seconds=occupied,
            actual_reserved_setup_pair_seconds=setup,retained_idle_pair_seconds=idle,
            retained_idle_after_observed_block_pair_seconds=blocked_idle,
            reclaimed_reused_satellite_seconds=union_length(reused[sat]),
            reclaimed_reused_ground_station_seconds=union_length(reused[gs]),
            forced_action_executed=bool(own)))
    assert set(saved)==set(expected)
    assert set(events)<=set(range(len(slots)))
    names=[name for name in rows[0] if name.endswith('seconds')] if rows else [
        'nominal_reserved_pair_seconds','live_reserved_pair_seconds','completed_release_pair_seconds',
        'observed_block_release_pair_seconds','causally_released_pair_seconds','actual_reserved_occupied_pair_seconds',
        'actual_reserved_setup_pair_seconds','retained_idle_pair_seconds','retained_idle_after_observed_block_pair_seconds',
        'reclaimed_reused_satellite_seconds','reclaimed_reused_ground_station_seconds']
    metrics={name:math.fsum(row[name] for row in rows) for name in names}
    metrics.update(reservation_slots=len(rows),observed_block_released_slots=len(expected),
        forced_slots_executed=sum(row['forced_action_executed'] for row in rows),
        retained_idle_resource_seconds=2*metrics['retained_idle_pair_seconds'],
        reclaimed_reused_resource_seconds=math.fsum(union_length(spans) for spans in all_reused.values()))
    # Disjoint original public calendars ensure per-slot and resource unions agree.
    _close(metrics['reclaimed_reused_resource_seconds'],metrics['reclaimed_reused_satellite_seconds']+metrics['reclaimed_reused_ground_station_seconds'],1e-6)
    return dict(metrics=metrics,slots=rows)


def run(results,output):
    from audit_r60_validation import hidden_assignments
    contexts=json.loads((results/'public_inputs.json').read_text());cache={};rows=[];slotrows=[]
    for trace,hidden in hidden_assignments(results,cache):
        context=contexts[trace['workload']]
        result=analyze_trace(trace,context,hidden)
        key={k:trace[k] for k in ('workload','seed','law','rho','arm','load')}
        rows.append(dict(**key,**result['metrics']));slotrows.extend(dict(**key,**r) for r in result['slots'])
    output.mkdir(parents=True,exist_ok=False)
    for name,data in [('per_trace.csv',rows),('per_slot.csv.gz',slotrows)]:
        if not data:continue
        opener=gzip.open if name.endswith('.gz') else open
        with opener(output/name,'wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    keys=('load','law','rho','arm');groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    numeric=[k for k in rows[0] if k.endswith('seconds')];means=[]
    for key,data in sorted(groups.items()):
        means.append(dict(zip(keys,key),traces=len(data),**{k:math.fsum(float(r[k]) for r in data)/len(data) for k in numeric}))
    with (output/'group_means.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
    report=dict(status='PASS',traces=len(rows),slots=len(slotrows),observed_block_releases=sum(r['observed_block_released_slots'] for r in rows),
        units='pair-seconds protect one satellite and one GS concurrently; reused resource-seconds sum distinct radio/time intersections',
        limitation='observed reuse is descriptive, not counterfactual recovered bytes or causal opportunity value',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={n:hashlib.sha256((results/n).read_bytes()).hexdigest() for n in ['full_traces.jsonl.gz','public_inputs.json']})
    (output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.results,a.output)
