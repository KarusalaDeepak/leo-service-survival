"""Independent R61 public-plan and unchanged physical/calendar verification.

No rolling-planner implementation is imported. Planned service credits are a
surrogate conditional on the root public history, not a guarantee of receipts.
"""
from __future__ import annotations
from collections import defaultdict
import argparse, csv, gzip, hashlib, json, math
from pathlib import Path
import numpy as np
from audit_r60_validation import validate_trace as validate_physical_trace

TOL=1e-7
BYTE_TOL=1e-9


def _finite(value):
    value=float(value);assert math.isfinite(value),value
    return value


def _close(actual,expected,tol=TOL):
    actual,expected=_finite(actual),_finite(expected)
    assert abs(actual-expected)<=tol,(actual,expected,tol)


def _survival(curve,age,left=False):
    if left:age=np.nextafter(float(age),-np.inf)
    if age<300:return 1.
    return float(curve[min(len(curve),math.floor(age/300))-1])


def expected_action_gb(contact,root_time,start,duration,remaining,overhead,rho,info,forecast=True):
    """Independently integrate a fixed root-history per-action service credit."""
    root_time,start,duration,remaining,overhead,rho=map(_finite,(root_time,start,duration,remaining,overhead,rho))
    rate,cs=_finite(contact['rate_gb_s']),_finite(contact['start'])
    assert rate>0 and duration>0 and remaining>0 and overhead>=0 and 0<=rho<1
    assert start>=max(root_time,cs)-TOL and duration<=remaining/rate+TOL
    opened=cs<=root_time
    assert bool(contact['opened_at_root'])==opened
    raw=contact.get('curve')
    if not opened:
        assert raw is None,'unopened-contact forecast leaked into certificate'
    if not forecast or not opened:
        assert raw is None or opened
        denominator=1.;conditional=lambda age:1.
    else:
        curve=np.asarray(raw,dtype=float)
        assert curve.ndim==1 and len(curve)>0 and np.isfinite(curve).all()
        assert np.all((curve>=0)&(curve<=1)) and np.all(np.diff(curve)<=1e-12)
        curve=np.maximum(curve,1e-6)
        denominator=_survival(curve,root_time-cs-300.)
        usable=info.get(contact['key'],{}).get('usable_through')
        if usable is not None:
            usable=_finite(usable);assert cs-TOL<=usable<=root_time+TOL
            denominator=min(denominator,_survival(curve,usable-cs,True))
        conditional=lambda age:min(1.,_survival(curve,age)/denominator)
    _close(contact['denominator'],denominator,1e-12)
    begin,end=start+overhead,start+overhead+duration
    boundaries={begin,end}
    for shift in (0.,300.):
        k0=math.floor((begin-cs-shift)/300.)-1;k1=math.ceil((end-cs-shift)/300.)+1
        for k in range(k0,k1+1):
            point=cs+shift+300.*k
            if begin<point<end:boundaries.add(point)
    edges=sorted(boundaries)
    expected=math.fsum((right-left)*rate*((1-rho)*conditional(left-cs)+rho*conditional(left-cs-300.)) for left,right in zip(edges,edges[1:]))
    return min(remaining,max(0.,expected))


def _overlap(a,b,c,d):return min(b,d)>max(a,c)+TOL


def _no_overlap(spans):
    end=-math.inf
    for start,stop in sorted((float(a),float(b)) for a,b in spans):
        assert stop>=start and start>=end-TOL,('resource overlap',start,stop,end)
        end=max(end,stop)


def _resources(contact):return ('sat:'+str(contact['sat']),'gs:'+str(contact['gs']))


def _score(terminal):
    return (int(terminal['completed']),round(float(terminal['fractional_progress']),12),round(float(terminal['expected_bytes']),12))


def validate_projected_plan(plan,state,root_time,horizon_end,overhead,rho,forecast):
    """Rebuild one nominal plan and its separately credited service surrogate."""
    jobs={str(j['id']):dict(j) for j in state['jobs']}
    assert len(jobs)==len(state['jobs'])
    contacts={str(c['key']):c for c in state['contacts']};assert len(contacts)==len(state['contacts'])
    blocked=set(state['blocked']);guarded=state['guarded'];hard=state['hard_fixed']
    info=state.get('info',{});caps=state.get('storage') or {}
    initial={jid:float(j['remaining']) for jid,j in jobs.items() if j.get('status','queued') in ('queued','unready','active') and float(j['remaining'])>TOL and float(j['deadline'])>root_time}
    for jid,j in jobs.items():
        for key in ['remaining','deadline','priority']:_finite(j[key])
        assert j['remaining']>=-TOL
    for key,entry in info.items():
        for name in ['usable_through','last_ack_time']:
            if entry.get(name) is not None:assert _finite(entry[name])<=root_time+TOL,'future ACK evidence'
    remaining={jid:float(j['remaining']) for jid,j in jobs.items()}
    status={jid:j.get('status','queued') for jid,j in jobs.items()}
    used=defaultdict(float)
    for jid,j in jobs.items():
        if status[jid] in ('queued','active'):used[str(j['sat'])]+=remaining[jid]
    spans=defaultdict(list);finishes=defaultdict(list);starts=defaultdict(list);events={root_time,horizon_end};credits=defaultdict(float);done={}
    active_resources=set();active_jobs=set()
    for raw in state['active_actions']:
        jid,key=str(raw['job']),str(raw['contact']);assert jid in jobs and key in contacts
        c=contacts[key];start,ps,end,amount=map(_finite,(raw['start'],raw['payload_start'],raw['planned_end'],raw['amount']))
        assert start<=root_time+TOL and end>=root_time-TOL and amount>0
        assert status[jid]=='active' and jid not in active_jobs
        active_jobs.add(jid);_close(ps,start+overhead);_close(end,ps+amount/float(c['rate_gb_s']))
        assert amount<=remaining[jid]+TOL and c['start']<=start+TOL and end<=min(c['end'],jobs[jid]['deadline'])+TOL
        for resource in _resources(c):
            assert resource not in active_resources,'duplicate active radio'
            active_resources.add(resource);spans[resource].append((root_time,end))
        if end<=horizon_end+1e-9:finishes[end].append((jid,amount,0.,True));events.add(end)
    assert set(state['busy'])==active_resources,'busy map differs from active public commitments'
    assert {jid for jid in initial if status[jid]=='active'}==active_jobs,'missing active public commitment'
    actions=plan['actions'];ordinary=0
    for index,a in enumerate(actions):
        start,end=map(_finite,(a['start'],a['end']));assert root_time-TOL<=start<horizon_end and end>start
        starts[start].append((index,a));events.add(start)
        if end<=horizon_end+1e-9:events.add(end)
        ordinary+=not bool(a['forced'])
    assert ordinary<=24 and int(plan['opportunistic_actions'])==ordinary,'opportunistic budget mismatch'
    for slot in state['live_slots']:
        if root_time<=float(slot['start'])<horizon_end:events.add(float(slot['start']))
    for jid in initial:
        j=jobs[jid]
        for time in [j.get('ready',root_time),j.get('available',j.get('ready',root_time)),j['deadline']]:
            time=float(time)
            if root_time<time<=horizon_end:events.add(time)
    for t in sorted(events):
        if t>horizon_end+1e-9:continue
        for jid,amount,credit,is_initial in finishes.get(t,[]):
            amount=min(remaining[jid],amount);remaining[jid]=max(0.,remaining[jid]-amount);used[str(jobs[jid]['sat'])]-=amount
            if not is_initial:credits[jid]+=min(amount,credit)
            status[jid]='done' if remaining[jid]<=TOL else 'queued'
            if status[jid]=='done':done.setdefault(jid,t)
        for jid in initial:
            j=jobs[jid];sat=str(j['sat'])
            if status[jid]=='unready' and float(j.get('ready',root_time))<=t:
                if used[sat]+remaining[jid]>float(caps.get(sat,math.inf))+TOL:status[jid]='rejected'
                else:used[sat]+=remaining[jid];status[jid]='queued'
            if status[jid]=='queued' and float(j['deadline'])<=t:
                used[sat]-=remaining[jid];status[jid]='expired'
        for slot in state['live_slots']:
            if t>=horizon_end or abs(float(slot['start'])-t)>TOL:continue
            jid=str(slot['job']);j=jobs[jid]
            eligible=(status[jid]=='queued' and float(j.get('available',j.get('ready',root_time)))<=t and str(slot['contact']) not in blocked and remaining[jid]>TOL)
            matches=[a for _,a in starts.get(t,[]) if a['forced'] and str(a['job'])==jid and str(a['contact'])==str(slot['contact'])]
            if eligible:assert len(matches)==1,'missing mandatory future owner action'
            else:assert not matches,'forced action when owner unavailable'
        for index,a in starts.get(t,[]):
            jid,key=str(a['job']),str(a['contact']);assert jid in initial and key in contacts
            j,c=jobs[jid],contacts[key];duration,amount,credit,ps,end=map(_finite,(a['duration'],a['amount'],a['expected_bytes'],a['payload_start'],a['end']))
            assert status[jid]=='queued' and float(j.get('available',j.get('ready',root_time)))<=t+TOL and t<j['deadline']
            assert float(j.get('ready',root_time))<=t+TOL and str(j['sat'])==str(c['sat']) and key not in blocked
            assert duration>0 and duration<=900+TOL;_close(ps,t+overhead);_close(end,ps+duration)
            assert c['start']<=t+TOL and end<=min(c['end'],j['deadline'])+TOL
            _close(amount,min(remaining[jid],duration*float(c['rate_gb_s'])))
            assert amount>0 and duration<=remaining[jid]/float(c['rate_gb_s'])+TOL
            expected=expected_action_gb(c,root_time,t,duration,remaining[jid],overhead,rho,info,forecast)
            _close(credit,expected,1e-8)
            own=None
            if a['forced']:
                matches=[q for q in state['live_slots'] if str(q['job'])==jid and str(q['contact'])==key and abs(float(q['start'])-t)<=TOL]
                assert len(matches)==1,'forced action lacks unique live owner slot'
                own=matches[0];assert end<=float(own['end'])+TOL and duration<=float(own['duration'])+TOL
                if own.get('slot_index') is not None:assert a.get('slot_index')==own['slot_index']
            else:assert end<=horizon_end+TOL,'ordinary action crosses planning horizon'
            for resource in _resources(c):
                for b,e in hard.get(resource,[]):assert not _overlap(t,end,float(b),float(e)),'projected fixed-operation overlap'
                removed=False
                for b,e in guarded.get(resource,[]):
                    if own is not None and not removed and abs(float(b)-float(own['start']))<=TOL and abs(float(e)-float(own['end']))<=TOL:
                        removed=True;continue
                    assert not _overlap(t,end,float(b),float(e)),'projected live-guard invasion'
                if own is not None:assert removed,'forced owner guard missing from frozen calendar'
                spans[resource].append((t,end))
            status[jid]='active'
            if end<=horizon_end+1e-9:finishes[end].append((jid,amount,credit,False))
    for intervals in spans.values():_no_overlap(intervals)
    per=plan['terminal']['per_job'];assert set(per)==set(initial),'terminal cohort differs from root unfinished jobs'
    rebuilt={}
    for jid,value in initial.items():
        actual=per[jid];left=max(0.,remaining[jid]);progress=max(0.,value-left);completed=left<=TOL
        _close(actual['initial_remaining'],value);_close(actual['remaining'],left);_close(actual['nominal_progress'],progress)
        assert bool(actual['nominal_completed'])==completed
        _close(actual['expected_bytes'],credits[jid],1e-8)
        assert -TOL<=credits[jid]<=progress+TOL
        if jid in done:_close(actual['completion_time'],done[jid])
        else:assert actual['completion_time'] is None
        rebuilt[jid]=dict(initial_remaining=value,remaining=left,nominal_progress=progress,nominal_completed=completed,expected_bytes=credits[jid])
    expected_completed=sum(v['nominal_completed'] for v in rebuilt.values())
    expected_progress=math.fsum(v['nominal_progress']/v['initial_remaining'] for v in rebuilt.values())
    expected_credit=math.fsum(v['expected_bytes'] for v in rebuilt.values())
    assert int(plan['terminal']['completed'])==expected_completed
    _close(plan['terminal']['fractional_progress'],expected_progress,1e-10);_close(plan['terminal']['expected_bytes'],expected_credit,1e-8)
    return dict(actions=len(actions),opportunistic_actions=ordinary,completed=expected_completed,expected_bytes=expected_credit,per_job=rebuilt)


def validate_plan_certificate(certificate):
    root,end,overhead,rho=map(_finite,(certificate['real_now'],certificate['horizon_end'],certificate['overhead'],certificate['rho']))
    assert end>root and overhead>=0 and 0<=rho<1
    requested=float(certificate.get('requested_horizon',end-root));assert requested>0
    state=certificate['public_state'];reference=certificate['reference'];selected=certificate['selected'];forecast=bool(certificate['forecast'])
    first=certificate.get('reference_first_action')
    floor_end=root+overhead+float(first[2]) if first else root
    _close(end,max(root+requested,floor_end))
    for c in state['contacts']:
        assert float(c['end'])>root-TOL and float(c['start'])<=end+TOL
        assert bool(c['opened_at_root'])==(float(c['start'])<=root<float(c['end']))
        if not c['opened_at_root']:assert c['curve'] is None and float(c['denominator'])==1.,'future assigned forecast leak'
        if not forecast:assert c['curve'] is None and float(c['denominator'])==1.
    ordinary_reference=[a for a in reference['actions'] if not a['forced']]
    at_root=[a for a in ordinary_reference if abs(float(a['start'])-root)<=1e-9]
    if first is not None:
        assert at_root and str(at_root[0]['job'])==str(first[0]) and str(at_root[0]['contact'])==str(first[1]),'reference first action differs from public baseline'
        _close(at_root[0]['duration'],first[2])
    else:assert not at_root,'reference invents an immediate baseline action'
    ref=validate_projected_plan(reference,state,root,end,overhead,rho,forecast)
    chosen=validate_projected_plan(selected,state,root,end,overhead,rho,forecast)
    assert reference['name']=='baseline'
    assert _score(selected['terminal'])>=_score(reference['terminal']),'selected plan worse than feasible reference'
    if _score(selected['terminal'])==_score(reference['terminal']):assert selected['name']=='baseline','exact tie must prefer baseline'
    if certificate['protect_high']:
        priorities={str(j['id']):float(j['priority']) for j in state['jobs']}
        for jid in ref['per_job']:
            if priorities[jid]<8:continue
            a,b=ref['per_job'][jid],chosen['per_job'][jid]
            assert b['nominal_completed']>=a['nominal_completed'],'high-priority projected completion lost'
            assert b['nominal_progress']+TOL>=a['nominal_progress'],'high-priority projected nominal progress lost'
            assert b['expected_bytes']+TOL>=a['expected_bytes'],'high-priority projected service credit lost'
    if certificate['protect_bytes']:assert chosen['expected_bytes']+TOL>=ref['expected_bytes'],'projected byte guard violated'
    ordinary=[a for a in selected['actions'] if not a['forced']]
    first_selected=min(enumerate(ordinary),key=lambda x:(x[1]['start'],x[0]))[1] if ordinary else None
    if first_selected is not None:
        assert first_selected['start']>=root-TOL
        if first_selected['start']>root+1e-9:assert first_selected['start']<=end
    return dict(status='PASS',reference_actions=ref['actions'],selected_actions=chosen['actions'],protected_high_identities=sum(float(j['priority'])>=8 and str(j['id']) in ref['per_job'] for j in state['jobs']),
        selected_first_action=first_selected,reference_score=list(_score(reference['terminal'])),selected_score=list(_score(selected['terminal'])))


def _field(contact,name):return contact[name] if isinstance(contact,dict) else getattr(contact,name)


def _canonical_spans(mapping):
    return {str(k):sorted((float(a),float(b)) for a,b in spans) for k,spans in mapping.items() if spans}


def validate_certificates_against_trace(trace,context,hidden_onsets,overhead=10.):
    """Bind every changed/wait plan to its actual already-observed public state."""
    from analyze_r60_reservations import public_history
    history=public_history(trace,context,hidden_onsets,overhead)
    contacts={str(_field(c,'key')):c for c in context['contacts']};jobs={str(j['id']):j for j in context['jobs']}
    load=float(trace.get('load',1.));slots=trace.get('reservation_slots',[])
    certificates=trace.get('planning_certificates',[]);phase=trace.get('phase3')
    if phase is None:
        assert not certificates;return dict(certificates=0,immediate_deviations=0,waits=0,projected_actions=0)
    assert phase['planner']=='rolling_portfolio'
    assert len(certificates)==int(phase['changed_first_actions'])
    assert int(phase['reference_first_actions'])+int(phase['changed_first_actions'])+int(phase.get('no_action_states',0))==int(phase['decisions'])
    assert int(phase['plans_evaluated'])%5==0 and 0<=int(phase['plans_evaluated'])<=5*int(phase['decisions'])
    assert sum(int(x) for x in phase['selected_plans'].values())==int(phase['decisions'])
    assert 0<=int(phase['deliberate_waits'])<=int(phase['changed_first_actions'])
    for name,enabled in [('high',phase['protect_high']),('bytes',phase['protect_bytes'])]:
        count=int(phase['guard_rejections_'+name]);assert 0<=count<=4*int(phase['decisions'])
        if not enabled:assert count==0
    ack_by_action={}
    for action in history['actions']:ack_by_action[action['index']]=action
    actions=sorted(history['actions'],key=lambda a:a['index']);decisions=set();matched_actions=set();waits=immediate=planned=0
    # Match exact original action/ACK pairs once, retaining the controller's
    # public planned finish rather than its possibly earlier realized ACK.
    ack_queues=defaultdict(list)
    for index,a in enumerate(trace['actions']):ack_queues[str(a[2])].append((index,a))
    ack_rows=[]
    for ack in trace['acknowledgements']:
        index,a=ack_queues[str(ack['contact'])].pop(0)
        ack_rows.append((index,a,ack))
    for entry in certificates:
        index=int(entry['decision_index']);assert index not in decisions and 1<=index<=int(phase['decisions']);decisions.add(index)
        cert=entry['certificate'];now=float(entry['time']);_close(cert['real_now'],now)
        _close(cert['requested_horizon'],phase['requested_horizon'])
        assert bool(cert['protect_high'])==bool(phase['protect_high']) and bool(cert['protect_bytes'])==bool(phase['protect_bytes'])
        checked=validate_plan_certificate(cert);planned+=checked['reference_actions']+checked['selected_actions']
        first=checked['selected_first_action'];state=cert['public_state'];statejobs={str(j['id']):j for j in state['jobs']}
        assert set(statejobs)==set(jobs),'planner omitted a public job identity'
        cursor=int(entry['action_cursor']);assert 0<=cursor<=len(actions)
        assert all(a['start']<=now for a in actions[:cursor]),'action cursor includes a future start'
        selected_index=None
        if first is not None and abs(float(first['start'])-now)<=1e-9:
            matches=[a for a in actions if a['index'] not in matched_actions and abs(a['start']-now)<=TOL and a['job']==str(first['job']) and a['contact']==str(first['contact']) and abs(a['duration']-float(first['duration']))<=TOL]
            assert len(matches)==1,'changed first action not executed as certified'
            selected_index=matches[0]['index'];assert selected_index==cursor,'certificate cursor differs from immediate execution order'
            matched_actions.add(selected_index);immediate+=1
        else:
            assert first is not None and float(first['start'])>now+1e-8,'changed plan must execute or deliberately wait'
            if cursor<len(actions):assert actions[cursor]['start']>now,'deliberate wait skipped an immediate action'
            waits+=1
        received=defaultdict(float);actual_info={};available={jid:float(j.get('ready',0.)) for jid,j in jobs.items()}
        for action_index,a,ack in ack_rows:
            if float(ack['time'])>now:continue
            jid,key=str(a[1]),str(a[2]);received[jid]+=float(ack['acknowledged_bytes'])
            info=actual_info.setdefault(key,{});info['last_ack_time']=ack['time'];info['last_ack_bytes']=ack['acknowledged_bytes']
            if ack['full_progress']:info['usable_through']=ack['time']
            detected=abs(float(ack['time'])-history['alarms'].get(key,math.inf))<=TOL
            if not ack['full_progress'] or detected:available[jid]=float(ack['time'])+10.
        assert set(state['info'])==set(actual_info),'planner ACK history keys differ'
        for key,values in actual_info.items():
            assert set(state['info'][key])==set(values)
            for name,value in values.items():_close(state['info'][key][name],value)
        active_public=state['active_actions'];active_indices=set()
        for active in active_public:
            candidates=[a for a in actions if a['job']==str(active['job']) and a['contact']==str(active['contact']) and abs(a['start']-float(active['start']))<=TOL and a['start']<=now+TOL and a['end']>now+1e-9]
            assert len(candidates)==1,'active public commitment does not match actual history'
            a=candidates[0];assert a['index'] not in active_indices;active_indices.add(a['index'])
            if selected_index is not None:assert a['index']<selected_index
            planned_end=a['start']+overhead+a['duration'];_close(active['planned_end'],planned_end)
            _close(active['payload_start'],a['start']+overhead)
            original=jobs[a['job']]['volume']*load
            before=math.fsum(float(ack['acknowledged_bytes']) for _,aa,ack in ack_rows if str(aa[1])==a['job'] and float(ack['time'])<=a['start']+1e-9)
            amount=min(original-before,a['duration']*float(_field(contacts[a['contact']],'rate_gb_s')));_close(active['amount'],amount)
        required={a['index'] for a in actions[:cursor] if a['end']>now}
        assert required==active_indices,'planner active state differs from already-started transmissions'
        active_jobs={a['job'] for a in actions if a['index'] in active_indices}
        for jid,j in jobs.items():
            current=statejobs[jid]
            for name in ['sat','priority','ready','deadline']:
                if name=='sat':assert str(current[name])==str(j[name])
                else:_close(current[name],j[name])
            remaining=float(j['volume'])*load-received[jid];_close(current['remaining'],remaining)
            if j['ready']>now:status='unready'
            elif trace['job_outcomes'][jid]['status']=='rejected':status='rejected'
            elif history['completed'].get(jid,math.inf)<=now:status='done'
            elif jid in active_jobs:status='active'
            elif j['deadline']<=now+1e-9:status='expired'
            else:status='queued'
            assert current['status']==status,(jid,current['status'],status,now)
            _close(current.get('available',current['ready']),available[jid])
        blocked={key for key in contacts if min(history['alarms'].get(key,math.inf),history['partial'].get(key,math.inf))<=now}
        assert set(state['blocked'])==blocked,'planner observed-block set differs from received evidence'
        expected_live=[];guards={resource:list(spans) for resource,spans in context.get('fixed',{}).items()}
        for i,slot in enumerate(slots):
            if slot['end']<=now or history['completed'].get(str(slot['job']),math.inf)<=now or str(slot['contact']) in blocked:continue
            expected_live.append(dict(slot_index=i,**slot));contact=contacts[str(slot['contact'])]
            for resource in ('sat:'+str(_field(contact,'sat')),'gs:'+str(_field(contact,'gs'))):guards.setdefault(resource,[]).append([slot['start'],slot['end']])
        assert state['live_slots']==expected_live,'planner live slot set differs from actual CRR guards'
        assert _canonical_spans(state['guarded'])==_canonical_spans(guards)
        assert _canonical_spans(state['hard_fixed'])==_canonical_spans(context.get('fixed',{}))
        assert state.get('storage')==context.get('storage'),'planner buffer capacities differ from public inputs'
        for c in state['contacts']:
            source=contacts[str(c['key'])]
            for name in ['sat','gs']:
                assert str(c[name])==str(_field(source,name))
            for name in ['start','end','rate_gb_s']:_close(c[name],_field(source,name))
            if c['opened_at_root'] and cert['forecast']:
                allowed=np.maximum(np.asarray(_field(source,'isotonic'),dtype=float),1e-6)
                assert np.array_equal(np.asarray(c['curve'],dtype=float),allowed),'planner open-contact forecast differs from available prediction'
    assert waits==int(phase['deliberate_waits'])
    return dict(certificates=len(certificates),immediate_deviations=immediate,waits=waits,projected_actions=planned)


def validate_trace(record,public_context,hidden_onsets,overhead=10.,residual_rate=0.):
    trace=record.get('trace',record)
    checked=validate_physical_trace(record,public_context,hidden_onsets,overhead,residual_rate)
    planner=validate_certificates_against_trace(trace,public_context,hidden_onsets,overhead)
    checked.update(planning_certificates_checked=planner['certificates'],planning_immediate_deviations_checked=planner['immediate_deviations'],planning_waits_checked=planner['waits'],projected_actions_checked=planner['projected_actions'])
    return checked


# Full-archive and inference postprocessing below does not alter the per-run
# validation API used by the frozen experiment.
def _read_csv(path):
    with Path(path).open() as handle:return list(csv.DictReader(handle))


def _key(row):return row['workload'],int(row['seed']),row['law'],float(row['rho']),row['arm']


def inference_audit(results):
    import pandas as pd
    frame=pd.read_csv(results/'runs.csv',float_precision='round_trip');saved=pd.read_csv(results/'paired_intervals.csv',float_precision='round_trip')
    assert len(frame)==1680 and len(saved)==135
    assert not saved.duplicated(['load','law','rho','metric','left','right']).any()
    rng=np.random.default_rng(61061);seed_draws=rng.integers(12,size=(20000,12));workload_draws=rng.integers(4,size=(20000,4))
    sw=np.array([np.bincount(draw,minlength=12) for draw in seed_draws]);ww=np.array([np.bincount(draw,minlength=4) for draw in workload_draws])
    errors=[];checks=family_rows=0
    for row in saved.itertuples(index=False):
        part=frame[frame.load.eq(row.load)&frame.law.eq(row.law)&frame.rho.eq(row.rho)]
        assert row.left=='rolling' and row.right in ('r60','static','rolling_no_forecast','rolling_short','rolling_no_high_guard','rolling_no_byte_guard')
        if row.right in ('rolling_short','rolling_no_high_guard','rolling_no_byte_guard'):assert row.load==10.4 and row.law=='ipcw' and row.rho==0
        assert row.metric in ('completed','high_completed','goodput','high_fraction','retained_idle_pair_seconds')
        scale=100. if row.metric in ('goodput','high_fraction') else 1.
        pivot=part.pivot(index=['workload','seed'],columns='arm',values=row.metric)
        delta=((pivot[row.left]-pivot[row.right])*scale).unstack('seed').to_numpy();assert delta.shape==(4,12) and np.isfinite(delta).all()
        distribution=np.einsum('bi,ij,bj->b',ww,delta,sw,optimize=True)/48.
        size=4 if row.right in ('r60','rolling_no_forecast') and row.metric in ('completed','high_completed','goodput','high_fraction') else 0
        assert row.family_size==size,'interval multiplicity family differs from frozen protocol'
        actual=[row.difference,row.lo95,row.hi95];expected=[delta.mean(),*np.quantile(distribution,[.025,.975])]
        if size:
            family_rows+=1;actual.extend([row.family_lo95,row.family_hi95]);expected.extend(np.quantile(distribution,[.05/8,1-.05/8]))
        else:assert math.isnan(row.family_lo95) and math.isnan(row.family_hi95)
        tolerance=1e-9 if row.metric.endswith('seconds') else 1e-12
        for a,b in zip(actual,expected):
            err=abs(float(a)-float(b));assert err<=tolerance,(row.metric,a,b,tolerance);errors.append(err);checks+=1
    assert family_rows==64
    means=pd.read_csv(results/'means.csv',float_precision='round_trip');assert len(means)==140
    numeric=[x for x in frame.select_dtypes(include=[np.number]).columns if x not in ('load','rho')]
    mean_errors=[];mean_checks=0
    for row in means.to_dict(orient='records'):
        part=frame
        for name in ('workload','load','law','rho','arm'):part=part[part[name].eq(row[name])]
        assert len(part)==12
        for name in numeric:
            expected=float(part[name].mean());actual=row[name]
            if math.isnan(expected):assert math.isnan(actual);continue
            tolerance=1e-7 if name.endswith('seconds') else 1e-12
            error=abs(float(actual)-expected);assert error<=tolerance,(name,actual,expected,tolerance);mean_errors.append(error);mean_checks+=1
    return dict(paired_intervals=len(saved),family_rows=family_rows,interval_numeric_checks=checks,max_interval_absolute_error=max(errors,default=0.),
        group_means=len(means),mean_numeric_checks=mean_checks,max_mean_absolute_error=max(mean_errors,default=0.),
        interval_seconds_absolute_tolerance=1e-9,interval_other_absolute_tolerance=1e-12,mean_seconds_absolute_tolerance=1e-7,mean_other_absolute_tolerance=1e-12,
        resampling='Independent multiplicity matrices; PCG64 61061 seed-axis before workload-axis, 20000 paired crossed4x12 draws')


def audit(results,output):
    import tempfile
    import run_r53_headroom as reference
    from audit_r58_validation import audit_results
    from analyze_r60_reservations import analyze_trace
    assert not output.exists();output.mkdir(parents=True)
    public=json.loads((results/'public_inputs.json').read_text());assert len(public)==8
    assert {int(v['public_rng_seed']) for v in public.values()}==set(range(6101,6105))
    rows=_read_csv(results/'runs.csv');lookup={_key(r):r for r in rows};assert len(lookup)==len(rows)==1680
    expected=set()
    for name,spec in public.items():
        for seed in range(124,136):
            for law in ('uniform','ipcw'):
                for rho in (0.,.5):
                    arms=['r60','static','rolling','rolling_no_forecast']
                    if spec['load']==10.4 and law=='ipcw' and rho==0:arms+=['rolling_short','rolling_no_high_guard','rolling_no_byte_guard']
                    expected.update((name,seed,law,rho,arm) for arm in arms)
    assert set(lookup)==expected,'changed or incomplete frozen R61 grid'
    projection=output/'physical_runner_input.csv';fields=[n for n in rows[0] if n!='completion_delay_seconds']
    with projection.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({n:r[n] for n in fields} for r in rows)
    trace_projection=output/'physical_trace_projection.jsonl.gz'
    with gzip.open(results/'full_traces.jsonl.gz','rt') as src,gzip.open(trace_projection,'wt') as dest:
        for line in src:
            trace=json.loads(line)
            for name in ['reservation_slots','reservation_events','reservation_releases','planning_certificates']:trace.pop(name,None)
            dest.write(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    with tempfile.TemporaryDirectory(prefix='r61_physical_') as tmp:
        p=Path(tmp);(p/'runs.csv').symlink_to(projection.resolve());(p/'full_traces.jsonl.gz').symlink_to(trace_projection.resolve())
        for name in ['public_inputs.json','priority_classes.csv','nominal_certificates.json']:(p/name).symlink_to((results/name).resolve())
        audit_results(p,output/'physical')
    base=reference.build_context();assignment={};seen=set();requests_by_case=defaultdict(dict);checked_rows=[]
    slot_total=release_total=certificate_total=projected_total=wait_total=immediate_total=undefined=0
    with gzip.open(results/'full_traces.jsonl.gz','rt') as handle:
        for line in handle:
            trace=json.loads(line);key=_key(trace);assert key in expected and key not in seen;seen.add(key);row=lookup[key];spec=public[key[0]]
            seed,law=key[1],key[2]
            if (seed,law) not in assignment:
                z=0 if law=='uniform' else 1;hidden={};curves={}
                for contact in base['contacts']:
                    i=reference.old.panel.assignment(seed,contact,base['weights'],base['residual'])[z]
                    hidden[contact.key]=contact.start+int(base['steps'][i])*300 if base['failed'][i] else math.inf
                    curves[contact.key]=base['curves']['stable_native'][i]
                assignment[seed,law]=(hidden,curves)
            hidden,curves=assignment[seed,law]
            context={**spec,'contacts':[{**raw,'isotonic':curves[raw['key']]} for raw in spec['contacts']]}
            accounting=analyze_trace(trace,context,hidden)['metrics']
            plans=validate_certificates_against_trace(trace,context,hidden)
            slot_total+=accounting['reservation_slots'];release_total+=accounting['observed_block_released_slots'];certificate_total+=plans['certificates'];projected_total+=plans['projected_actions'];wait_total+=plans['waits'];immediate_total+=plans['immediate_deviations']
            for name,value in accounting.items():
                if name in row:_close(row[name],value,1e-6 if name.endswith('seconds') else 1e-9)
            phase=trace.get('phase3',{})
            rolling=key[-1].startswith('rolling')
            assert bool(phase)==rolling
            if rolling:
                _close(phase['requested_horizon'],300. if key[-1]=='rolling_short' else 1800.)
                assert bool(phase['protect_high'])==(key[-1]!='rolling_no_high_guard')
                assert bool(phase['protect_bytes'])==(key[-1]!='rolling_no_byte_guard')
                for name in ['decisions','plans_evaluated','changed_first_actions','deliberate_waits','reference_first_actions','guard_rejections_high','guard_rejections_bytes','no_action_states','projected_actions_total','projected_actions_max']:_close(row['planning_'+name],phase.get(name,0))
            else:
                for name in row:
                    if name.startswith('planning_'):_close(row[name],0.)
            _close(row['planning_saved_certificates'],plans['certificates'])
            jobs={str(j['id']):j for j in spec['jobs']};queue=defaultdict(list);received=defaultdict(float);times={};occupied=0.
            for start,jid,contact,duration in trace['actions']:queue[str(contact)].append((str(jid),float(start)))
            for ack in trace['acknowledgements']:
                jid,start=queue[str(ack['contact'])].pop(0);received[jid]+=ack['acknowledged_bytes'];occupied+=float(ack['time'])-start
                if received[jid]>=jobs[jid]['volume']*trace['load']-TOL:times.setdefault(jid,ack['time'])
            _close(row['completion_delay_count'],len(times));_close(row['completed'],len(times));_close(row['occupied_seconds'],occupied)
            _close(row['ready_misses'],len(jobs)-len(times));_close(row['released_misses'],len(spec['tasks'])-len(times))
            horizon=max(j['deadline'] for j in jobs.values());_close(row['satellite_utilization'],occupied/(len(spec['storage'])*horizon),1e-12);_close(row['ground_utilization'],occupied/(len({raw['gs'] for raw in spec['contacts']})*horizon),1e-12)
            if times:_close(row['completion_delay_seconds'],math.fsum(t-jobs[j]['ready'] for j,t in times.items())/len(times))
            else:assert row['completion_delay_seconds']=='';undefined+=1
            requests_by_case[key[:-1]][key[-1]]=trace['requests']
            checked_rows.append(dict(workload=key[0],seed=key[1],law=key[2],rho=key[3],arm=key[4],planning_certificates=plans['certificates'],projected_actions=plans['projected_actions'],waits=plans['waits'],immediate_deviations=plans['immediate_deviations']))
    assert seen==expected
    transitions=_read_csv(results/'identity_transitions.csv');assert len(transitions)==1296;transition_keys=set()
    for row in transitions:
        case=row['workload'],int(row['seed']),row['law'],float(row['rho']);identity=(*case,row['left'],row['right']);assert identity not in transition_keys;transition_keys.add(identity)
        assert row['left']=='rolling'
        left,right=requests_by_case[case][row['left']],requests_by_case[case][row['right']]
        gains={t for t in left if left[t]['completed'] and not right[t]['completed']};losses={t for t in left if right[t]['completed'] and not left[t]['completed']}
        saved_gains=json.loads(row['gained_ids']);saved_losses=json.loads(row['lost_ids']);assert len(saved_gains)==len(set(saved_gains)) and set(saved_gains)==gains;assert len(saved_losses)==len(set(saved_losses)) and set(saved_losses)==losses
        tasks=public[row['workload']]['tasks'];_close(row['high_gains'],sum(tasks[t]['priority']>=8 for t in gains));_close(row['high_losses'],sum(tasks[t]['priority']>=8 for t in losses))
    precision=_read_csv(results/'precision.csv');assert len(precision)==192
    assert {_key(row) for row in precision}=={(workload,seed,law,0.,'rolling') for workload in public for seed in range(124,136) for law in ('uniform','ipcw')}
    precision_changes=[]
    for row in precision:
        assert row['changed_trace'] in ('True','False') and row['changed_requests'] in ('True','False')
        for name in ('completed_delta','delivered_gb_delta'):_finite(row[name])
        if row['changed_trace']=='False' and row['changed_requests']=='False':_close(row['completed_delta'],0.);_close(row['delivered_gb_delta'],0.)
        else:precision_changes.append(row)
    infer=inference_audit(results)
    with (output/'validated_planning_traces.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(checked_rows[0]));writer.writeheader();writer.writerows(checked_rows)
    report=dict(status='PASS',validated_traces=len(seen),priority_class_rows=10*len(seen),nominal_certificates=8,original_slots=slot_total,observed_block_releases=release_total,
        planning_certificates=certificate_total,projected_actions_reconstructed=projected_total,deliberate_wait_certificates=wait_total,immediate_deviation_certificates=immediate_total,
        identity_contrasts=len(transitions),undefined_completion_delay_traces=undefined,precision_ledger_rows=192,precision_ledger_changed_cases=len(precision_changes),precision_changes=precision_changes,
        precision_scope='Exact saved ledger grid; any changed cases require separate independent replay before a stability claim',
        physical_audit=json.loads((output/'physical/audit.json').read_text()),inference_audit=infer,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256((results/name).read_bytes()).hexdigest() for name in ['runs.csv','full_traces.jsonl.gz','public_inputs.json','priority_classes.csv','identity_transitions.csv','precision.csv','nominal_certificates.json','paired_intervals.csv','means.csv']},
        scope='All actual physical/CRR traces and every saved changed/wait projection; unchanged unlogged portfolios not independently re-solved; no EO field validation or realized priority/byte guarantee')
    (output/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();audit(args.results,args.output)
