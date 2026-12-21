"""Bounded public-information rolling-horizon plan portfolio.

Nominal completions and frozen-history expected service are separate surrogates.
Only the first action executes; none of the planning guards guarantees realized
outcomes under hidden failures. Unopened assigned forecasts are never read.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import copy
import bisect
import math
from typing import Any
from r55_priority_scheduler import public_capacity_gb
from r59_expected_delivery import choose_job_action

TOL=1e-7
FLOOR=1e-6
MAX_OPPORTUNISTIC=24
PLAN_NAMES=('baseline','srpt','edf','slack','hold')

@dataclass(frozen=True)
class Contact:
    key:str
    sat:str
    gs:str
    start:float
    end:float
    rate_gb_s:float
    opened_at_root:bool
    curve:tuple[float,...]|None
    denominator:float
    step_s:float=300.
    first_boundary_s:float=300.
    interpolation:str='step'

def _survival(curve,elapsed,left=False,*,step_s=300.,first_boundary_s=300.,interpolation='step'):
    if left:elapsed=math.nextafter(float(elapsed),-math.inf)
    if step_s<=0 or first_boundary_s<0 or interpolation not in ('step','linear'):
        raise ValueError('invalid survival-grid convention')
    if elapsed<first_boundary_s:return 1.
    index=(elapsed-first_boundary_s)/step_s
    if interpolation=='step':return curve[min(len(curve)-1,math.floor(index))]
    lower=min(len(curve)-1,math.floor(index))
    if lower>=len(curve)-1:return curve[-1]
    frac=index-lower
    return curve[lower]+frac*(curve[lower+1]-curve[lower])

def _prepare(contact,now,info,forecast,*,step_s=300.,first_boundary_s=300.,interpolation='step'):
    opened=contact.start<=now<contact.end
    curve=None;denominator=1.
    if opened and forecast:
        # This is the ONLY access to an assigned forecast, at the real clock.
        raw=tuple(float(v) for v in contact.isotonic)
        if not raw or any(not math.isfinite(v) or not 0<=v<=1 for v in raw) or any(b>a+1e-12 for a,b in zip(raw,raw[1:])):
            raise ValueError('finite nonincreasing survival curve in [0,1] required')
        curve=tuple(max(v,FLOOR) for v in raw)
        denominator=_survival(curve,now-contact.start-step_s,step_s=step_s,
                              first_boundary_s=first_boundary_s,interpolation=interpolation)
        through=info.get(contact.key,{}).get('usable_through')
        if through is not None:
            if not math.isfinite(float(through)) or not contact.start<=through<=now:raise ValueError('causal full ACK required')
            denominator=min(denominator,_survival(curve,through-contact.start,True,step_s=step_s,
                                                   first_boundary_s=first_boundary_s,interpolation=interpolation))
    return Contact(str(contact.key),str(contact.sat),str(contact.gs),float(contact.start),float(contact.end),
                   float(contact.rate_gb_s),opened,curve,denominator,step_s,first_boundary_s,interpolation)

def _conditional(contact,when,left=False):
    return 1. if contact.curve is None else min(1.,_survival(contact.curve,when-contact.start,left,
        step_s=contact.step_s,first_boundary_s=contact.first_boundary_s,
        interpolation=contact.interpolation)/contact.denominator)

def expected_bytes(contact,start,duration,overhead,rho):
    """Integrate a future action using evidence frozen at the REAL decision time."""
    left=start+overhead;end=left+duration
    step=contact.step_s;first=math.floor((left-contact.start-contact.first_boundary_s)/step)+1
    last=math.ceil((end-contact.start-contact.first_boundary_s)/step)
    edges=[left]+[contact.start+contact.first_boundary_s+step*k for k in range(first,last)
        if left<contact.start+contact.first_boundary_s+step*k<end]+[end]
    if contact.interpolation=='step':
        return contact.rate_gb_s*math.fsum((b-a)*((1-rho)*_conditional(contact,a)+rho*_conditional(contact,a-300))
                                            for a,b in zip(edges,edges[1:]))
    # Linear interpolation is integrated by the trapezoid rule on the exact
    # piecewise-linear knots; this is exact on each interval between knots.
    return contact.rate_gb_s*math.fsum((b-a)*(((1-rho)*_conditional(contact,a)+rho*_conditional(contact,a-300))+
        ((1-rho)*_conditional(contact,b)+rho*_conditional(contact,b-300)))/2 for a,b in zip(edges,edges[1:]))

def _capacity_envelope(contacts,fixed,blocked):
    """Same optimistic max-rate integral, prepared once instead of per query."""
    usable=[c for c in contacts if c.key not in blocked]
    points=sorted({x for c in usable for x in (c.start,c.end)} | {float(x) for span in fixed for x in span})
    if len(points)<2:return lambda left,right:0.
    rates=[];areas=[0.]
    for a,b in zip(points,points[1:]):
        rate=0. if any(l<=a<r for l,r in fixed) else max((c.rate_gb_s for c in usable if c.start<=a<c.end),default=0.)
        rates.append(rate);areas.append(areas[-1]+(b-a)*rate)
    def integral(t):
        if t<=points[0]:return 0.
        if t>=points[-1]:return areas[-1]
        i=bisect.bisect_right(points,t)-1
        return areas[i]+(t-points[i])*rates[i]
    return lambda left,right:max(0.,integral(right)-integral(left)) if right>left else 0.

def _resources(c):return ('sat:'+c.sat,'gs:'+c.gs)

def _same_action(a,b):
    if a is None or b is None:return a is b
    return a[0]==b[0] and a[1]==b[1] and a[2]==b[2]

def _terminal(initial,jobs,credits,completed):
    per={}
    for jid,remaining in initial.items():
        left=max(0.,jobs[jid]['remaining']);done=left<=TOL
        per[jid]=dict(initial_remaining=remaining,remaining=left,nominal_progress=max(0.,remaining-left),nominal_completed=done,
                      expected_bytes=credits.get(jid,0.),completion_time=completed.get(jid))
    return dict(completed=sum(v['nominal_completed'] for v in per.values()),
                fractional_progress=math.fsum(v['nominal_progress']/v['initial_remaining'] for v in per.values()),
                expected_bytes=math.fsum(v['expected_bytes'] for v in per.values()),per_job=per)

def _rollout(name,public_jobs,contacts,now,end,guarded,hard_fixed,slots,active_actions,blocked,overhead,rho,
             base_action,storage,capacity_cache,duration_candidates,max_chunk_s):
    jobs={str(j['id']):copy.deepcopy(j) for j in public_jobs}
    initial={jid:float(j['remaining']) for jid,j in jobs.items() if j.get('status','queued') in ('queued','unready','active') and j['remaining']>TOL and j['deadline']>now}
    bykey={c.key:c for c in contacts};bysat=defaultdict(list);nominal=defaultdict(float)
    for c in contacts:bysat[c.sat].append(c);nominal[c.sat]=max(nominal[c.sat],c.rate_gb_s)
    for v in bysat.values():v.sort(key=lambda c:(c.start,c.end,c.key))
    used=defaultdict(float)
    for j in jobs.values():
        if j.get('status','queued') in ('queued','active','awaiting_ack'):used[j['sat']]+=j['remaining']
    caps=storage or {};busy={};inflight=[];actions=[];credits=defaultdict(float);done={};count=0
    for raw in active_actions:
        a={**raw,'end':float(raw['planned_end']),'expected_bytes':0.,'initial_inflight':True}
        if a['end']<now-1e-8:raise ValueError('active planned end precedes real time')
        c=bykey[a['contact']]
        for resource in _resources(c):
            if resource in busy:raise ValueError('overlapping active resource')
            busy[resource]=a['end']
        inflight.append(a)
    original_slots=[dict(x) for x in slots]
    events={now,end}
    for c in contacts:
        if now<c.start<=end:events.add(c.start)
        if now<c.end<=end:events.add(c.end)
    for j in jobs.values():
        for t in [j.get('ready',now),j.get('available',j.get('ready',now)),j['deadline']]:
            if now<t<=end:events.add(float(t))
    for spans in guarded.values():
        for b,e in spans:
            if now<b<=end:events.add(float(b))
            if now<e<=end:events.add(float(e))
    for a in inflight:
        if now<=a['end']<=end:events.add(a['end'])
    for q in original_slots:
        if now<=q['start']<=end:events.add(float(q['start']))
    hold=None
    if name=='hold':
        opportunities=[]
        for jid in initial:
            j=jobs[jid]
            if j.get('status') in ('rejected','expired'):continue
            for c in bysat[j['sat']]:
                t=max(float(j.get('ready',now)),float(j.get('available',j.get('ready',now))),c.start)
                if now+1e-8<t<min(end,c.end-overhead,j['deadline']-overhead) and c.key not in blocked:
                    opportunities.append((t,j['deadline'],j['remaining']/c.rate_gb_s,jid,c.key))
        if opportunities:
            t,_,_,jid,key=min(opportunities);hold=(t,set(_resources(bykey[key])));events.add(t)
    first_override=name=='baseline' and base_action is not None
    envelopes=capacity_cache.setdefault('envelopes',{})
    def cap_for(j,t):
        if j['sat'] not in envelopes:envelopes[j['sat']]=_capacity_envelope(bysat[j['sat']],hard_fixed.get('sat:'+j['sat'],()),blocked)
        key=('capacity',j['sat'],j['deadline'],t)
        if key not in capacity_cache:capacity_cache[key]=envelopes[j['sat']](t,j['deadline'])
        return capacity_cache[key]
    def projected_expected(c,t,duration):
        key=('expected',c.key,t,duration,overhead,rho)
        if key not in capacity_cache:capacity_cache[key]=expected_bytes(c,t,duration,overhead,rho)
        return capacity_cache[key]
    def candidates(t):
        values=[]
        future_ready=[max(float(j.get('ready',now)),float(j.get('available',j.get('ready',now)))) for j in jobs.values() if j.get('status')=='unready' and max(float(j.get('ready',now)),float(j.get('available',j.get('ready',now))))>t]
        next_ready=min(future_ready,default=math.inf)
        for jid in initial:
            j=jobs[jid]
            if j.get('status','queued')!='queued' or not j.get('available',j.get('ready',now))<=t<j['deadline'] or j['remaining']<=TOL:continue
            passes=j['remaining']<=cap_for(j,t)+TOL
            for c in bysat[j['sat']]:
                if c.key in blocked or not c.start<=t<c.end:continue
                resources=_resources(c)
                if any(resource in busy for resource in resources):continue
                if hold and t<hold[0] and any(resource in hold[1] for resource in resources):continue
                limit=min(end,c.end,j['deadline'])
                for resource in resources:
                    for b,e in guarded.get(resource,()):
                        if b<=t<e:limit=t
                        elif t<b<limit:limit=b
                maximum=min(max_chunk_s,limit-t-overhead,j['remaining']/c.rate_gb_s)
                if maximum<=1e-8:continue
                durations={min(d,maximum) for d in duration_candidates}
                if name!='baseline' and t+overhead<next_ready<t+overhead+maximum:durations.add(next_ready-t-overhead)
                for duration in sorted(durations):
                    finish=t+overhead+duration;amount=min(j['remaining'],duration*c.rate_gb_s)
                    expected=min(amount,max(0.,projected_expected(c,t,duration)))
                    probability=_conditional(c,finish,True) if duration>=j['remaining']/c.rate_gb_s else 0.
                    occupied=overhead+duration
                    caed=(int(passes),probability/occupied,expected/(j['remaining']*occupied),expected/occupied,-finish,-j['deadline'],j['priority'],jid,c.key)
                    work=j['remaining']/nominal[j['sat']]
                    if name=='srpt':score=(int(passes),-work,*caed[1:])
                    elif name=='edf':score=(int(passes),-j['deadline'],*caed[1:])
                    elif name=='slack':score=(int(passes),-(j['deadline']-t-work),*caed[1:])
                    else:score=caed
                    values.append((score,jid,c,duration,amount,expected))
        return values
    def start(jid,c,t,duration,amount,expected,forced=False,index=None):
        nonlocal count
        a=dict(job=jid,contact=c.key,start=t,payload_start=t+overhead,end=t+overhead+duration,duration=duration,
               amount=amount,expected_bytes=expected,forced=forced,slot_index=index)
        for resource in _resources(c):
            if resource in busy:raise AssertionError('projected resource collision')
            busy[resource]=a['end']
        jobs[jid]['status']='active';inflight.append(a);actions.append(a)
        if a['end']<=end:events.add(a['end'])
        if not forced:count+=1
    while events:
        t=min(events);events.remove(t)
        if t>end:break
        for a in list(inflight):
            if a['end']>t:continue
            j=jobs[a['job']];amount=min(j['remaining'],a['amount']);j['remaining']=max(0.,j['remaining']-amount);used[j['sat']]-=amount
            if not a.get('initial_inflight'):credits[j['id']]+=min(amount,a['expected_bytes'])
            j['status']='done' if j['remaining']<=TOL else 'queued'
            if j['status']=='done':done.setdefault(j['id'],t)
            for resource in _resources(bykey[a['contact']]):busy.pop(resource,None)
            inflight.remove(a)
        for jid in initial:
            j=jobs[jid]
            if j.get('status')=='unready' and j.get('ready',now)<=t:
                if used[j['sat']]+j['remaining']>caps.get(j['sat'],math.inf)+TOL:j['status']='rejected'
                else:used[j['sat']]+=j['remaining'];j['status']='queued'
            if j.get('status')=='queued' and j['deadline']<=t:
                used[j['sat']]-=j['remaining'];j['status']='expired'
        if t>=end:break
        # Original owner slots bypass ONLY their own named guard. The frozen
        # public plan makes them mutually compatible; ordinary actions cannot
        # cross any live guard, even after a virtual completion.
        for q in sorted((q for q in original_slots if q['start']==t),key=lambda q:(q['start'],str(q['job']),q['contact'])):
            jid=str(q['job']);j=jobs[jid];c=bykey[q['contact']]
            if j.get('status')!='queued' or j.get('available',j.get('ready',now))>t or c.key in blocked or j['remaining']<=TOL:continue
            duration=min(q['duration'],j['remaining']/c.rate_gb_s)
            if duration<=1e-8:continue
            start(jid,c,t,duration,min(j['remaining'],duration*c.rate_gb_s),min(j['remaining'],projected_expected(c,t,duration)),True,q.get('slot_index'))
        if t>=end:break
        while count<MAX_OPPORTUNISTIC:
            choices=candidates(t)
            if not choices:break
            if first_override and t==now:
                jid,key,duration=base_action
                exact=[x for x in choices if x[1]==jid and x[2].key==key and abs(x[3]-duration)<=1e-8]
                if not exact:raise AssertionError('reference first action absent from public projection')
                _,jid,c,_,_,_=exact[0];duration=base_action[2]
                amount=min(jobs[jid]['remaining'],duration*c.rate_gb_s)
                expected=min(amount,max(0.,projected_expected(c,t,duration)));first_override=False
            else:_,jid,c,duration,amount,expected=max(choices,key=lambda x:x[0])
            start(jid,c,t,duration,amount,expected)
    terminal=_terminal(initial,jobs,credits,done)
    return dict(name=name,actions=actions,terminal=terminal,opportunistic_actions=count,hold_until=hold[0] if hold else None)

def choose_rolling_action(jobs,contacts,now,busy,blocked,guarded,info,overhead=10.,rho=0.,*,hard_fixed,
                          live_slots,active_actions,forecast=True,protect_high=True,protect_bytes=True,
                          diagnostic=None,horizon=1800.,storage=None,duration_candidates=(300.,600.,900.),
                          max_chunk_s=900.,step_s=300.,first_boundary_s=300.,interpolation='step'):
    """Compare five bounded future plans and execute only their first action.

    `active_actions.contact` is a contact KEY and planned_end is the originally
    scheduled nominal finish, never a private early-failure time. `storage=None`
    declares unbounded projection buffers; production callers provide caps.
    """
    if not all(math.isfinite(float(x)) for x in (now,overhead,rho,horizon)) or overhead<0 or horizon<=0 or not 0<=rho<1:
        raise ValueError('finite time, positive horizon, nonnegative setup and rho in [0,1) required')
    public_jobs=[copy.deepcopy(j) for j in jobs];raw_contacts=list(contacts);blocked=set(blocked);info=copy.deepcopy(info or {})
    for j in public_jobs:
        j.setdefault('ready',now);j.setdefault('available',j['ready']);j.setdefault('status','queued')
        for field in ('remaining','deadline','priority','ready','available'):
            if not math.isfinite(float(j[field])):raise ValueError('finite public job state required')
        if j['remaining']<0:raise ValueError('nonnegative remaining work required')
        j['id']=str(j['id'])
    if len({j['id'] for j in public_jobs})!=len(public_jobs):raise ValueError('unique public job identities required')
    if storage is not None and any(not math.isfinite(float(v)) or v<0 for v in storage.values()):raise ValueError('finite nonnegative storage caps required')
    raw_bykey={str(c.key):c for c in raw_contacts}
    if len(raw_bykey)!=len(raw_contacts):raise ValueError('unique public contact identities required')
    active_resources=set()
    for active in active_actions:
        if active['contact'] not in raw_bykey:raise ValueError('active contact missing from public geometry')
        active_resources.update(_resources(raw_bykey[active['contact']]))
    if set(busy)!=active_resources:raise ValueError('busy resources require exact public active-action summaries')
    queued=[j for j in public_jobs if j.get('status','queued')=='queued']
    baseline_raw=choose_job_action(queued,raw_contacts,now,busy,blocked,guarded,info,overhead,rho,
        forecast=forecast,hard_fixed=hard_fixed,duration_candidates=duration_candidates,max_chunk_s=max_chunk_s,
        step_s=step_s,first_boundary_s=first_boundary_s,interpolation=interpolation)
    if baseline_raw is None:
        diag=dict(plans_evaluated=0,feasible_plans=0,selected_plan='no_action',reference_plan=None,
                  changed_first_action=False,wait_selected=False,projected_actions=0,guard_rejections={'high':0,'bytes':0})
        if diagnostic is not None:diagnostic.clear();diagnostic.update(diag)
        return dict(action=None,wait_until=None,diagnostic=diag)
    prepared=[]
    for c in raw_contacts:
        prepared.append(_prepare(c,now,info,forecast,step_s=step_s,first_boundary_s=first_boundary_s,
                                 interpolation=interpolation))
    base_action=(str(baseline_raw[0]),str(baseline_raw[1].key),float(baseline_raw[2]))
    # A short requested horizon cannot truncate the reference's real first
    # commitment. Every portfolio member uses this same effective endpoint.
    effective_end=max(now+horizon,now+overhead+base_action[2] if base_action else now+horizon)
    capacity_cache={};plans=[]
    for name in PLAN_NAMES:
        plans.append(_rollout(name,public_jobs,prepared,now,effective_end,guarded,hard_fixed,live_slots,active_actions,blocked,
                              overhead,rho,base_action,storage,capacity_cache,duration_candidates,max_chunk_s))
    reference=plans[0];rt=reference['terminal'];rejections={'high':0,'bytes':0};admitted=[]
    high={j['id'] for j in public_jobs if j['priority']>=8}
    for plan in plans:
        terminal=plan['terminal'];bad_high=False
        if protect_high:
            for jid in high & set(rt['per_job']):
                a=rt['per_job'][jid];b=terminal['per_job'][jid]
                if b['nominal_completed']<a['nominal_completed'] or b['nominal_progress']+TOL<a['nominal_progress'] or b['expected_bytes']+TOL<a['expected_bytes']:
                    bad_high=True;break
        bad_bytes=protect_bytes and terminal['expected_bytes']+TOL<rt['expected_bytes']
        rejections['high']+=int(bad_high);rejections['bytes']+=int(bad_bytes)
        if not bad_high and not bad_bytes:admitted.append(plan)
    if not admitted:raise AssertionError('reference must remain admitted')
    # max keeps the first (baseline) member on exact objective ties.
    selected=max(admitted,key=lambda p:(p['terminal']['completed'],round(p['terminal']['fractional_progress'],12),round(p['terminal']['expected_bytes'],12)))
    def first(plan):
        ordinary=[a for a in plan['actions'] if not a['forced']]
        return min(ordinary,key=lambda a:(a['start'],plan['actions'].index(a))) if ordinary else None
    a=first(selected);action=None;wait=None
    if a is not None:
        if a['start']==now:
            bykey={str(c.key):c for c in raw_contacts};action=(a['job'],bykey[a['contact']],a['duration'])
        else:wait=a['start']
    # A baseline with no immediate action can still have future actions. The
    # returned public wake is bounded; ordinary public events may preempt it.
    chosen=(a['job'],a['contact'],a['duration']) if a and action else None
    changed=not _same_action(chosen,base_action) or wait is not None
    diag=dict(plans_evaluated=len(plans),feasible_plans=len(admitted),selected_plan=selected['name'],reference_plan='baseline',
              changed_first_action=changed,wait_selected=wait is not None,projected_actions=sum(len(p['actions']) for p in plans),guard_rejections=rejections)
    if changed:
        relevant=[c for c in prepared if c.start<effective_end and c.end>now]
        diag['certificate']=dict(real_now=now,requested_horizon=horizon,horizon_end=effective_end,overhead=overhead,rho=rho,forecast=forecast,protect_high=protect_high,protect_bytes=protect_bytes,
            public_state=dict(jobs=public_jobs,contacts=[dict(key=c.key,sat=c.sat,gs=c.gs,start=c.start,end=c.end,rate_gb_s=c.rate_gb_s,
                opened_at_root=c.opened_at_root,curve=list(c.curve) if c.curve is not None else None,denominator=c.denominator) for c in relevant],
                busy=copy.deepcopy(busy),blocked=sorted(blocked),guarded=copy.deepcopy(guarded),hard_fixed=copy.deepcopy(hard_fixed),
                live_slots=copy.deepcopy(live_slots),active_actions=copy.deepcopy(active_actions),info=info,storage=copy.deepcopy(storage)),
            reference=reference,selected=selected,reference_first_action=list(base_action) if base_action else None)
    if diagnostic is not None:diagnostic.clear();diagnostic.update(diag)
    return dict(action=action,wait_until=wait,diagnostic=diag)
