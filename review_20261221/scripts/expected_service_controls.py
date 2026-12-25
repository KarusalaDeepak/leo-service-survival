"""Phase1 R59 public expected-service and immediate-completion dispatch.

No simulation outcome, episode identity or future contact forecast is accepted.
Multi-contact deadline completion probability is deliberately not estimated.
"""
from __future__ import annotations
import math
import numpy as np
from r55_priority_scheduler import public_capacity_gb

SURVIVAL_FLOOR=1e-6


def _survival(curve, elapsed, left_limit=False, *, step_s=300., first_boundary_s=300., interpolation='step'):
    if left_limit: elapsed=np.nextafter(float(elapsed),-np.inf)
    if step_s <= 0 or first_boundary_s < 0 or interpolation not in ('step','linear'):
        raise ValueError('invalid survival-grid convention')
    if interpolation == 'linear':
        if first_boundary_s <= 0:
            raise ValueError('continuous interpolation requires a positive first boundary')
        knots=[0.] + [first_boundary_s + step_s*i for i in range(len(curve))]
        values=[1.] + list(map(float,curve))
        return float(np.interp(elapsed,knots,values,left=1.,right=values[-1]))
    if elapsed < first_boundary_s: return 1.
    index=math.floor((elapsed-first_boundary_s)/step_s)
    return float(curve[min(len(curve)-1,index)])


def _conditional(contact, now, info, forecast, policy, *, step_s=300., first_boundary_s=300., interpolation='step', alarm_lag_s=300.):
    if not math.isfinite(alarm_lag_s) or alarm_lag_s < 0:
        raise ValueError('finite nonnegative alarm lag required')
    if not forecast: return lambda when,left=False:1.,dict(conditioning_probability=1.,forecast=False,survival_floor=SURVIVAL_FLOOR,survival_floor_used=False)
    curve=np.asarray(getattr(contact,policy),dtype=float)
    if curve.ndim!=1 or not len(curve) or not np.all(np.isfinite(curve)):
        raise ValueError('finite nonempty one-dimensional survival curve required')
    if np.any(curve<0) or np.any(curve>1) or np.any(np.diff(curve)>1e-12):
        raise ValueError('survival probabilities must be nonincreasing in [0,1]')
    floor_used=bool(np.any(curve<SURVIVAL_FLOOR))
    curve=np.maximum(curve,SURVIVAL_FLOOR)
    options=dict(step_s=step_s,first_boundary_s=first_boundary_s,interpolation=interpolation)
    denominator=_survival(curve,now-contact.start-alarm_lag_s,**options)
    usable=(info.get(contact.key,{}) if info is not None else {}).get('usable_through')
    if usable is not None:
        if not math.isfinite(float(usable)) or not contact.start<=float(usable)<=now:
            raise ValueError('full ACK information must be finite and causal')
        denominator=min(denominator,_survival(curve,float(usable)-contact.start,True,**options))
    def conditional(when,left=False):
        return min(1.,_survival(curve,when-contact.start,left,**options)/denominator)
    return conditional,dict(conditioning_probability=denominator,forecast=True,
                            survival_floor=SURVIVAL_FLOOR,survival_floor_used=floor_used)


def integrate_credit(conditional, curve, denominator, contact_start, left, end, rho,
                     *, step_s=300., first_boundary_s=300., interpolation='step', alarm_lag_s=300.):
    """Exact integral, including residual-service and conditioning breakpoints.

    Linear curves connect (0,1) to every forecast knot continuously. Splitting
    where S crosses the evidence denominator makes min(1,S/D) piecewise linear.
    Alarm delay is physical observation latency, never forecast-grid width.
    """
    knots=[0.] + [first_boundary_s+step_s*i for i in range(len(curve))]
    if interpolation == 'linear':
        values=[1.] + list(curve)
        crossings=[]
        for a,b,sa,sb in zip(knots,knots[1:],values,values[1:]):
            if sb < denominator < sa:
                crossings.append(a+(b-a)*(sa-denominator)/(sa-sb))
        knots += crossings
    edges={left,end}
    for shift in (0.,alarm_lag_s):
        edges.update(contact_start+shift+k for k in knots if left<contact_start+shift+k<end)
    edges=sorted(edges)
    def value(t):
        return (1-rho)*conditional(t)+rho*conditional(t-alarm_lag_s)
    if interpolation == 'step':
        return math.fsum((b-a)*value(a) for a,b in zip(edges,edges[1:]))
    return math.fsum((b-a)*(value(a)+value(b))/2 for a,b in zip(edges,edges[1:]))


def action_statistics(job, contact, now, duration, overhead=10., rho=0., info=None,
                      forecast=True, policy='isotonic', *, step_s=300., first_boundary_s=300., interpolation='step', alarm_lag_s=300.):
    """Exact step-model expected ACK bytes and one-action completion probability.

    Survival is right-continuous P(tau>t); its final value is a constant tail.
    The entire validated survival curve is floored at1e-6 before conditioning;
    numerator and denominator therefore describe the same regularized model.
    Completion probability is for the full mathematical payload; physical
    outcomes retain the frozen engine completion tolerance of1e-7GB.
    """
    if not math.isfinite(rho) or not 0<=rho<1:
        raise ValueError('rho must be finite in [0,1); rho=1 changes ACK information')
    remaining=float(job['remaining']); rate=float(contact.rate_gb_s)
    if not all(math.isfinite(float(v)) for v in (now,duration,overhead,remaining,rate,contact.start,contact.end)):
        raise ValueError('finite action times, demand and rate required')
    if remaining<=0 or rate<=0 or duration<=0 or overhead<0:
        raise ValueError('positive demand/rate/duration and nonnegative setup required')
    if duration>remaining/rate:
        raise ValueError('action nominal payload exceeds remaining work')
    conditional,diag=_conditional(contact,now,info,forecast,policy,step_s=step_s,
                                  first_boundary_s=first_boundary_s,interpolation=interpolation,alarm_lag_s=alarm_lag_s)
    left=now+overhead; end=left+duration
    curve=np.maximum(np.asarray(getattr(contact,policy),float),SURVIVAL_FLOOR) if forecast else (1.,)
    expected=rate*integrate_credit(conditional,curve,diag['conditioning_probability'],contact.start,left,end,rho,
        step_s=step_s,first_boundary_s=first_boundary_s,interpolation=interpolation,alarm_lag_s=alarm_lag_s)
    # Mathematical full-payload probability, not the engine's1e-7GB
    # numerical-completion convention. Division matches candidate generation
    # and avoids multiplying an exactly capped duration back through rounding.
    probability=conditional(end,True) if duration>=remaining/rate else 0.
    return dict(expected_bytes=min(remaining,max(0.,expected)),immediate_completion_probability=probability,
                nominal_occupied_seconds=overhead+duration,planned_finish=end,**diag)


def choose_job_action(queued, contacts, now, busy, blocked, fixed, info, overhead=10.,rho=0.,
                      *, forecast=True,completion_term=True,deadline_screen=True,
                      hard_fixed=None,policy='isotonic',diagnostic=None,
                      duration_candidates=(300.,600.,900.),max_chunk_s=900.,
                      step_s=300.,first_boundary_s=300.,interpolation='step',alarm_lag_s=300.):
    """Select one feasible public (job ID, contact object, payload duration).

    `fixed` includes live reservation guards. `hard_fixed` must separately be
    the irrevocable fixed intervals when guards are present. Capacity relaxes
    setup, station contention, active transmissions and conditional reservations.
    Optional diagnostics contains public candidate scores and selection only.
    """
    if not all(math.isfinite(float(v)) for v in (now,overhead,rho)) or overhead<0 or not 0<=rho<1:
        raise ValueError('finite time/setup and rho in [0,1) required')
    contacts=list(contacts); blocked=set(blocked)
    hard_fixed=fixed if hard_fixed is None else hard_fixed
    bysat={}
    for c in contacts:
        if not all(math.isfinite(float(v)) for v in (c.start,c.end,c.rate_gb_s)) or c.rate_gb_s<=0 or c.end<=c.start:
            raise ValueError('finite positive contact interval and rate required')
        bysat.setdefault(c.sat,[]).append(c)
    cache={}; candidates=[]
    for j in queued:
        if not all(math.isfinite(float(j[k])) for k in ('remaining','deadline','priority')) or j['remaining']<0:
            raise ValueError('finite nonnegative work and finite deadline/priority required')
        if j.get('status','queued')!='queued' or j.get('available',j.get('ready',now))>now or not now<j['deadline']:
            continue
        if float(j['remaining'])<=1e-8: continue
        capacity_key=(j['sat'],j['deadline'])
        if capacity_key not in cache:
            cache[capacity_key]=public_capacity_gb(bysat.get(j['sat'],[]),now,j['deadline'],
                                                hard_fixed.get('sat:'+j['sat'],()),blocked)
        capacity=cache[capacity_key]
        passes=float(j['remaining'])<=capacity+1e-7
        for c in bysat.get(j['sat'],[]):
            if c.key in blocked or not c.start<=now<c.end: continue
            resources=('sat:'+c.sat,'gs:'+c.gs)
            if any(key in busy for key in resources): continue
            limit=min(c.end,j['deadline'])
            for key in resources:
                for start,end in fixed.get(key,()):
                    if start<=now<end: limit=now
                    elif now<start<limit: limit=start
            maximum=min(max_chunk_s,limit-now-overhead,j['remaining']/c.rate_gb_s)
            if maximum<=1e-8: continue
            for duration in sorted({min(d,maximum) for d in duration_candidates}):
                stats=action_statistics(j,c,now,duration,overhead,rho,info,forecast,policy,
                    step_s=step_s,first_boundary_s=first_boundary_s,interpolation=interpolation,alarm_lag_s=alarm_lag_s)
                occupied=stats['nominal_occupied_seconds']; expected=stats['expected_bytes']
                completion=stats['immediate_completion_probability']/occupied if completion_term else 0.
                score=(int(passes) if deadline_screen else 0,completion,
                       expected/(j['remaining']*occupied),expected/occupied,
                       -stats['planned_finish'],-j['deadline'],j['priority'],str(j['id']),str(c.key))
                record=dict(job_id=j['id'],contact_key=c.key,payload_duration=duration,
                    passes_necessary_nominal_capacity_condition=passes,nominal_capacity_upper_bound_gb=capacity,
                    score=list(score),**stats)
                candidates.append((score,j['id'],c,duration,record))
    if diagnostic is not None:
        diagnostic.clear(); diagnostic.update(candidate_count=len(candidates),candidates=[x[4] for x in candidates],
            selected=None,forecast=forecast,completion_term=completion_term,deadline_screen=deadline_screen)
    if not candidates: return None
    _,identity,contact,duration,record=max(candidates,key=lambda x:x[0])
    if diagnostic is not None: diagnostic['selected']=record
    return identity,contact,duration
