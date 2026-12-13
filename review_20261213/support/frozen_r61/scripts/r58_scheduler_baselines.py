"""R58 public-information deadline rules and finite-slot nominal MILP.

The optimizer is a no-failure public planning benchmark. Optimality, when
reported, applies only to this resource-exclusive finite-slot model.
"""
from __future__ import annotations
import hashlib
import json
import math
import time
from collections import defaultdict
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def queue_order_key(job, nominal_rate, now, ordering="llf"):
    """Chunk-dispatch LLF/critical ratio; estimate excludes setup by protocol."""
    if ordering not in ("llf", "least_laxity", "critical_ratio"):
        raise ValueError("unknown deadline ordering")
    if not math.isfinite(nominal_rate) or nominal_rate < 0:
        raise ValueError("finite nonnegative nominal rate required")
    remaining = float(job["remaining"])
    if not math.isfinite(remaining) or remaining < 0:
        raise ValueError("finite nonnegative remaining work required")
    service = remaining / nominal_rate if nominal_rate else math.inf
    slack = float(job["deadline"]) - now
    score = slack-service if ordering in ("llf", "least_laxity") else (slack/service if service else math.inf)
    return score, job["deadline"], -job["priority"], job["id"]


def _public_signature(tasks, jobs, fixed, contacts, storage, load, quantum, overhead):
    public=dict(tasks=tasks,jobs=jobs,fixed=fixed,storage=storage,load=load,
                quantum=quantum,overhead=overhead,
                contacts=[(c.key,c.sat,c.gs,c.start,c.end,c.rate_gb_s) for c in contacts])
    return hashlib.sha256(json.dumps(public,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _pieces(left, right, intervals):
    pieces=[(left,right)]
    for start,end in sorted(intervals):
        pieces=[part for a,b in pieces for part in ((a,min(b,start)),(max(a,end),b)) if part[0]<part[1]]
    return pieces


def solve_nominal(tasks, jobs, fixed, contacts, storage, load=10.4,
                  quantum=300., overhead=10., time_limit=60., node_limit=10000):
    """Maximize completed jobs, then delivered bytes on a public finite grid.

    Each satellite and ground station may activate at most one job/contact in
    each globally aligned bucket. Fixed operations are subtracted before
    creating candidates. Payload is continuous; setup consumes actual time.
    All supplied jobs remain in the benchmark denominator. Storage must hold
    all supplied same-satellite demand, avoiding admission-policy ambiguity.
    No forecast, actual onset, episode identity or realized label is accepted.
    """
    jobs=list(jobs); contacts=list(contacts)
    if not jobs or len(jobs)>12:
        raise ValueError("reduced benchmark requires 1..12 jobs")
    if quantum<=overhead or overhead<0 or load<=0 or time_limit<=0 or node_limit<0:
        raise ValueError("invalid planning settings")
    byjob={j['id']:j for j in jobs}
    if len(byjob)!=len(jobs): raise ValueError("duplicate job id")
    demand={j['id']:float(j['volume'])*load for j in jobs}
    if any(not math.isfinite(x) or x<=0 for x in demand.values()):
        raise ValueError("finite positive demand required")
    for sat in {j['sat'] for j in jobs}:
        if sum(demand[j['id']] for j in jobs if j['sat']==sat)>storage[sat]+1e-7:
            raise ValueError("reduced nominal benchmark requires ample storage")
    started=time.perf_counter(); candidates=[]
    for job in jobs:
        for c in contacts:
            if c.sat!=job['sat'] or c.rate_gb_s<=0: continue
            left=max(float(job['ready']),c.start); right=min(float(job['deadline']),c.end)
            if left>=right: continue
            occupied=list(fixed.get('sat:'+c.sat,[]))+list(fixed.get('gs:'+c.gs,[]))
            for bucket in range(math.floor(left/quantum), math.ceil(right/quantum)):
                for a,b in _pieces(max(left,bucket*quantum),min(right,(bucket+1)*quantum),occupied):
                    if b-a>overhead:
                        candidates.append(dict(job=job['id'],contact=c.key,sat=c.sat,gs=c.gs,
                            start=a,limit=b,bucket=bucket,rate=c.rate_gb_s,
                            capacity=min(demand[job['id']],(b-a-overhead)*c.rate_gb_s)))
    n=len(jobs); m=len(candidates); width=2*m+n
    # First m variables: activation binaries. Next m: payload fractions. Last n: completion binaries.
    lower=np.zeros(width); upper=np.ones(width); integral=np.zeros(width)
    integral[:m]=1; integral[2*m:]=1
    objective=np.zeros(width); total=sum(demand.values())
    for i,a in enumerate(candidates): objective[m+i]=-demand[a['job']]/(2*total)
    objective[2*m:]=-1.  # total secondary <= 0.5: one completion always dominates
    rows=[]; columns=[]; values=[]; lo=[]; hi=[]
    def row(coefficients, low=-np.inf, high=np.inf):
        k=len(lo)
        for col,value in coefficients: rows.append(k);columns.append(col);values.append(value)
        lo.append(low); hi.append(high)
    resources=defaultdict(list); indices=defaultdict(list)
    for i,a in enumerate(candidates):
        row([(m+i,1),(i,-a['capacity']/demand[a['job']])],high=0)
        indices[a['job']].append(i)
        for resource in ('sat:'+a['sat'],'gs:'+a['gs']): resources[(resource,a['bucket'])].append(i)
    for js in resources.values(): row([(i,1) for i in js],high=1)
    for k,job in enumerate(jobs):
        terms=[(m+i,1) for i in indices[job['id']]]
        row(terms,high=1)
        row(terms+[(2*m+k,-1)],low=0)
    matrix=coo_matrix((values,(rows,columns)),shape=(len(lo),width)).tocsc()
    built=time.perf_counter()
    result=milp(objective,integrality=integral,bounds=Bounds(lower,upper),
                constraints=LinearConstraint(matrix,np.array(lo),np.array(hi)),
                options=dict(time_limit=float(time_limit),node_limit=int(node_limit),mip_rel_gap=0.,presolve=True))
    finished=time.perf_counter()
    solver=dict(status=int(result.status),message=result.message,has_incumbent=result.x is not None,
        mip_gap=getattr(result,'mip_gap',None),mip_dual_bound=getattr(result,'mip_dual_bound',None),
        mip_node_count=getattr(result,'mip_node_count',None),build_seconds=built-started,
        solve_seconds=finished-built,time_limit=time_limit,node_limit=node_limit,
        candidates=m,variables=width,constraints=len(lo),optimal_for_slot_model=result.status==0)
    slots=[]; selected=[]; service={key:0. for key in demand}
    if result.x is not None:
        for i,a in enumerate(candidates):
            payload=float(result.x[m+i])*demand[a['job']]
            if payload<=1e-8: continue
            duration=payload/a['rate']; service[a['job']]+=payload
            slots.append(dict(start=a['start'],end=a['start']+overhead+duration,job=a['job'],
                contact=a['contact'],duration=duration,payload_gb=payload,bucket=a['bucket']))
        selected=[j['id'] for k,j in enumerate(jobs) if result.x[2*m+k]>.5]
    return dict(method='public_nominal_slot_milp',quantum=quantum,overhead=overhead,load=load,
        public_signature=_public_signature(tasks,jobs,fixed,contacts,storage,load,quantum,overhead),
        assumptions=['no_future_service_failure','resource_exclusive_global_buckets','ample_storage',
                     'finite_slot_optimum_is_not_continuous_time_optimum'],
        job_ids=[j['id'] for j in jobs],selected_job_ids=selected,demand_by_job=demand,
        service_by_job=service,slots=sorted(slots,key=lambda a:(a['start'],a['job'],a['contact'])),
        objective=dict(completed_jobs=len(selected),delivered_gb=sum(service.values()),
                       scalar_minimization=float(result.fun) if result.x is not None else None),solver=solver)
