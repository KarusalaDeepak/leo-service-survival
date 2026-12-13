#!/usr/bin/env python3
"""Predeclared R58 paired workload/baseline/service robustness experiment."""
from __future__ import annotations
import argparse, copy, gzip, hashlib, io, json, multiprocessing as mp
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_r53_headroom as reference
from run_r53_scarce_panel import request_outcomes
from run_r52_scheduler_validation import canonical_trace

ROOT=Path(__file__).resolve().parents[1]
ARMS={"original_iso":("original","isotonic"),"remaining_iso":("remaining","isotonic"),
      "weighted_iso":("weighted_remaining","isotonic"),"reserved_iso":("protected_remaining","isotonic"),
      "laxity_iso":("least_laxity","isotonic"),"ratio_iso":("critical_ratio","isotonic"),
      "reserved_edf":("protected_remaining","edf"),"laxity_edf":("least_laxity","edf"),
      "ratio_edf":("critical_ratio","edf")}
CONTRASTS=[("reserved_iso",x) for x in ["original_iso","remaining_iso","weighted_iso","laxity_iso","ratio_iso","reserved_edf"]]
KEYS=["workload","seed","law","rho","arm"]

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,default=lambda x:x.item()).encode()).hexdigest()

def public_workloads(base):
    out={}
    specs=[("anchor",None,False),*[(f"mixed{s}",s,False) for s in range(5801,5805)],("sparse5801",5801,True)]
    for name,seed,sparse in specs:
        tasks=copy.deepcopy(base['tasks']); jobs=copy.deepcopy(base['jobs'])
        contacts=[c for c in base['contacts'] if not sparse or c.key in base['masks']['original']]
        if seed is not None:
            rng=np.random.default_rng(seed)
            tids=sorted(tasks)
            factors=rng.choice([.5,1.,2.],len(tids)); factors=factors/factors.mean()
            for tid,factor in zip(tids,factors):
                for atom in tasks[tid]['atoms']:atom['volume']*=float(factor)
            for job in sorted(jobs,key=lambda j:j['id']):
                job['volume']=sum(a['volume'] for a in tasks[job['task']]['atoms'])
                job['deadline']=job['ready']+float(rng.choice([.5,.75,1.]))*(28080-job['ready'])
                tasks[job['task']]['deadline']=job['deadline']
            sats=sorted({c.sat for c in contacts})
            rates=dict(zip(sats,rng.choice([.5,1.,1.5],len(sats))))
            old=sum((c.end-c.start)*c.rate_gb_s for c in contacts)
            new=sum((c.end-c.start)*c.rate_gb_s*rates[c.sat] for c in contacts)
            contacts=[replace(c,rate_gb_s=float(c.rate_gb_s*rates[c.sat]*old/new)) for c in contacts]
        spec=dict(tasks=tasks,jobs=jobs,fixed=base['fixed'],storage=base['storage'],
                  contacts=[asdict(c) for c in contacts],load=1.3 if sparse else 10.4,
                  workload=name,public_rng_seed=seed)
        spec['public_sha256']=digest(spec)
        out[name]=spec
    return out

def contact_objects(spec,base,ids=None,parsed=False):
    by={c.key:i for c,i in zip(base['contacts'],ids)} if ids is not None else {}
    out=[]
    for raw in spec['contacts']:
        c=reference.q.PublicContact(**raw)
        if ids is not None:
            i=by[c.key]
            c=replace(c,frozen=tuple(base['frozen'][i]),isotonic=tuple(base['curves']['stable_snapshot' if parsed else 'stable_native'][i]))
        out.append(c)
    return out

def hidden_assignment(base,seed,law):
    z=0 if law=='uniform' else 1
    ids=[reference.old.panel.assignment(seed,c,base['weights'],base['residual'])[z] for c in base['contacts']]
    hidden={c.key:c.start+int(base['steps'][i])*300 if base['failed'][i] else float('inf') for c,i in zip(base['contacts'],ids)}
    return ids,hidden

def init(base,workloads,plans):
    global BASE,WORKLOADS,PLANS
    BASE,WORKLOADS,PLANS=base,workloads,plans
    threadpool_limits(1)

def simulate_seed(seed):
    from functools import partial
    import r58_service_scheduler as engine
    from r58_scheduler_baselines import queue_order_key
    import r56_protected_scheduler as old
    from audit_r58_validation import validate_trace
    rows=[];traces=[];precision=[];parity=[];classes=[];identities=[]
    for law in ['uniform','ipcw']:
        ids,hidden=hidden_assignment(BASE,seed,law)
        for name,s in WORKLOADS.items():
            contacts=contact_objects(s,BASE,ids)
            parsed=contact_objects(s,BASE,ids,True)
            context={**s,'contacts':contacts}
            outcomes={}
            for rho in [0.,.25,.5]:
                for arm,(ordering,policy) in ARMS.items():
                    kwargs=dict(load=s['load'],overhead=10,capture_actions=True,ordering=ordering,
                                reservation_plan=PLANS[name] if ordering=='protected_remaining' else None)
                    r=engine.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,hidden,s['storage'],policy,
                                      residual_rate=rho,queue_key=partial(queue_order_key,ordering=ordering) if ordering in ['least_laxity','critical_ratio'] else None,**kwargs)
                    req=request_outcomes(r,context,s['load'])
                    key=dict(workload=name,seed=seed,law=law,rho=rho,arm=arm,load=s['load'])
                    trace=dict(**key,actions=r['actions'],acknowledgements=r['acknowledgements'],requests=req,
                               job_outcomes=r['job_outcomes'],**{k:r[k] for k in ['protection','reservation_slots','reservation_events'] if k in r})
                    audit=validate_trace(trace,context,hidden,overhead=10,residual_rate=rho)
                    high=[tid for tid,t in s['tasks'].items() if t['priority']>=8]
                    offered=sum(a['volume'] for t in s['tasks'].values() for a in t['atoms'])*s['load']
                    high_offered=sum(a['volume'] for tid in high for a in s['tasks'][tid]['atoms'])*s['load']
                    metrics=dict(completed=r['request_count_completed'],goodput=r['goodput'],
                                 delivered_gb=sum(x['delivered_gb'] for x in req.values()),offered_gb=offered,
                                 high_completed=sum(req[t]['completed'] for t in high),
                                 high_delivered_gb=sum(req[t]['delivered_gb'] for t in high),high_offered_gb=high_offered,
                                 high_fraction=sum(req[t]['delivered_gb'] for t in high)/high_offered,
                                 released=len(s['tasks']),ready=len(s['jobs']),storage_rejections=r['storage_rejections'],
                                 chunks=r['chunks'],occupied_seconds=r['occupied_seconds'],
                                 trace_sha256=hashlib.sha256(canonical_trace(r).encode()).hexdigest(),
                                 requests_sha256=digest(req))
                    assert abs(metrics['goodput']-metrics['delivered_gb']/offered)<1e-10
                    rows.append(dict(**key,**metrics));traces.append(trace);outcomes[(rho,arm)]=req
                    for p in range(1,11):
                        tids=[t for t in s['tasks'] if s['tasks'][t]['priority']==p]
                        classes.append(dict(**key,priority=p,released=len(tids),ready=sum(j['task'] in tids for j in s['jobs']),
                                            completed=sum(req[t]['completed'] for t in tids),
                                            delivered_gb=sum(req[t]['delivered_gb'] for t in tids),
                                            offered_gb=sum(a['volume'] for tid in tids for a in s['tasks'][tid]['atoms'])*s['load']))
                    if name=='anchor' and rho==0 and arm in ['original_iso','remaining_iso','weighted_iso','reserved_iso']:
                        other=old.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,hidden,s['storage'],policy,**kwargs)
                        assert canonical_trace(r)==canonical_trace(other)
                        assert digest(req)==digest(request_outcomes(other,context,s['load']))
                        parity.append(dict(**key,exact_trace_and_requests=True))
                    if arm=='reserved_iso' and rho==0:
                        other=engine.simulate(s['tasks'],s['jobs'],s['fixed'],parsed,hidden,s['storage'],policy,residual_rate=0,**kwargs)
                        other_req=request_outcomes(other,context,s['load'])
                        precision.append(dict(**key,changed_trace=canonical_trace(r)!=canonical_trace(other),
                                              changed_requests=digest(req)!=digest(other_req),completed_delta=other['request_count_completed']-r['request_count_completed']))
                for left,right in CONTRASTS:
                    a,b=outcomes[(rho,left)],outcomes[(rho,right)]
                    gains=[tid for tid in a if a[tid]['completed'] and not b[tid]['completed']]
                    losses=[tid for tid in a if b[tid]['completed'] and not a[tid]['completed']]
                    identities.append(dict(workload=name,seed=seed,law=law,rho=rho,left=left,right=right,
                                           gained_ids=json.dumps(gains),lost_ids=json.dumps(losses),
                                           high_gains=sum(s['tasks'][t]['priority']>=8 for t in gains),
                                           high_losses=sum(s['tasks'][t]['priority']>=8 for t in losses)))
    return rows,traces,precision,parity,classes,identities

def inference(runs):
    rng=np.random.default_rng(58058)
    sd=rng.integers(20,size=(20000,20));wd=rng.integers(4,size=(20000,4))
    out=[]
    groups={name:runs[runs.workload.eq(name)] for name in sorted(runs.workload.unique())}
    groups['mixed_all']=runs[runs.workload.str.startswith('mixed')]
    for group,g in groups.items():
        for (law,rho),h in g.groupby(['law','rho']):
            for metric,scale in [('completed',1),('goodput',100),('high_completed',1),('high_fraction',100)]:
                wide=h.pivot(index=['workload','seed'],columns='arm',values=metric)
                for left,right in CONTRASTS:
                    d=((wide[left]-wide[right])*scale).unstack('seed').to_numpy()
                    assert d.shape==(4 if group=='mixed_all' else 1,20)
                    boot=d[wd[:,:,None],sd[:,None,:]].mean(axis=(1,2)) if group=='mixed_all' else d[0,sd].mean(axis=1)
                    lo,hi=np.quantile(boot,[.025,.975])
                    out.append(dict(group=group,law=law,rho=rho,metric=metric,left=left,right=right,difference=d.mean(),lo95=lo,hi95=hi))
    return pd.DataFrame(out)

def run(output,workers,seeds):
    import r58_service_scheduler as engine
    output.mkdir(parents=True,exist_ok=False)
    base=reference.build_context();workloads=public_workloads(base);plans={};certificates={}
    for name,s in workloads.items():
        contacts=contact_objects(s,base)
        plan=engine.build_public_reservation_plan(s['tasks'],s['jobs'],s['fixed'],contacts,s['storage'],load=s['load'])
        plans[name]=plan
        nominal=engine.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,{c.key:float('inf') for c in contacts},s['storage'],
                                'isotonic',s['load'],10,True,'protected_remaining',reservation_plan=plan,residual_rate=0)
        assert all(nominal['job_outcomes'][j]['status']=='done' for j in plan['admitted_job_ids'])
        certificates[name]=dict(plan=plan,actions=nominal['actions'],acknowledgements=nominal['acknowledgements'],job_outcomes=nominal['job_outcomes'])
    (output/'public_inputs.json').write_text(json.dumps(workloads,sort_keys=True,indent=2)+'\n')
    (output/'nominal_certificates.json').write_text(json.dumps(certificates,sort_keys=True,indent=2,default=lambda x:x.item())+'\n')
    collected=[[] for _ in range(5)]
    with (output/'full_traces.jsonl.gz').open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding='utf-8',newline='\n') as handle:
                with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(base,workloads,plans)) as pool:
                    for seed,parts in zip(seeds,pool.imap(simulate_seed,seeds)):
                        rows,traces,prec,parity,classes,identities=parts
                        for store,part in zip(collected,[rows,prec,parity,classes,identities]):store.extend(part)
                        for trace in traces:handle.write(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n')
                        print(f'R58 checked seed {seed}: {len(collected[0])} simulations',flush=True)
    frame=pd.DataFrame(collected[0]).sort_values(KEYS)
    assert len(frame)==len(seeds)*324 and not frame.duplicated(KEYS).any()
    for name,records in zip(['runs','precision','parity','priority_classes','identity_transitions'],[frame,*collected[1:]]):
        (records if isinstance(records,pd.DataFrame) else pd.DataFrame(records)).to_csv(output/f'{name}.csv',index=False,float_format='%.17g')
    if seeds==list(range(80,100)):inference(frame).to_csv(output/'paired_intervals.csv',index=False,float_format='%.17g')
    means=frame.groupby(['workload','law','rho','arm']).mean(numeric_only=True).reset_index()
    means.to_csv(output/'means.csv',index=False,float_format='%.17g')
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'scripts').glob('*r58*.py'))}
    manifest=dict(protocol_sha256=hashlib.sha256((ROOT/'.aid/p04-validation-r58/run.md').read_bytes()).hexdigest(),
                  seeds=seeds,runs=len(frame),laws=['uniform','ipcw'],rho=[0,.25,.5],arms=ARMS,
                  public_inputs_sha256=hashlib.sha256((output/'public_inputs.json').read_bytes()).hexdigest(),
                  source_sha256=files,input_sha256=base['inputs'],physical_validation='independent per trace during execution; standalone audit additionally required')
    (output/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run(a.output,a.workers,[80] if a.smoke else list(range(80,100)))
