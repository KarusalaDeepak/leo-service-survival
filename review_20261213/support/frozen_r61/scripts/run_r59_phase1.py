"""Frozen Phase1 R59 paired study; no outcome-dependent method selection."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,io,json,multiprocessing as mp,time
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_r58_validation as old
from run_r53_scarce_panel import request_outcomes
from run_r52_scheduler_validation import canonical_trace
from audit_r58_validation import validate_trace
import r58_service_scheduler as control
import r59_phase1_scheduler as phase1

ROOT=Path(__file__).resolve().parents[1]
CONTROLS={'original':('original','isotonic'),'remaining':('remaining','isotonic'),
          'weighted':('weighted_remaining','isotonic'),'reserved_iso':('protected_remaining','isotonic'),
          'reserved_edf':('protected_remaining','edf')}
NEW={'caed':{},'caed_unreserved':dict(reserve=False),'caed_no_forecast':dict(forecast=False),
     'caed_no_capacity':dict(deadline_screen=False),'caed_no_completion':dict(completion_term=False)}
ARMS=[*CONTROLS,*NEW]
CONTRASTS=[('caed',a) for a in ARMS if a!='caed']
SEEDS=list(range(100,112));KEYS=['workload','seed','law','rho','arm']

def digest(value):return old.digest(value)

def public_workloads(base):
    out={}
    for seed in range(5901,5905):
        rng=np.random.default_rng(seed);tasks=copy.deepcopy(base['tasks']);jobs=copy.deepcopy(base['jobs'])
        factors=rng.choice([.5,1.,2.],len(tasks));factors=factors/factors.mean()
        for tid,factor in zip(sorted(tasks),factors):
            for atom in tasks[tid]['atoms']:atom['volume']*=float(factor)
        for j in sorted(jobs,key=lambda j:j['id']):
            j['volume']=sum(a['volume'] for a in tasks[j['task']]['atoms'])
            j['deadline']=j['ready']+float(rng.choice([.5,.75,1.]))*(28080-j['ready'])
            tasks[j['task']]['deadline']=j['deadline']
        contacts=base['contacts'];sats=sorted({c.sat for c in contacts});rates=dict(zip(sats,rng.choice([.5,1.,1.5],len(sats))))
        gross=sum((c.end-c.start)*c.rate_gb_s for c in contacts)
        altered=sum((c.end-c.start)*c.rate_gb_s*rates[c.sat] for c in contacts)
        contacts=[replace(c,rate_gb_s=float(c.rate_gb_s*rates[c.sat]*gross/altered)) for c in contacts]
        for load in [5.2,10.4]:
            name=f'mixed{seed}_load{load}'
            s=dict(workload=name,public_rng_seed=seed,tasks=tasks,jobs=jobs,fixed=base['fixed'],storage=base['storage'],
                   contacts=[asdict(c) for c in contacts],load=load)
            s['public_sha256']=digest(s);out[name]=s
    return out

def init(base,specs,plans):
    global BASE,SPECS,PLANS
    BASE,SPECS,PLANS=base,specs,plans
    threadpool_limits(1)

def completions(trace,spec):
    from collections import defaultdict,deque
    pending=defaultdict(deque);received=defaultdict(float);done={}
    byjob={j['id']:j for j in spec['jobs']}
    for t,j,c,d in trace['actions']:pending[c].append(j)
    for ack in trace['acknowledgements']:
        j=pending[ack['contact']].popleft();received[j]+=ack['acknowledged_bytes']
        if byjob[j]['volume']*spec['load']-received[j]<=1e-7:done.setdefault(j,ack['time'])
    return done

def simulate_seed(seed):
    rows=[];traces=[];classes=[];transitions=[];precision=[];runtime=[];examples=[]
    for law in ['uniform','ipcw']:
        ids,hidden=old.hidden_assignment(BASE,seed,law)
        for name,s in SPECS.items():
            contacts=old.contact_objects(s,BASE,ids);context={**s,'contacts':contacts};plan=PLANS[name]
            outcomes={}
            for rho in [0.,.5]:
                for arm in ARMS:
                    started=time.perf_counter()
                    common=dict(load=s['load'],overhead=10,capture_actions=True,residual_rate=rho)
                    if arm in CONTROLS:
                        ordering,policy=CONTROLS[arm]
                        result=control.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,hidden,s['storage'],policy,
                            ordering=ordering,reservation_plan=plan if ordering=='protected_remaining' else None,**common)
                    else:
                        capture=(seed==100 and law=='ipcw' and s['public_rng_seed']==5901 and s['load']==10.4 and rho==0 and arm in ['caed','caed_no_forecast'])
                        result=phase1.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,hidden,s['storage'],'isotonic',
                            reservation_plan=plan,capture_decisions=capture,**NEW[arm],**common)
                    elapsed=time.perf_counter()-started
                    key=dict(workload=name,seed=seed,law=law,rho=rho,arm=arm,load=s['load'])
                    req=request_outcomes(result,context,s['load'])
                    trace=dict(**key,actions=result['actions'],acknowledgements=result['acknowledgements'],requests=req,
                        job_outcomes=result['job_outcomes'],**{k:result[k] for k in ['protection','reservation_slots','reservation_events','phase1'] if k in result})
                    independent=validate_trace(trace,context,hidden,overhead=10,residual_rate=rho)
                    times=completions(trace,s);byjob={j['id']:j for j in s['jobs']}
                    assert len(times)==result['request_count_completed']
                    high=[t for t in s['tasks'] if s['tasks'][t]['priority']>=8]
                    offered=sum(a['volume'] for t in s['tasks'].values() for a in t['atoms'])*s['load']
                    high_offered=sum(a['volume'] for t in high for a in s['tasks'][t]['atoms'])*s['load']
                    horizon=max(j['deadline'] for j in s['jobs'])
                    metrics=dict(completed=result['request_count_completed'],goodput=result['goodput'],delivered_gb=sum(x['delivered_gb'] for x in req.values()),
                        high_completed=sum(req[t]['completed'] for t in high),high_delivered_gb=sum(req[t]['delivered_gb'] for t in high),
                        high_offered_gb=high_offered,high_fraction=sum(req[t]['delivered_gb'] for t in high)/high_offered,offered_gb=offered,
                        released=len(s['tasks']),ready=len(s['jobs']),ready_misses=len(s['jobs'])-len(times),released_misses=len(s['tasks'])-len(times),
                        occupied_seconds=result['occupied_seconds'],satellite_utilization=result['occupied_seconds']/(len(s['storage'])*horizon),
                        ground_utilization=result['occupied_seconds']/(len({c.gs for c in contacts})*horizon),
                        completion_delay_seconds=float(np.mean([t-byjob[j]['ready'] for j,t in times.items()])) if times else float('nan'),
                        completion_delay_count=len(times),chunks=result['chunks'],storage_rejections=result['storage_rejections'],
                        trace_sha256=hashlib.sha256(canonical_trace(result).encode()).hexdigest(),requests_sha256=digest(req))
                    rows.append({**key,**metrics});traces.append(trace);outcomes[arm]=req
                    runtime.append(dict(**key,wall_seconds=elapsed))
                    if result.get('decisions'):examples.append(dict(**key,decisions=result['decisions']))
                    for p in range(1,11):
                        tids=[t for t in s['tasks'] if s['tasks'][t]['priority']==p]
                        classes.append(dict(**key,priority=p,released=len(tids),ready=sum(j['task'] in tids for j in s['jobs']),
                            completed=sum(req[t]['completed'] for t in tids),delivered_gb=sum(req[t]['delivered_gb'] for t in tids),
                            offered_gb=sum(a['volume'] for t in tids for a in s['tasks'][t]['atoms'])*s['load']))
                    if arm=='caed' and rho==0:
                        parsed=old.contact_objects(s,BASE,ids,True)
                        other=phase1.simulate(s['tasks'],s['jobs'],s['fixed'],parsed,hidden,s['storage'],'isotonic',reservation_plan=plan,**common)
                        other_req=request_outcomes(other,context,s['load'])
                        precision.append(dict(**key,changed_trace=canonical_trace(result)!=canonical_trace(other),changed_requests=digest(req)!=digest(other_req),
                            completed_delta=other['request_count_completed']-result['request_count_completed'],
                            delivered_gb_delta=sum(v['delivered_gb'] for v in other_req.values())-metrics['delivered_gb']))
                for left,right in CONTRASTS:
                    x,y=outcomes[left],outcomes[right]
                    gain=[t for t in x if x[t]['completed'] and not y[t]['completed']]
                    loss=[t for t in x if y[t]['completed'] and not x[t]['completed']]
                    transitions.append(dict(workload=name,load=s['load'],seed=seed,law=law,rho=rho,left=left,right=right,
                        gained_ids=json.dumps(gain),lost_ids=json.dumps(loss),high_gains=sum(s['tasks'][t]['priority']>=8 for t in gain),high_losses=sum(s['tasks'][t]['priority']>=8 for t in loss)))
            print(f"R59 seed {seed} checked {law} {name}; {len(rows)} policy runs",flush=True)
    return rows,traces,classes,transitions,precision,runtime,examples

def inference(frame):
    rng=np.random.default_rng(59059);sd=rng.integers(12,size=(20000,12));wd=rng.integers(4,size=(20000,4));rows=[]
    for (load,law,rho),group in frame.groupby(['load','law','rho']):
        for metric,scale in [('completed',1),('high_completed',1),('goodput',100),('high_fraction',100)]:
            pivot=group.pivot(index=['workload','seed'],columns='arm',values=metric)
            for left,right in CONTRASTS:
                d=((pivot[left]-pivot[right])*scale).unstack('seed').to_numpy();assert d.shape==(4,12)
                boot=d[wd[:,:,None],sd[:,None,:]].mean(axis=(1,2));lo,hi=np.quantile(boot,[.025,.975])
                blo,bhi=np.quantile(boot,[.05/6,1-.05/6])
                rows.append(dict(load=load,law=law,rho=rho,metric=metric,left=left,right=right,difference=d.mean(),lo95=lo,hi95=hi,
                    family_lo95=blo if right=='caed_no_forecast' and metric!='high_fraction' else np.nan,
                    family_hi95=bhi if right=='caed_no_forecast' and metric!='high_fraction' else np.nan))
    return pd.DataFrame(rows)

def run(output,workers,seeds):
    output.mkdir(parents=True,exist_ok=False);base=old.reference.build_context();specs=public_workloads(base);plans={};certificates={}
    for name,s in specs.items():
        cs=old.contact_objects(s,base)
        plan=control.build_public_reservation_plan(s['tasks'],s['jobs'],s['fixed'],cs,s['storage'],load=s['load']);plans[name]=plan
        nominal=control.simulate(s['tasks'],s['jobs'],s['fixed'],cs,{c.key:float('inf') for c in cs},s['storage'],'isotonic',
            load=s['load'],overhead=10,capture_actions=True,ordering='protected_remaining',reservation_plan=plan)
        assert all(nominal['job_outcomes'][j]['status']=='done' for j in plan['admitted_job_ids'])
        certificates[name]=dict(plan=plan,actions=nominal['actions'],acknowledgements=nominal['acknowledgements'],job_outcomes=nominal['job_outcomes'])
    write=lambda name,value:(output/name).write_text(json.dumps(value,sort_keys=True,indent=2,default=lambda x:x.item(),allow_nan=False)+'\n')
    write('public_inputs.json',specs);write('nominal_certificates.json',certificates)
    stores=[[] for _ in range(6)]
    with (output/'full_traces.jsonl.gz').open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding='utf-8') as f:
                with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(base,specs,plans)) as pool:
                    for seed,parts in zip(seeds,pool.imap(simulate_seed,seeds)):
                        rows,traces,classes,transitions,precision,runtime,examples=parts
                        for store,part in zip(stores,[rows,classes,transitions,precision,runtime,examples]):store.extend(part)
                        for trace in traces:f.write(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n')
                        print(f'R59 validated seed {seed}: {len(stores[0])} policy runs',flush=True)
    frame=pd.DataFrame(stores[0]).sort_values(KEYS);assert len(frame)==len(seeds)*320
    for name,records in zip(['runs','priority_classes','identity_transitions','precision','runtime_observations'],stores[:5]):
        (frame if name=='runs' else pd.DataFrame(records)).to_csv(output/(name+'.csv'),index=False,float_format='%.17g')
    write('decision_examples.json',stores[5])
    frame.groupby(['workload','load','law','rho','arm']).mean(numeric_only=True).reset_index().to_csv(output/'means.csv',index=False,float_format='%.17g')
    if seeds==SEEDS:inference(frame).to_csv(output/'paired_intervals.csv',index=False,float_format='%.17g')
    write('manifest.json',dict(runs=len(frame),seeds=seeds,protocol_sha256=hashlib.sha256((ROOT/'docs/r59_phase1_protocol.md').read_bytes()).hexdigest(),
        arms=ARMS,inputs=base['inputs'],source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'scripts').glob('*r59*.py'))},
        nondeterministic_files=['runtime_observations.csv'],rho_scope='matched declared model, not learned EO throughput or mismatch validation'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run(a.output,a.workers,[100] if a.smoke else SEEDS)
