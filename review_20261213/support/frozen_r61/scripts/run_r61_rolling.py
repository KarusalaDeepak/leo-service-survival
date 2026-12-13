"""Frozen R61 rolling-horizon experiment, with explicit focal-only ablations."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,io,json,multiprocessing as mp,time
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_r59_phase1 as previous
import r58_service_scheduler as control
import r60_reservation_scheduler as legacy
import r61_rolling_scheduler as scheduler
from run_r53_scarce_panel import request_outcomes
from run_r52_scheduler_validation import canonical_trace
from audit_r61_validation import validate_trace

ROOT=Path(__file__).resolve().parents[1]
SEEDS=list(range(124,136));KEYS=['workload','seed','law','rho','arm']
FULL_ARMS=['r60','static','rolling','rolling_no_forecast']
ABLATIONS={'rolling_short':dict(planning_horizon=300.),
           'rolling_no_high_guard':dict(protect_high=False),
           'rolling_no_byte_guard':dict(protect_bytes=False)}
ARMS=[*FULL_ARMS,*ABLATIONS]
CONTRASTS=[('rolling',a) for a in ARMS if a!='rolling']
ACCOUNTING=['nominal_reserved_pair_seconds','live_reserved_pair_seconds','completed_release_pair_seconds',
            'observed_block_release_pair_seconds','causally_released_pair_seconds','actual_reserved_occupied_pair_seconds',
            'actual_reserved_setup_pair_seconds','retained_idle_pair_seconds','retained_idle_after_observed_block_pair_seconds',
            'reclaimed_reused_satellite_seconds','reclaimed_reused_ground_station_seconds','reservation_slots',
            'observed_block_released_slots','forced_slots_executed','retained_idle_resource_seconds','reclaimed_reused_resource_seconds']

def focal(s,law,rho):return s['load']==10.4 and law=='ipcw' and rho==0.

def digest(value):return previous.digest(value)

# Same local R59 generator mechanics, fresh workload seeds fixed before outcomes.
def public_workloads(base):
    out={}
    for seed in range(6101,6105):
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
    global BASE,SPECS,PLANS,HIDDEN_CACHE
    BASE,SPECS,PLANS=base,specs,plans
    HIDDEN_CACHE={};threadpool_limits(1)

def simulate_case(task):
    seed,law,name,rho=task
    rows=[];traces=[];classes=[];transitions=[];precision=[];runtime=[]
    if (seed,law) not in HIDDEN_CACHE:HIDDEN_CACHE[seed,law]=previous.old.hidden_assignment(BASE,seed,law)
    ids,hidden=HIDDEN_CACHE[seed,law];s=SPECS[name]
    contacts=previous.old.contact_objects(s,BASE,ids);context={**s,'contacts':contacts};plan=PLANS[name];outcomes={}
    for arm in FULL_ARMS+(list(ABLATIONS) if focal(s,law,rho) else []):
        started=time.perf_counter();common=dict(load=s['load'],overhead=10,capture_actions=True,residual_rate=rho)
        if arm in ['r60','static']:
            result=legacy.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,hidden,s['storage'],'isotonic',
                reservation_plan=plan,reclaim='observed' if arm=='r60' else 'none',**common)
        else:
            result=scheduler.simulate(s['tasks'],s['jobs'],s['fixed'],contacts,hidden,s['storage'],'isotonic',
                reservation_plan=plan,reclaim='observed',planner='rolling',forecast=arm!='rolling_no_forecast',
                **ABLATIONS.get(arm,{}),**common)
        elapsed=time.perf_counter()-started;key=dict(workload=name,seed=seed,law=law,rho=rho,arm=arm,load=s['load'])
        req=request_outcomes(result,context,s['load'])
        trace=dict(**key,actions=result['actions'],acknowledgements=result['acknowledgements'],requests=req,job_outcomes=result['job_outcomes'],
            **{k:result[k] for k in ['protection','reservation_slots','reservation_events','phase1','phase2','phase3','reservation_releases','planning_certificates'] if k in result})
        checked=validate_trace(trace,context,hidden,overhead=10,residual_rate=rho)
        accounting={k:checked[k] for k in ACCOUNTING}
        times=previous.completions(trace,s);byjob={j['id']:j for j in s['jobs']};assert len(times)==result['request_count_completed']
        high=[t for t in s['tasks'] if s['tasks'][t]['priority']>=8]
        offered=sum(a['volume'] for t in s['tasks'].values() for a in t['atoms'])*s['load']
        high_offered=sum(a['volume'] for t in high for a in s['tasks'][t]['atoms'])*s['load'];horizon=max(j['deadline'] for j in s['jobs'])
        metrics=dict(completed=result['request_count_completed'],goodput=result['goodput'],delivered_gb=sum(x['delivered_gb'] for x in req.values()),
            high_completed=sum(req[t]['completed'] for t in high),high_delivered_gb=sum(req[t]['delivered_gb'] for t in high),
            high_offered_gb=high_offered,high_fraction=sum(req[t]['delivered_gb'] for t in high)/high_offered,offered_gb=offered,
            released=len(s['tasks']),ready=len(s['jobs']),ready_misses=len(s['jobs'])-len(times),released_misses=len(s['tasks'])-len(times),
            occupied_seconds=result['occupied_seconds'],satellite_utilization=result['occupied_seconds']/(len(s['storage'])*horizon),
            ground_utilization=result['occupied_seconds']/(len({c.gs for c in contacts})*horizon),
            completion_delay_seconds=float(np.mean([t-byjob[j]['ready'] for j,t in times.items()])) if times else float('nan'),
            completion_delay_count=len(times),chunks=result['chunks'],storage_rejections=result['storage_rejections'],
            trace_sha256=hashlib.sha256(canonical_trace(result).encode()).hexdigest(),requests_sha256=digest(req),**accounting,
            **{'planning_'+k:result.get('phase3',{}).get(k,0) for k in ['decisions','plans_evaluated','changed_first_actions','deliberate_waits','reference_first_actions','guard_rejections_high','guard_rejections_bytes','no_action_states','projected_actions_total','projected_actions_max']},
            planning_saved_certificates=len(result.get('planning_certificates',[])))
        rows.append({**key,**metrics});traces.append(trace);outcomes[arm]=req;runtime.append(dict(**key,wall_seconds=elapsed))
        for p in range(1,11):
            tids=[t for t in s['tasks'] if s['tasks'][t]['priority']==p]
            classes.append(dict(**key,priority=p,released=len(tids),ready=sum(j['task'] in tids for j in s['jobs']),
                completed=sum(req[t]['completed'] for t in tids),delivered_gb=sum(req[t]['delivered_gb'] for t in tids),
                offered_gb=sum(a['volume'] for t in tids for a in s['tasks'][t]['atoms'])*s['load']))
        if arm=='rolling' and rho==0:
            parsed=previous.old.contact_objects(s,BASE,ids,True)
            other=scheduler.simulate(s['tasks'],s['jobs'],s['fixed'],parsed,hidden,s['storage'],'isotonic',reservation_plan=plan,reclaim='observed',planner='rolling',**common)
            other_req=request_outcomes(other,context,s['load'])
            precision.append(dict(**key,changed_trace=canonical_trace(result)!=canonical_trace(other),changed_requests=digest(req)!=digest(other_req),
                completed_delta=other['request_count_completed']-result['request_count_completed'],delivered_gb_delta=sum(v['delivered_gb'] for v in other_req.values())-metrics['delivered_gb']))
    for left,right in CONTRASTS:
        if left not in outcomes or right not in outcomes:continue
        x,y=outcomes[left],outcomes[right];gain=[t for t in x if x[t]['completed'] and not y[t]['completed']];loss=[t for t in x if y[t]['completed'] and not x[t]['completed']]
        transitions.append(dict(workload=name,load=s['load'],seed=seed,law=law,rho=rho,left=left,right=right,gained_ids=json.dumps(gain),lost_ids=json.dumps(loss),
            high_gains=sum(s['tasks'][t]['priority']>=8 for t in gain),high_losses=sum(s['tasks'][t]['priority']>=8 for t in loss)))
    print(f'R61 seed {seed} checked {law} {name} rho{rho}: {len(rows)} runs',flush=True)
    return rows,traces,classes,transitions,precision,runtime

def interval_family(left,right,metric):
    if left=='rolling' and right in ['r60','rolling_no_forecast'] and metric in ['completed','high_completed','goodput','high_fraction']:
        return 4
    return 0

def inference(frame):
    rng=np.random.default_rng(61061);sd=rng.integers(12,size=(20000,12));wd=rng.integers(4,size=(20000,4));rows=[]
    for (load,law,rho),group in frame.groupby(['load','law','rho']):
        available=set(group.arm)
        for metric,scale in [('completed',1),('high_completed',1),('goodput',100),('high_fraction',100),('retained_idle_pair_seconds',1)]:
            pivot=group.pivot(index=['workload','seed'],columns='arm',values=metric)
            for left,right in CONTRASTS:
                if left not in available or right not in available:continue
                d=((pivot[left]-pivot[right])*scale).unstack('seed').to_numpy();assert d.shape==(4,12) and np.isfinite(d).all()
                boot=d[wd[:,:,None],sd[:,None,:]].mean(axis=(1,2));lo,hi=np.quantile(boot,[.025,.975]);family=interval_family(left,right,metric)
                blo,bhi=np.quantile(boot,[.05/(2*family),1-.05/(2*family)]) if family else (np.nan,np.nan)
                rows.append(dict(load=load,law=law,rho=rho,metric=metric,left=left,right=right,difference=d.mean(),lo95=lo,hi95=hi,
                                 family_size=family,family_lo95=blo,family_hi95=bhi))
    return pd.DataFrame(rows)

def run(output,workers,seeds):
    output.mkdir(parents=True,exist_ok=False)
    source_names=['run_r61_rolling.py','r61_rolling_scheduler.py','r61_rolling_planner.py','audit_r61_validation.py',
                  'r59_expected_delivery.py','r60_reservation_scheduler.py','analyze_r60_reservations.py']
    executed_sources={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest() for name in source_names}
    (output/'executed_source_hashes.json').write_text(json.dumps(executed_sources,sort_keys=True,indent=2)+'\n')
    base=previous.old.reference.build_context();specs=public_workloads(base);plans={};certificates={}
    for name,s in specs.items():
        cs=previous.old.contact_objects(s,base)
        plan=control.build_public_reservation_plan(s['tasks'],s['jobs'],s['fixed'],cs,s['storage'],load=s['load']);plans[name]=plan
        nominal=control.simulate(s['tasks'],s['jobs'],s['fixed'],cs,{c.key:float('inf') for c in cs},s['storage'],'isotonic',load=s['load'],overhead=10,capture_actions=True,ordering='protected_remaining',reservation_plan=plan)
        assert all(nominal['job_outcomes'][j]['status']=='done' for j in plan['admitted_job_ids'])
        certificates[name]=dict(plan=plan,actions=nominal['actions'],acknowledgements=nominal['acknowledgements'],job_outcomes=nominal['job_outcomes'])
    def write(name,value):(output/name).write_text(json.dumps(value,sort_keys=True,indent=2,default=lambda x:x.item(),allow_nan=False)+'\n')
    write('public_inputs.json',specs);write('nominal_certificates.json',certificates);stores=[[] for _ in range(5)]
    with (output/'full_traces.jsonl.gz').open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding='utf-8') as f:
                with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(base,specs,plans)) as pool:
                    tasks=[(seed,law,name,rho) for seed in seeds for law in ["uniform","ipcw"] for name in specs for rho in [0.,.5]]
                    for parts in pool.imap(simulate_case,tasks):
                        rows,traces,classes,transitions,precision,runtime=parts
                        for store,part in zip(stores,[rows,classes,transitions,precision,runtime]):store.extend(part)
                        for trace in traces:f.write(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n')
                        print(f'R61 total validated {len(stores[0])}runs',flush=True)
    frame=pd.DataFrame(stores[0]).sort_values(KEYS);assert len(frame)==len(seeds)*140
    for name,records in zip(['runs','priority_classes','identity_transitions','precision','runtime_observations'],stores):
        (frame if name=='runs' else pd.DataFrame(records)).to_csv(output/(name+'.csv'),index=False,float_format='%.17g')
    frame.groupby(['workload','load','law','rho','arm']).mean(numeric_only=True).reset_index().to_csv(output/'means.csv',index=False,float_format='%.17g')
    if seeds==SEEDS:inference(frame).to_csv(output/'paired_intervals.csv',index=False,float_format='%.17g')
    write('manifest.json',dict(runs=len(frame),seeds=seeds,arms=ARMS,full_panel_arms=FULL_ARMS,focal_only_arms=list(ABLATIONS),inputs=base['inputs'],
        protocol_sha256=hashlib.sha256((ROOT/'docs/r61_rolling_protocol.md').read_bytes()).hexdigest(),source_sha256=executed_sources,
        source_inventory_timing='captured before simulation; later postprocessing changes are separately recorded',
        nondeterministic_files=['runtime_observations.csv'],scope='bounded public nominal rolling planning; projected constraints not actual guarantees; same208 measured episodes'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.output,a.workers,[124] if a.smoke else SEEDS)
