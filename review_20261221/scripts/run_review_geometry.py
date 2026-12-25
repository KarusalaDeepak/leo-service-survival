"""Declared orbital-contact experiment using the recovered R61 controller.

The Internet-service assignment and hypothetical radio budget are controlled
overlays. They do not create EO RF measurements or independent mission trials.
"""
from review_common import ROOT, FROZEN, dump, sha, prediction_pool
from pathlib import Path
from dataclasses import replace
from datetime import datetime, timezone
from collections import defaultdict
import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import time
import numpy as np
import pandas as pd
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # Optional performance cap; no effect on simulator semantics.
    def threadpool_limits(_):
        return None
import review_scheduler as engine
import run_r38_queue as q
from r58_service_scheduler import build_public_reservation_plan
from r58_scheduler_baselines import solve_nominal

OUT=ROOT/'results/reviewer_experiments_2026-12-13/geometry'
SITES={'fairbanks':(64.8378,-147.7164),'kiruna':(67.8558,20.2253),
       'hyderabad':(17.385,78.4867),'canberra':(-35.2809,149.1300),
       'svalbard':(78.2298,15.4078),'punta_arenas':(-53.1638,-70.9171),
       'hawaii':(19.7297,-155.09),'hartebeesthoek':(-25.8897,27.6854)}
ARMS=['geometry_edf','link_edf','link_priority','caed','rolling_nominal',
      'rolling_recent','rolling_isotonic','rolling_milp']
CONFIGS=[dict(name='anchor',fleet=20,stations=4,mask=10,load=.5,deadline_hours=6,buffer=2.,priority='uniform'),
         dict(name='fleet10',fleet=10),dict(name='fleet40',fleet=40),
         dict(name='stations2',stations=2),dict(name='stations8',stations=8),
         dict(name='mask20',mask=20),dict(name='load1',load=1.),
         dict(name='tight_deadlines',deadline_hours=2),dict(name='tight_buffer',buffer=.5),
         dict(name='priority_skew',priority='skew')]
CONFIGS=[{**CONFIGS[0],**c} for c in CONFIGS]

def geometries():
    from skyfield.api import EarthSatellite,load,wgs84
    spec=importlib.util.spec_from_file_location('geometry_source',ROOT/'src/leo_service_survival/eo_geometry_extension.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tle=ROOT/'data/external/celestrak_geometry_extension/active.tle'
    entries=module.read_tle(tle,40);ts=load.timescale(builtin=True)
    epoch=ts.from_datetime(datetime(2026,11,5,tzinfo=timezone.utc))
    seconds=np.arange(0,86401,10.);times=epoch+seconds/86400
    rows=[];convergence=[]
    for rank,(name,a,b) in enumerate(entries):
        sat=EarthSatellite(a,b,name,ts);sid=str(int(a[2:7]))
        for site,(lat,lon) in SITES.items():
            relative=sat-wgs84.latlon(lat,lon)
            elevations=relative.at(times).altaz()[0].degrees
            for mask in [10,20]:
                spans=module.mask_windows(seconds,elevations,mask)
                if rank<2 and site in list(SITES)[:2]:
                    fine_s=np.arange(0,86401,2.);fine_el=relative.at(epoch+fine_s/86400).altaz()[0].degrees
                    fine=module.mask_windows(fine_s,fine_el,mask)
                    convergence.append(dict(satellite=sid,site=site,mask=mask,coarse=len(spans),fine=len(fine),
                        maximum_boundary_error_s=max((abs(x-y) for pair,fp in zip(spans,fine) for x,y in zip(pair,fp)),default=0)))
                for i,(start,end) in enumerate(spans):
                    start=math.ceil(start);end=math.floor(end)
                    if end-start<=10:continue
                    middle=(start+end)/2
                    alt,_,distance=relative.at(epoch+middle/86400).altaz()
                    # P.525 free-space loss; remaining parameters are declared
                    # illustrative design settings, not hardware measurements.
                    fspl=92.45+20*math.log10(8.2)+20*math.log10(distance.km)
                    cn=25+30-fspl-2-(-228.6+10*math.log10(500)+10*math.log10(20e6))
                    rows.append(dict(key=f'{sid}:{site}:{mask}:{i}',sat=sid,rank=rank,gs=site,start=start,end=end,
                                     mask=mask,mid_elevation_deg=float(alt.degrees),range_km=float(distance.km),
                                     cn_db=cn,link_eligible=cn>=8,rate_gb_s=.00625))
    return pd.DataFrame(rows),pd.DataFrame(convergence),sha(tle)

def make_workload(cfg,seed,contacts):
    rng=np.random.default_rng(seed);sats=sorted(contacts.sat.unique());sites=set(list(SITES)[:cfg['stations']])
    frame=contacts[(contacts['rank']<cfg['fleet'])&contacts.gs.isin(sites)&contacts['mask'].eq(cfg['mask'])].copy()
    sats=sorted(frame.sat.unique());tasks={};jobs=[];totals=defaultdict(float)
    # Public heterogeneous rates are fixed per satellite for every policy.
    rates=dict(zip(sats,rng.choice([.5,1.,1.5],len(sats))))
    frame.rate_gb_s*=frame.sat.map(rates)
    capacity=frame.assign(capacity=(frame.end-frame.start-10)*frame.rate_gb_s).groupby('sat').capacity.sum().to_dict()
    for i in range(100):
        sid=sats[i%len(sats)];ready=float(rng.integers(0,43200));deadline=min(86400.,ready+cfg['deadline_hours']*3600)
        volume=cfg['load']*capacity[sid]/math.ceil(100/len(sats))*float(rng.choice([.5,1.,2.]))
        priority=int(rng.integers(1,11)) if cfg['priority']=='uniform' else int(rng.choice([1,2,3,8,9,10],p=[.3,.25,.2,.1,.1,.05]))
        tid=f'req{i}';tasks[tid]=dict(id=tid,priority=priority,deadline=deadline,atoms=[dict(volume=volume)])
        jobs.append(dict(id=tid,task=tid,sat=sid,ready=ready,deadline=deadline,priority=priority,volume=volume))
        totals[sid]+=volume
    return dict(tasks=tasks,jobs=jobs,fixed={},storage={s:cfg['buffer']*v for s,v in totals.items()},
                contacts=frame.to_dict('records'),config=cfg,workload_seed=seed,load=1.)

class ConventionalPlanner:
    def __init__(self,mode):self.mode=mode;self.solves=[];self.rejected_dispatches=0
    def __call__(self,jobs,contacts,now,busy,blocked,guarded,info,overhead,rho,fixed,slots,active,storage):
        if self.mode in ('edf','priority'):
            queued=[j for j in jobs if j['status']=='queued' and j['available']<=now<j['deadline']]
            key=(lambda j:(j['deadline'],-j['priority'],j['id'])) if self.mode=='edf' else (lambda j:(-j['priority'],j['deadline'],j['id']))
            for job in sorted(queued,key=key):
                choice=q.select_action(job,contacts,now,busy,blocked,guarded,'edf',overhead,info)
                if choice:return (job['id'],*choice),None
            return None,None
        end=now+1800
        selected=[]
        for j in sorted(jobs,key=lambda j:(j['deadline'],-j['priority'],j['id'])):
            if j['status'] not in ('queued','unready') or j['remaining']<=1e-7:continue
            ready=max(now,j.get('available',j['ready']),j['ready']);deadline=min(end,j['deadline'])
            if any(c.sat==j['sat'] and c.key not in blocked and max(ready,c.start)+overhead<min(deadline,c.end) for c in contacts):
                selected.append(dict(id=j['id'],task=j['task'],sat=j['sat'],ready=ready,deadline=deadline,
                                     volume=j['remaining'],priority=j['priority']))
            if len(selected)==12:break
        if not selected:return None,None
        forbidden=copy.deepcopy(guarded)
        for tx in active.values():
            for res in ('sat:'+tx['contact'].sat,'gs:'+tx['contact'].gs):
                forbidden.setdefault(res,[]).append((now,tx['planned_end']))
        cs=[c for c in contacts if c.key not in blocked and c.start<end and c.end>now]
        # The planner uses a finite-slot relaxation with conservative exclusive
        # radio slots. Only already-admitted jobs enter when buffer is tight.
        selected=[j for j in selected if sum(x['volume'] for x in selected if x['sat']==j['sat'])<=storage[j['sat']]+1e-7]
        if not selected:return None,None
        plan=solve_nominal({j['task']:dict(priority=j['priority'],atoms=[dict(volume=j['volume'])]) for j in selected},
                           selected,forbidden,cs,storage,load=1.,quantum=300.,overhead=overhead,time_limit=1.,node_limit=1000)
        self.solves.append(plan['solver'])
        if not plan['slots']:return None,None
        first=plan['slots'][0];by={c.key:c for c in contacts}
        if first['start']>now+1e-8:return None,float(first['start'])
        # A time-limited numerical incumbent is a proposal, not authority to
        # reserve a radio. Recheck its first action against the exact live
        # resource state before dispatch; a resource event will wake us again.
        c=by[first['contact']]
        resources=('sat:'+c.sat,'gs:'+c.gs)
        limit=min(c.end,next(j['deadline'] for j in jobs if j['id']==first['job']))
        for resource in resources:limit=q.free_until(guarded,resource,now,limit)
        if any(resource in busy for resource in resources) or now+overhead+first['duration']>limit+1e-8:
            self.rejected_dispatches+=1
            return None,None
        return (first['job'],by[first['contact']],first['duration']),None

def validate(result,spec,contacts,hidden,rho,delay,setup_overhead=10.,alarm_lag=300.):
    by={c.key:c for c in contacts};jobs={j['id']:j for j in spec['jobs']};remaining={j:jv['volume'] for j,jv in jobs.items()}
    intervals=defaultdict(list);acks=result['acknowledgements'];actions=result['actions'];bycontact=defaultdict(list)
    for a in actions:bycontact[a[2]].append(a)
    received=defaultdict(float);done={};last_ack={}
    for ack in acks:
        start,jid,key,duration=bycontact[ack['contact']].pop(0);c=by[key]
        end=min(start+setup_overhead+duration,hidden[key]+alarm_lag)
        assert math.isclose(ack['received_at'],end,abs_tol=1e-7)
        assert math.isclose(ack['time'],end+delay,abs_tol=1e-7)
        assert start+1e-7>=last_ack.get(jid,-math.inf)
        last_ack[jid]=ack['time']
        assert jobs[jid]['ready']<=start and end<=min(c.end,jobs[jid]['deadline'])+1e-7
        payload_start=start+setup_overhead
        before=max(0.,min(end,hidden[key])-payload_start)
        after=max(0.,min(end,hidden[key]+alarm_lag)-max(payload_start,hidden[key]))
        amount=min(remaining[jid],duration*c.rate_gb_s,(before+rho*after)*c.rate_gb_s)
        assert math.isclose(amount,ack['acknowledged_bytes'],abs_tol=1e-7)
        remaining[jid]-=amount;received[jid]+=amount
        if remaining[jid]<=1e-7:done.setdefault(jid,end)
        for resource in ('sat:'+c.sat,'gs:'+c.gs):intervals[resource].append((start,end))
    for spans in intervals.values():
        spans.sort();assert all(b<=c+1e-7 for (_,b),(c,_) in zip(spans,spans[1:]))
    assert len(done)==result['request_count_completed']
    assert all(not rows for rows in bycontact.values())
    return received,done

def init(contacts,pool):
    global GEOMETRY,POOL
    GEOMETRY=contacts;POOL=pool;threadpool_limits(1)

def simulate_case(args):
    config,workseed,assignment,rho,delay,law,world,arms=args
    spec=make_workload(config,workseed,GEOMETRY);raw=spec['contacts'];contacts=[];hidden={};recent=[]
    probabilities=POOL.sampling_probability.to_numpy() if law=='ipcw' else np.repeat(1/len(POOL),len(POOL))
    cumulative=np.cumsum(probabilities);cumulative[-1]=1.
    for row in raw:
        value=int.from_bytes(hashlib.sha256(f'{assignment}:{row["key"]}'.encode()).digest()[:8],'big')/2**64
        ix=min(int(np.searchsorted(cumulative,value,side='right')),len(POOL)-1);episode=POOL.iloc[ix]
        contact=q.PublicContact(row['key'],row['sat'],row['gs'],row['start'],row['end'],row['rate_gb_s'],
                                episode.frozen_logistic_curve,episode.continuous_isotonic_curve)
        contacts.append(contact);recent.append(replace(contact,isotonic=episode.recent_rate_curve))
        onset=row['start']+300*int(episode.duration_bins) if episode.failure and world=='replay' else math.inf
        hidden[row['key']]=row['start'] if not row['link_eligible'] and world!='ideal' else onset
    eligible={r['key'] for r in raw if r['link_eligible'] or world=='ideal'}
    case=f'{config["name"]}:w{workseed}:a{assignment}:rho{rho}:ack{delay}:{law}:{world}'
    records=[];trace_records=[]
    for arm in arms:
        cs=contacts if arm=='geometry_edf' else [c for c in (recent if arm=='rolling_recent' else contacts) if c.key in eligible]
        external=ConventionalPlanner('edf' if arm in ('geometry_edf','link_edf') else 'priority' if arm=='link_priority' else 'milp') if arm in ('geometry_edf','link_edf','link_priority','rolling_milp') else None
        plan=build_public_reservation_plan(spec['tasks'],spec['jobs'],{},cs,spec['storage'],load=1.,overhead=10.)
        start=time.perf_counter()
        result=engine.simulate(spec['tasks'],spec['jobs'],{},cs,hidden,spec['storage'],'isotonic',load=1.,overhead=10.,
             capture_actions=True,residual_rate=rho,reservation_plan=plan,reclaim='observed',
             planner='rolling' if arm in ('rolling_nominal','rolling_recent','rolling_isotonic') else 'off',
             forecast=arm not in ('rolling_nominal','geometry_edf','link_edf','link_priority','rolling_milp'),
             ack_delay=delay,external_planner=external)
        runtime=time.perf_counter()-start;received,done=validate(result,spec,cs,hidden,rho,delay)
        high={j['id'] for j in spec['jobs'] if j['priority']>=8}
        total=sum(j['volume'] for j in spec['jobs']);ht=sum(j['volume'] for j in spec['jobs'] if j['id'] in high)
        key=dict(case=case,scenario=config['name'],workload=workseed,assignment=assignment,rho=rho,ack_delay=delay,law=law,world=world,arm=arm)
        records.append(dict(**key,completed=len(done),released=100,ready=100,completion_percent=len(done),
             high_completed=len(high&set(done)),delivered_gb=sum(received.values()),delivered_percent=100*sum(received.values())/total,
             high_delivered_percent=100*sum(received[j] for j in high)/ht if ht else 0.,offered_gb=total,
             occupied_seconds=result['occupied_seconds'],contact_seconds=sum(c.end-c.start for c in cs),
             setup_seconds=result['setup_seconds_all'],post_onset_seconds=result['post_onset_payload_seconds'],
             storage_rejections=result['storage_rejections'],interruptions=result['stalled_acks'],
             deadline_misses=100-len(done),mean_delivery_delay_s=float(np.mean([v-next(j['ready'] for j in spec['jobs'] if j['id']==k) for k,v in done.items()])) if done else 0.,
             runtime_seconds=runtime,plans=result.get('phase3',{}).get('plans_evaluated',0),
             changed_first_actions=result.get('phase3',{}).get('changed_first_actions',0),
             waits=result.get('phase3',{}).get('deliberate_waits',0),
             milp_solves=len(external.solves) if external else 0,
             milp_dispatch_rejections=external.rejected_dispatches if external else 0,
             milp_nonoptimal=sum(not s['optimal_for_slot_model'] for s in external.solves) if external else 0,
             action_sha256=hashlib.sha256(json.dumps(result['actions']).encode()).hexdigest()))
        trace_records.append(dict(**key,actions=result['actions'],acknowledgements=result['acknowledgements'],
                                  job_outcomes=result['job_outcomes'],reservation_releases=result['reservation_releases']))
    return records,trace_records

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Protocol already frozen')
    contacts,conv,tlehash=geometries();contacts.to_csv(OUT/'contacts.csv',index=False);conv.to_csv(OUT/'geometry_convergence.csv',index=False)
    sources=[Path(__file__),ROOT/'scripts/review_scheduler.py',ROOT/'scripts/review_rolling_planner.py',ROOT/'scripts/review_common.py']
    protocol=dict(status='FROZEN_BEFORE_NEW_EVALUATION',date='2026-12-13',start_utc='2026-11-05T00:00:00Z',
       horizon_seconds=86400,sample_step_seconds=10,tle_sha256=tlehash,sites=SITES,configurations=CONFIGS,
       workloads=list(range(7201,7209)),assignments=list(range(7201,7205)),arms=ARMS,
       primary=dict(residual=0.,ack_delay=0.,assignment='ipcw',world='replay'),
       sensitivity=dict(residuals=[0.,.25,.5,.75],ack_delays=[0.,.1,1.,5.],
                        arms=['rolling_nominal','rolling_isotonic'],scenario='anchor',workloads=list(range(7201,7205))),
       radio_budget=dict(frequency_ghz=8.2,eirp_dbw=25,receive_gain_dbi=30,loss_db=2,noise_temperature_k=500,
                         bandwidth_hz=20e6,cn_threshold_db=8,rate_mbps=50,
                         interpretation='hypothetical constant midpoint budget per contact; not measured hardware or a time-resolved RF link'),
       inference=dict(bootstrap=20000,cluster_axes=['generated workload','episode assignment'],
                      focal_scenario='anchor',contrast='rolling_isotonic minus rolling_nominal',
                      family=['completed','high_completed','delivered_percent','high_delivered_percent'],
                      additional_family='rolling_isotonic minus rolling_recent, same four outcomes',
                      other_intervals='pointwise exploratory; no overall superiority claim'),
       claim_boundary='New controlled orbital scenarios using reused measured Internet-service episodes; not an external RF validation',
       code_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},contacts_sha256=sha(OUT/'contacts.csv'))
    dump(OUT/'protocol.json',protocol);print(f'Prepared {len(contacts)} contacts')

def main(mode,workers):
    if mode=='prepare':prepare();return
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,expected in protocol['code_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError(f'Protocol source changed: {name}')
    contacts=pd.read_csv(OUT/'contacts.csv',dtype={'sat':str});pool=prediction_pool();tasks=[]
    if mode=='smoke':
        tasks=[(CONFIGS[0],7199,7199,0.,0.,'ipcw','replay',ARMS)]
    elif mode=='primary':
        tasks=[(cfg,w,a,0.,0.,'ipcw','replay',ARMS) for cfg in CONFIGS for w in protocol['workloads'] for a in protocol['assignments']]
    elif mode=='sensitivity':
        tasks=[(CONFIGS[0],w,a,rho,delay,'ipcw','replay',['rolling_nominal','rolling_isotonic'])
               for w in range(7201,7205) for a in protocol['assignments'] for rho in [0.,.25,.5,.75] for delay in [0.,.1,1.,5.]
               if (rho,delay)!=(0.,0.)]
        tasks += [(CONFIGS[0],w,a,0.,0.,law,world,ARMS) for w in range(7201,7205) for a in protocol['assignments']
                  for law,world in [('uniform','replay'),('ipcw','deterministic'),('ipcw','ideal')]]
    target=OUT/mode;target.mkdir(exist_ok=False)
    allrows=[];started=time.perf_counter()
    with gzip.open(target/'traces.jsonl.gz','wt') as handle:
        with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(contacts,pool)) as workers_pool:
            for i,(rows,traces) in enumerate(workers_pool.imap(simulate_case,tasks)):
                allrows.extend(rows)
                for trace in traces:handle.write(json.dumps(trace,allow_nan=False)+'\n')
                pd.DataFrame(allrows).to_csv(target/'runs.csv',index=False)
                if i%8==0:print(f'{mode}: {i+1}/{len(tasks)} cases, {len(allrows)} validated runs',flush=True)
    frame=pd.DataFrame(allrows)
    dump(target/'manifest.json',dict(status='EXECUTED_AND_PHYSICALLY_VALIDATED',runs=len(frame),cases=len(tasks),
         elapsed_seconds=time.perf_counter()-started,protocol_sha256=sha(OUT/'protocol.json'),
         outcomes_are_simulated=True,frozen_forecasts_refit=False,all_arms_share_outcomes=True))
    print(frame.groupby('arm')[['completed','delivered_percent','runtime_seconds']].mean().to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','smoke','primary','sensitivity']);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();main(args.mode,args.workers)
