"""Run the same CAED/CRR rolling dispatcher with three contact utilities.

The only between-arm difference is the service-survival curve passed to the
dispatcher: (i) geometric/no-drop, (ii) SPACE assumed hazards, or (iii) frozen
measured WetLinks forecast.  Contact eligibility, workload, hidden outcomes,
reservations, replanning, CRR and guards are matched.
"""
from __future__ import annotations
import gzip, hashlib, json, math, time
from pathlib import Path
import multiprocessing as mp
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from review_common import ROOT, prediction_pool, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan

OUT=ROOT/'results/space_measured_bridge_20261216_v2/controller'
ARMS=('geometry_only','space_assumed','measured_frozen')
OUTCOMES=('completed','high_completed','delivered_percent','high_delivered_percent')
PROTOCOL={
  'status':'PREDECLARED_BEFORE_EXECUTION',
  'question':'Do measured service forecasts change contact choices relative to SPACE assumed hazards, and do those changes reach delivered work?',
  'arms':list(ARMS),
  'common_dispatcher':'CAED rolling portfolio, CRR observed reservation reclamation, full guards, same reservations and same candidate contact set',
  'primary_design':'8 generated workloads x 4 hashed episode assignments x 10 orbital settings; all three arms paired within case',
  'primary_outcomes':list(OUTCOMES),
  'hypotheses':['Measured curves change first contact/chunk actions relative to both geometry-only and SPACE-assumed curves.',
                'Decision changes improve all four anchor outcomes under a predeclared simultaneous criterion.'],
  'joint_improvement':'For measured-minus-comparator, all four two-sided Bonferroni simultaneous 95% confidence-interval lower bounds must be greater than zero.',
  'interval_method':'20,000 two-axis paired bootstrap replicates: resample 8 workloads and 4 assignments independently; anchor familywise alpha=.05 over four outcomes.',
  'evidence_boundary':'WetLinks episodes are hash-assigned to orbital windows and are not synchronized spacecraft RF or mission data.'}

GEOMETRY=POOL=PROFILE=None

def init(contacts,pool,profile):
    global GEOMETRY,POOL,PROFILE
    GEOMETRY=contacts;POOL=pool;PROFILE=profile
    try:
        threadpool_limits(1)
    except Exception:
        # Some bundled BLAS builds do not expose a parseable runtime config.
        # This only affects oversubscription control, not the simulation.
        pass

def make_contacts(spec,assignment,profile_map,pool):
    probabilities=pool.sampling_probability.to_numpy(); cum=np.cumsum(probabilities);cum[-1]=1.
    objects={a:[] for a in ARMS};hidden={};raw=spec['contacts']
    for r in raw:
        val=int.from_bytes(hashlib.sha256(f'{assignment}:{r["key"]}'.encode()).digest()[:8],'big')/2**64
        ix=min(int(np.searchsorted(cum,val,side='right')),len(pool)-1);ep=pool.iloc[ix]
        p=profile_map[r['key']]
        curves={
          'geometry_only':tuple([1.]*12),
          'space_assumed':tuple(json.loads(p['assumed_curve'])),
          'measured_frozen':tuple(ep.frozen_logistic_curve),
        }
        for arm in ARMS:
            objects[arm].append(base.q.PublicContact(r['key'],r['sat'],r['gs'],r['start'],r['end'],r['rate_gb_s'],
                                                      curves[arm],curves[arm]))
        onset=r['start']+300*int(ep.duration_bins) if ep.failure else math.inf
        hidden[r['key']]=r['start'] if not r['link_eligible'] else onset
    eligible={r['key'] for r in raw if r['link_eligible']}
    return {a:[c for c in objects[a] if c.key in eligible] for a in ARMS},hidden

def simulate_case(args):
    if len(args) == 3:
        cfg,wseed,assignment=args
        overhead=10.
    else:
        cfg,wseed,assignment,overhead=args
    spec=base.make_workload(cfg,wseed,GEOMETRY)
    contact_arms,hidden=make_contacts(spec,assignment,{r['key']:r for r in PROFILE.to_dict('records')},POOL)
    records=[];traces=[]
    plan=build_public_reservation_plan(spec['tasks'],spec['jobs'],{},contact_arms['geometry_only'],
                                       spec['storage'],load=1.,overhead=overhead)
    for arm,contacts in contact_arms.items():
        start=time.perf_counter()
        result=engine.simulate(spec['tasks'],spec['jobs'],{},contacts,hidden,spec['storage'],'isotonic',
            load=1.,overhead=overhead,capture_actions=True,residual_rate=0.,reservation_plan=plan,
            reclaim='observed',planner='rolling',forecast=True,ack_delay=0.)
        runtime=time.perf_counter()-start
        received,done=base.validate(result,spec,contacts,hidden,0.,0.,setup_overhead=overhead)
        high={j['id'] for j in spec['jobs'] if j['priority']>=8}
        total=sum(j['volume'] for j in spec['jobs']); htotal=sum(j['volume'] for j in spec['jobs'] if j['id'] in high)
        case=f"{cfg['name']}:w{wseed}:a{assignment}"
        action_durations=[float(a[3]) for a in result['actions']]
        records.append(dict(case=case,scenario=cfg['name'],workload=wseed,assignment=assignment,arm=arm,
            completed=len(done),high_completed=len(high&set(done)),
            delivered_gb=sum(received.values()),delivered_percent=100*sum(received.values())/total,
            high_delivered_percent=100*sum(received[j] for j in high)/htotal if htotal else 0.,
            setup_overhead_s=float(overhead),chunk_actions=len(action_durations),
            mean_chunk_s=float(np.mean(action_durations)) if action_durations else 0.,
            modeled_setup_seconds=len(action_durations)*float(overhead),
            changed_first_actions=result.get('phase3',{}).get('changed_first_actions',0),
            decisions=result.get('phase3',{}).get('decisions',0),runtime_seconds=runtime,
            action_sha256=hashlib.sha256(json.dumps(result['actions'],sort_keys=True).encode()).hexdigest()))
        traces.append(dict(case=case,scenario=cfg['name'],workload=wseed,assignment=assignment,arm=arm,
            actions=result['actions'],acknowledgements=result['acknowledgements'],
            job_outcomes=result['job_outcomes'],reservation_releases=result['reservation_releases']))
    return records,traces

def anchor_intervals(frame):
    anchor=frame[frame.scenario.eq('anchor')]
    rng=np.random.default_rng(16122026); draws=20000; out=[]
    workloads=sorted(anchor.workload.unique()); assignments=sorted(anchor.assignment.unique())
    for comparator in ('geometry_only','space_assumed'):
        a=anchor[anchor.arm.eq('measured_frozen')].set_index(['workload','assignment'])
        b=anchor[anchor.arm.eq(comparator)].set_index(['workload','assignment'])
        for metric in OUTCOMES:
            matrix=np.array([[a.loc[(w,s),metric]-b.loc[(w,s),metric] for s in assignments] for w in workloads])
            boot=np.empty(draws)
            for i in range(draws):
                wi=rng.integers(0,len(workloads),len(workloads));ai=rng.integers(0,len(assignments),len(assignments))
                boot[i]=matrix[np.ix_(wi,ai)].mean()
            out.append(dict(comparator=comparator,outcome=metric,mean_difference=float(matrix.mean()),
                simultaneous_lcb=float(np.quantile(boot,.00625)),simultaneous_ucb=float(np.quantile(boot,.99375)),
                bootstrap_draws=draws,confidence_family=4))
    intervals=pd.DataFrame(out)
    joint={comp:bool((g.simultaneous_lcb>0).all()) for comp,g in intervals.groupby('comparator')}
    return intervals,joint

def main(workers=4, assignment_mode='ipcw'):
    global OUT
    if assignment_mode not in {'ipcw','uniform'}:
        raise ValueError("assignment_mode must be 'ipcw' or 'uniform'")
    if assignment_mode == 'uniform':
        OUT=ROOT/'results/space_measured_bridge_20261216_v2/controller_uniform_assignment'
    OUT.mkdir(parents=True,exist_ok=True)
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():raise FileExistsError(f'Protocol already exists: {protocol_path}')
    protocol=dict(PROTOCOL)
    protocol['assignment_mode']=assignment_mode
    if assignment_mode == 'uniform':
        protocol['status']='EXPLORATORY_SENSITIVITY_PROTOCOL'
        protocol['sensitivity_question']='Does the SPACE-versus-geometry delivery contrast materially depend on IPCW-weighted rather than uniform assignment among the 208 episodes with known 60-min outcomes?'
        protocol['limitation']='Uniform assignment does not recover the 175 episodes with unknown 60-min outcomes; it tests only selection weights within the 208 known-outcome pool.'
    dump(protocol_path,protocol)
    contacts=pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str})
    pool=prediction_pool()
    if assignment_mode == 'uniform':
        pool=pool.copy()
        pool['sampling_probability']=1.0/len(pool)
    profile=pd.read_csv(ROOT/'results/space_measured_bridge_20261216_v2/contact_profiles.csv',dtype={'sat':str})
    profile_map={r.key:r._asdict() for r in profile.itertuples(index=False)}
    tasks=[(cfg,w,a) for cfg in base.CONFIGS for w in range(7201,7209) for a in range(7201,7205)]
    started=time.perf_counter(); rows=[]; run_path=OUT/'runs.csv';trace_path=OUT/'traces.jsonl.gz'
    with gzip.open(trace_path,'wt') as handle:
        with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(contacts,pool,profile)) as pp:
            for i,(rec,traces) in enumerate(pp.imap(simulate_case,tasks)):
                rows.extend(rec)
                for t in traces:handle.write(json.dumps(t,allow_nan=False)+'\n')
                if (i+1)%10==0 or i+1==len(tasks):
                    pd.DataFrame(rows).to_csv(run_path,index=False)
                    print(f'{i+1}/{len(tasks)} cases; {len(rows)} validated controller runs',flush=True)
    frame=pd.DataFrame(rows)
    means=frame.groupby(['scenario','arm'])[list(OUTCOMES)+['changed_first_actions','decisions','runtime_seconds']].mean().reset_index()
    means.to_csv(OUT/'means.csv',index=False)
    intervals,joint=anchor_intervals(frame);intervals.to_csv(OUT/'anchor_simultaneous_intervals.csv',index=False)
    actions=frame[frame.scenario.eq('anchor')].pivot(index=['workload','assignment'],columns='arm',values='action_sha256')
    changed=pd.DataFrame({'comparison':['measured_vs_geometry','measured_vs_assumed'],
       'different_action_traces':[int((actions.measured_frozen!=actions.geometry_only).sum()),
                                  int((actions.measured_frozen!=actions.space_assumed).sum())],
       'paired_cases':[len(actions),len(actions)]})
    changed.to_csv(OUT/'anchor_action_trace_changes.csv',index=False)
    dump(OUT/'manifest.json',dict(status='EXECUTED_AND_VALIDATED',cases=len(tasks),runs=len(frame),
       elapsed_seconds=time.perf_counter()-started,all_arms_share_hidden_outcomes=True,
       joint_improvement=joint,protocol_sha256=sha(protocol_path),
       results_sha256={'runs.csv':sha(run_path),'anchor_simultaneous_intervals.csv':sha(OUT/'anchor_simultaneous_intervals.csv')}))
    print(means[means.scenario.eq('anchor')].to_string(index=False))
    print('joint improvement:',joint)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4)
    p.add_argument('--assignment-mode',choices=('ipcw','uniform'),default='ipcw')
    a=p.parse_args();main(a.workers,a.assignment_mode)
