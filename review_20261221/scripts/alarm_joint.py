"""Exploratory E2 rolling alarm-by-residual replay. Existing protected slots unchanged."""
import multiprocessing as mp
import pandas as pd
from review_common import ROOT, prediction_pool
import run_space_measured_contact_controllers as r

out = ROOT/'results/alarm_joint'

def init():
    r.init(pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str}),
           prediction_pool(),pd.read_csv(ROOT/'results/space_measured_bridge_20261216_v2/contact_profiles.csv',dtype={'sat':str}))

def run(task):
    w,a,lag,rho = task
    o=10
    cfg = next(c for c in r.base.CONFIGS if c['name']=='anchor')
    spec=r.base.make_workload(cfg,w,r.GEOMETRY)
    arms,hidden=r.make_contacts(spec,a,{p['key']:p for p in r.PROFILE.to_dict('records')},r.POOL)
    plan=r.build_public_reservation_plan(spec['tasks'],spec['jobs'],{},arms['geometry_only'],spec['storage'],load=1.,overhead=o)
    high={j['id'] for j in spec['jobs'] if j['priority']>=8}
    total=sum(j['volume'] for j in spec['jobs'])
    ht=sum(j['volume'] for j in spec['jobs'] if j['id'] in high)
    rows=[]
    for name,contacts in arms.items():
        result=r.engine.simulate(spec['tasks'],spec['jobs'],{},contacts,hidden,spec['storage'],'isotonic',
            load=1.,overhead=o,capture_actions=True,residual_rate=rho,reservation_plan=plan,
            reclaim='observed',planner='rolling',forecast=True,ack_delay=0.,
            alarm_lag=lag)
        rec,done=r.base.validate(result,spec,contacts,hidden,rho,0.,setup_overhead=o,alarm_lag=lag)
        rows.append(dict(workload=w,assignment=a,setup_overhead_s=o,alarm=lag,rho=rho,arm=name,completed=len(done),
            high_completed=len(high & set(done)),delivered_percent=100*sum(rec.values())/total,
            high_delivered_percent=100*sum(rec[j] for j in high)/ht,chunk_actions=len(result['actions'])))
    return rows

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    tasks=[(w,a,lag,rho) for lag,rho in [(0,0),(60,0),(300,0),(60,0.5),(300,0.5)] for w in range(7201,7209) for a in range(7201,7205)]
    with mp.get_context('spawn').Pool(6,initializer=init) as pool:
        for i,rows in enumerate(pool.imap_unordered(run,tasks),1):
            key=rows[0]
            pd.DataFrame(rows).to_csv(out/'{workload}_{assignment}_{alarm}_{rho}.csv'.format(**key),index=False)
            if i%8==0: print(i,flush=True)
