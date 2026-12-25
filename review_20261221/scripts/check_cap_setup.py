"""Exploratory E2 cap-by-setup replay, keeping protected slots unchanged.

Full simulation needs the frozen scheduler dependencies, forecast inputs,
orbital contacts and contact profiles used by run_space_measured_contact_controllers.
To reproduce statistics from released run summaries without those inputs,
run python review_20261221/scripts/summarize_cap_setup.py from the repo root.
"""
import multiprocessing as mp
import pandas as pd
from review_common import ROOT, prediction_pool
import run_space_measured_contact_controllers as r

out = ROOT/'results/cap_setup_dec25'

def init():
    r.init(pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str}),
           prediction_pool(),pd.read_csv(ROOT/'results/space_measured_bridge_20261216_v2/contact_profiles.csv',dtype={'sat':str}))

def run(task):
    w,a,o = task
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
            load=1.,overhead=o,capture_actions=True,residual_rate=0.,reservation_plan=plan,
            reclaim='observed',planner='rolling',forecast=True,ack_delay=0.,
            rolling_options=dict(max_chunk_s=300.,duration_candidates=(300.,)))
        rec,done=r.base.validate(result,spec,contacts,hidden,0.,0.,setup_overhead=o)
        rows.append(dict(workload=w,assignment=a,setup_overhead_s=o,arm=name,completed=len(done),
            high_completed=len(high & set(done)),delivered_percent=100*sum(rec.values())/total,
            high_delivered_percent=100*sum(rec[j] for j in high)/ht,chunk_actions=len(result['actions'])))
    return rows

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    tasks=[(w,a,o) for o in (10,0,20) for w in range(7201,7209) for a in range(7201,7205)]
    with mp.get_context('spawn').Pool(6,initializer=init) as pool:
        for i,rows in enumerate(pool.imap_unordered(run,tasks),1):
            key=rows[0]
            pd.DataFrame(rows).to_csv(out/'{workload}_{assignment}_{setup_overhead_s}.csv'.format(**key),index=False)
            if i%8==0: print(i,flush=True)
