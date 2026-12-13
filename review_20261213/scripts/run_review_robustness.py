"""Frozen, fixed-demand station/day extension; no model fitting or policy tuning.

The same 100 requests, spacecraft ownership, rates, deadlines, and storage are
retained for each workload across sites/days. Different days use the same TLE
snapshot: they are geometry sensitivities, not independent service campaigns.
"""
from review_common import ROOT, dump, sha, prediction_pool
import run_review_geometry as original
import run_orbit_refresh as refresh
import copy
import gzip
import json
import multiprocessing as mp
import time
from pathlib import Path
import pandas as pd

OUT = ROOT / 'results/review_robustness_20261213'
ARMS = ['link_edf', 'rolling_nominal', 'rolling_recent', 'rolling_isotonic']
BASE = original.make_workload

def fixed_workload(config, seed, contacts):
    anchor = pd.read_csv(ROOT / 'results/orbit_refresh_20261213/contacts.csv', dtype={'sat': str})
    anchor_config = original.CONFIGS[0]
    spec = BASE(anchor_config, seed, anchor)
    # Reuse per-spacecraft rates generated with the reference workload.
    rates = {row['sat']: row['rate_gb_s'] for row in spec['contacts']}
    frame = contacts[(contacts['rank'] < 20) & contacts['mask'].eq(10)
                     & contacts.gs.isin(list(original.SITES)[:config['stations']])].copy()
    frame.rate_gb_s = frame.sat.map(rates)
    assert frame.rate_gb_s.notna().all()
    spec['contacts'] = frame.to_dict('records')
    spec['config'] = config
    return spec

def initialize(contacts, pool):
    original.init(contacts, pool)
    original.make_workload = fixed_workload

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(status='FROZEN_BEFORE_OUTCOMES', days=['2026-12-13','2026-12-14','2026-12-15'],
                    stations=[2,4,8], fleet=20, mask=10, workloads=list(range(7201,7209)),
                    assignments=list(range(7201,7221)), arms=ARMS,
                    panels='three dates at four stations; two and eight stations on December 13',
                    demand='identical anchor requests, rates, priorities, deadlines, readiness, storage',
                    residual=0., ack_delay=0., law='ipcw', world='replay',
                    scope='post-review geometry/assignment sensitivity; reused forecasts and episode pool',
                    source_sha256=sha(__file__),
                    tle_sha256=sha(refresh.SOURCE/'active.tle'))
    protocol_path = OUT/'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol
    else:
        dump(protocol_path, protocol)
    pool = prediction_pool()
    for day in protocol['days']:
        folder = OUT/day
        folder.mkdir(exist_ok=True)
        contacts_path = folder/'contacts.csv'
        if not contacts_path.exists():
            refresh.OUT = folder; refresh.START = day+'T00:00:00Z'
            contacts, convergence, _ = refresh.geometries()
            contacts.to_csv(contacts_path,index=False)
            convergence.to_csv(folder/'geometry_convergence.csv',index=False)
        contacts = pd.read_csv(contacts_path, dtype={'sat':str})
        for stations in ([4,2,8] if day == protocol['days'][0] else [4]):
            target = folder/f'stations{stations}'
            if (target/'manifest.json').exists(): continue
            target.mkdir(exist_ok=True)
            cfg = {**original.CONFIGS[0], 'name':f'{day}_stations{stations}', 'stations':stations}
            # Freeze all generated requests as inspectable records before execution.
            specs = [fixed_workload(cfg,w,contacts) for w in protocol['workloads']]
            dump(target/'workloads.json',specs)
            tasks = [(cfg,w,a,0.,0.,'ipcw','replay',ARMS)
                     for w in protocol['workloads'] for a in protocol['assignments']]
            rows=[]; start=time.perf_counter()
            with gzip.open(target/'traces.jsonl.gz','wt') as handle:
                with mp.get_context('spawn').Pool(4,initializer=initialize,initargs=(contacts,pool)) as workers:
                    for i,(records,traces) in enumerate(workers.imap(original.simulate_case,tasks)):
                        rows.extend(records)
                        for trace in traces: handle.write(json.dumps(trace,allow_nan=False)+'\n')
                        if i%20==0: print(day,stations,i+1,len(tasks),flush=True)
            pd.DataFrame(rows).to_csv(target/'runs.csv',index=False)
            dump(target/'manifest.json',dict(status='EXECUTED_AND_MODEL_CONSTRAINTS_VALIDATED',
                 runs=len(rows),protocol_sha256=sha(protocol_path),contact_sha256=sha(contacts_path),
                 elapsed_seconds=time.perf_counter()-start,forecast_refit=False))
    print('ALL FIXED-DEMAND PANELS COMPLETE',flush=True)

if __name__=='__main__': main()
