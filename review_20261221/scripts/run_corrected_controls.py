"""Rerun corrected curve controls in a prepared, disposable public-code tree.

Prepare with verify_supplement_closure.py --job prepare, then regenerate
contact profiles with run_space_measured_bridge.py. Outputs never replace the
historical archives. No training, endpoints, seeds or workload settings change.
"""
from pathlib import Path
import argparse
import importlib
import json
import hashlib
import multiprocessing as mp
import pandas as pd
from review_common import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',choices=['probe','bridge','grid','primary','alarm'])
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    out=ROOT/'results/corrected_controls_20261225'/a.job
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    sources={n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
             ['expected_service_controls.py','review_rolling_planner.py','review_scheduler.py']}
    protocol=dict(status='EXPLORATORY_CORRECTION_FROZEN_BEFORE_RERUN',job=a.job,
        alarm_delay_seconds=([0,60,300] if a.job=='alarm' else 300),continuous_curve='linear between (0,1) and sampled knots; constant tail',
        integration='exact piecewise integration including conditioning cap and residual-service knots',
        inference='original paired seeds and pointwise bootstrap; primary retains simultaneous intervals',
        scope='simulation correction, not new independent data or confirmatory protocol',source_sha256=sources)
    (out/'correction_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    if a.job=='alarm':
        import alarm_joint as m
        tasks=[(w,s,lag,rho) for lag,rho in [(0,0),(60,0),(300,0),(60,.5),(300,.5)]
               for w in range(7201,7209) for s in range(7201,7205)]
        rows=[]
        with mp.get_context('spawn').Pool(a.workers,initializer=m.init) as pool:
            for i,r in enumerate(pool.imap(m.run,tasks),1):
                rows.extend(r)
                if i%8==0: print(f'{i}/{len(tasks)} alarm cases',flush=True)
        pd.DataFrame(rows).to_csv(out/'runs.csv',index=False)
    else:
        module={'probe':'run_first_boundary_mechanism_probe','bridge':'run_rolling_mechanism_bridge',
                'grid':'run_rolling_score_grid_experiments','primary':'run_space_measured_contact_controllers'}[a.job]
        m=importlib.import_module(module);m.OUT=out
        if a.job in ('bridge','grid'):
            (out/'protocol.md').write_text(json.dumps(protocol,indent=2)+'\n')
        m.main(workers=a.workers)
    (out/'correction_complete.json').write_text(json.dumps({**protocol,'status':'COMPLETE'},indent=2)+'\n')

if __name__=='__main__':main()
