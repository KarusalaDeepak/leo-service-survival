"""Reproduce all December scheduling runs from bundled generated contacts.

No raw orbital or network downloads, fitting, or overwriting archived results.
Reconstruction of the licensed public forecast derivative is a prior step.
"""
from review_common import ROOT, dump, sha, prediction_pool
import run_review_geometry as original
import run_review_robustness as robustness
from pathlib import Path
import argparse, gzip, json, multiprocessing as mp, shutil
import pandas as pd
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=ROOT/'results/orbit_refresh_20261213'
    anchor=out/'anchor';anchor.mkdir()
    for name in ['contacts.csv','protocol.json']:shutil.copy2(source/name,anchor/name)
    original.OUT=anchor
    if args.smoke:
        protocol=json.loads((anchor/'protocol.json').read_text())
        for name,expected in protocol['code_sha256'].items(): assert sha(ROOT/name)==expected,name
        original.init(pd.read_csv(anchor/'contacts.csv',dtype={'sat':str}),prediction_pool())
        rows,traces=original.simulate_case((original.CONFIGS[0],7201,7201,0.,0.,'ipcw','replay',original.ARMS))
        smoke=anchor/'smoke';smoke.mkdir()
        pd.DataFrame(rows).to_csv(smoke/'runs.csv',index=False)
        reference=pd.read_csv(source/'primary/runs.csv')
        actual=pd.read_csv(anchor/'smoke/runs.csv')
        ref=reference[reference.scenario.eq('anchor') & reference.workload.eq(7201) & reference.assignment.eq(7201)].set_index('arm')
        actual=actual.set_index('arm')
        for column in ['completed','high_completed','action_sha256']:
            assert actual[column].to_dict()==ref[column].to_dict(),column
        for column in ['delivered_percent','high_delivered_percent']:
            np.testing.assert_allclose(actual[column].sort_index(),ref[column].sort_index(),rtol=0,atol=1e-12)
        dump(out/'verification.json',dict(status='EIGHT_ARM_MATCH',
             exact='completed counts and complete action hashes',
             numeric_tolerance='byte percentages 1e-12 absolute; unordered set summation roundoff'))
        return
    original.main('primary',args.workers);original.main('sensitivity',args.workers)
    pool=prediction_pool()
    prior=ROOT/'results/review_robustness_20261213'
    protocol=json.loads((prior/'protocol.json').read_text())
    for day in protocol['days']:
        contacts=pd.read_csv(prior/day/'contacts.csv',dtype={'sat':str})
        for stations in ([4,2,8] if day==protocol['days'][0] else [4]):
            cfg={**original.CONFIGS[0],'name':f'{day}_stations{stations}','stations':stations}
            target=out/'robustness'/day/f'stations{stations}';target.mkdir(parents=True)
            tasks=[(cfg,w,a,0.,0.,'ipcw','replay',robustness.ARMS)
                   for w in protocol['workloads'] for a in protocol['assignments']]
            rows=[]
            with gzip.open(target/'traces.jsonl.gz','wt') as handle:
                with mp.get_context('spawn').Pool(args.workers,initializer=robustness.initialize,initargs=(contacts,pool)) as workers:
                    for records,traces in workers.imap(original.simulate_case,tasks):
                        rows.extend(records)
                        for trace in traces:handle.write(json.dumps(trace,allow_nan=False)+'\n')
            frame=pd.DataFrame(rows);frame.to_csv(target/'runs.csv',index=False)
            expected=pd.read_csv(prior/day/f'stations{stations}'/'runs.csv')
            keys=['workload','assignment','arm'];metrics=['completed','high_completed','delivered_percent','high_delivered_percent','action_sha256']
            pd.testing.assert_frame_equal(frame.set_index(keys)[metrics].sort_index(),expected.set_index(keys)[metrics].sort_index(),check_exact=False,rtol=1e-13,atol=1e-13)
            dump(target/'verification.json',dict(status='MATCHED_ARCHIVED_DELIVERY_AND_ACTIONS',runs=len(frame)))
    dump(out/'verification.json',dict(status='EXECUTED',primary=2560,sensitivity=864,robustness=3200,
         caveat='wall-clock-limited MILP runtime/status can depend on host; robust four-arm action/outcome equivalence checked'))

if __name__=='__main__':main()
