"""Validate complete corrected control runs and emit publication-facing numbers."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

METRICS=['completed','high_completed','delivered_percent','high_delivered_percent']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='prepared replay tree')
    p.add_argument('--reference',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--fresh-bridge',type=Path,help='optional independent clean-checkout bridge output directory')
    a=p.parse_args();out=a.root/'results/corrected_controls_20261225'
    jobs={'probe':('',640,['workload','assignment','arm']),
          'bridge':('results',224,['workload','assignment','arm']),
          'grid':('results',2688,['config','workload','assignment','arm']),
          'primary':('',960,['case','arm']),
          'alarm':('',480,['workload','assignment','alarm','rho','arm'])}
    frames={};checks=[]
    for name,(sub,n,keys) in jobs.items():
        f=pd.read_csv(out/name/sub/'runs.csv')
        assert len(f)==n and not f.duplicated(keys).any(),(name,len(f))
        assert np.isfinite(f[METRICS].to_numpy()).all()
        proto=json.loads((out/name/'correction_protocol.json').read_text())
        for filename,digest in proto['source_sha256'].items():
            assert hashlib.sha256((a.root/'scripts'/filename).read_bytes()).hexdigest()==digest,filename
        frames[name]=f
        checks.append({'job':name,'runs':n,'unique_keys':keys,'source_hashes_match':True})
    old=pd.read_csv(a.reference/'results/e2/runs.csv')
    cols=[c for c in old if c!='runtime_seconds'];keys=['case','arm']
    pd.testing.assert_frame_equal(frames['primary'][cols].set_index(keys).sort_index(),
        old[cols].set_index(keys).sort_index(),check_dtype=False,atol=1e-10,rtol=1e-10)
    for name in ['anchor_simultaneous_intervals','anchor_action_trace_changes']:
        pd.testing.assert_frame_equal(pd.read_csv(out/'primary'/f'{name}.csv'),
            pd.read_csv(a.reference/'results/e2'/f'{name}.csv'),check_dtype=False,atol=1e-10,rtol=1e-10)
    # Only linear arms should change in the immediate probe.
    ref=pd.read_csv(a.reference/'results/probe/runs.csv')
    f=frames['probe'];keys=['workload','assignment','arm'];cols=list(ref.columns)
    mask=~f.arm.str.contains('linear');r=ref[~ref.arm.str.contains('linear')]
    pd.testing.assert_frame_equal(f.loc[mask,cols].set_index(keys).sort_index(),r.set_index(keys).sort_index(),
                                  check_dtype=False,atol=1e-10,rtol=1e-10)
    summary=[]
    for (lag,rho),f in frames['alarm'].groupby(['alarm','rho']):
        keys=['workload','assignment'];g=f[f.arm.eq('geometry_only')].set_index(keys)[METRICS]
        for arm in ['space_assumed','measured_frozen']:
            d=f[f.arm.eq(arm)].set_index(keys)[METRICS]-g
            summary.append(dict(alarm=lag,rho=rho,arm=arm,**d.mean().to_dict(),
                                changed_outcome_pairs=int(d.abs().gt(1e-9).any(axis=1).sum())))
    pd.DataFrame(summary).to_csv(out/'alarm_contrasts.csv',index=False)
    f=frames['grid'].groupby(['config','arm'])[METRICS].mean()
    grid=[]
    for step in (150,300,450,600,900,1200):
        d=f.xs(f'space_grid_{step}',level='arm')-f.xs('geometry',level='arm')
        grid.append(dict(grid_s=step,**d.mean().to_dict(),positive_completion_settings=int(d.completed.gt(1e-9).sum()),
                         negative_byte_settings=int(d.delivered_percent.lt(-1e-9).sum())))
    pd.DataFrame(grid).to_csv(out/'grid_setting_summary.csv',index=False)
    fresh_check=None
    if a.fresh_bridge:
        fresh=pd.read_csv(a.fresh_bridge/'results/runs.csv')
        cols=[c for c in frames['bridge'] if c!='runtime_s']
        keys=['workload','assignment','arm']
        pd.testing.assert_frame_equal(fresh[cols].set_index(keys).sort_index(),
            frames['bridge'][cols].set_index(keys).sort_index(),check_dtype=False,atol=1e-10,rtol=1e-10)
        pd.testing.assert_frame_equal(pd.read_csv(a.fresh_bridge/'results/paired_intervals.csv'),
            pd.read_csv(out/'bridge/results/paired_intervals.csv'),check_dtype=False,atol=1e-10,rtol=1e-10)
        assert json.loads((a.fresh_bridge/'correction_complete.json').read_text())['status']=='COMPLETE'
        fresh_check=dict(runs=len(fresh),scientific_fields_and_action_hashes='MATCH',paired_intervals='MATCH',
                         wrapper_exit='COMPLETE',runtime_excluded=True)
    files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['verification.json','correction_complete.json']}
    report=dict(status='VERIFIED',total_runs=sum(x['runs'] for x in checks),groups=checks,
                primary_all_scientific_fields_and_action_hashes='MATCH',primary_simultaneous_intervals='MATCH',
                immediate_non_linear_arms='MATCH',output_sha256=files,
                clean_checkout_bridge=fresh_check,
                execution_note='The first probe/bridge/grid/primary executions completed their result files but the wrapper raised a duplicate status-key error while writing its final marker. The wrapper was fixed; validation here checks all actual result records and hashes, not a completion marker. A separate clean-checkout bridge execution checks normal completion.',
                scope='Corrected controls reuse the original workloads and episodes; not independent measurements.')
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='output_sha256'},indent=2))
    print(pd.DataFrame(grid).to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))

if __name__=='__main__':main()
