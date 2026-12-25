"""Portable supplement checks. Use new scratch paths; never overwrite archives."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

RELEASE=Path(__file__).resolve().parents[1]
REPO=RELEASE.parent

def prepare(root, legacy=False):
    if root.exists() or root==REPO or REPO in root.parents:
        raise ValueError('Choose a new scratch directory outside the checkout')
    shutil.copytree(REPO/'review_20261213',root)
    if not legacy:
        shutil.copytree(REPO/'src',root/'src',dirs_exist_ok=True)
        for folder in ('scripts','src','support','inputs'):
            shutil.copytree(RELEASE/folder,root/folder,dirs_exist_ok=True)
    validated=root/'support/frozen_r61/results/r59_calibration/validated'
    shutil.copytree(RELEASE/'inputs/r59_validated',validated,dirs_exist_ok=True)
    return root

def compare(actual, expected):
    import pandas as pd
    a,b=pd.read_csv(actual),pd.read_csv(expected)
    normalized=[]
    if {'source_file','sha256'}.issubset(b.columns):
        # Provider filename spellings may vary; the exact input bytes may not.
        a['source_file']=a['sha256']
        b['source_file']=b['sha256']
        normalized=['source_file (identified by exact sha256)']
    omit=[c for c in b if c in {'runtime_seconds','elapsed_seconds','wall_seconds','fit_seconds','predict_seconds'}]
    cols=[c for c in b if c not in omit]
    pd.testing.assert_frame_equal(a[cols],b[cols],check_dtype=False,atol=1e-9,rtol=1e-9)
    return {'file':str(expected.relative_to(REPO)), 'rows':len(b),'excluded_host_timing_columns':omit,'normalized_location_fields':normalized,'status':'MATCH'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scratch',type=Path)
    p.add_argument('--job',required=True,choices=['prepare','derived','r59','queue','learned','stability','qos','terminal','l2d2','space'])
    p.add_argument('--wetlinks',type=Path,help='separately acquired Preprocessed_Data directory')
    p.add_argument('--l2d2',type=Path,help='separately acquired 16 X-band metadata archives')
    p.add_argument('--space-archive',type=Path,help='Paper 1 git archive at pinned commit; see documentation')
    p.add_argument('--tle',type=Path,help='optional original TLE to regenerate same-site profiles')
    args=p.parse_args()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
    root=prepare(args.scratch.resolve(),legacy=args.job=='queue')
    os.environ.setdefault('MPLCONFIGDIR',str(root/'.mpl'))
    os.environ.setdefault('XDG_CACHE_HOME',str(root/'.cache'))
    records=[]
    def run(*cmd): subprocess.run([sys.executable,*map(str,cmd)],cwd=root,check=True)
    def module(name, assignments=''):
        run('-c',f"import sys;sys.path.insert(0,'scripts');import {name} as m;{assignments};m.main()")
    saved=RELEASE/'results'
    if args.job=='prepare': return
    if args.job=='r59':
        run('support/frozen_r61/scripts/reproduce_r59_calibration_saved.py','--output',root/'r59_verified')
        records.append(json.loads((root/'r59_verified/reproduction_comparison.json').read_text()))
    elif args.job=='derived':
        run('scripts/run_space_measured_bridge.py')
        run('scripts/bootstrap_episode_eust_sensitivity.py')
        run('scripts/bootstrap_short_horizon_metrics.py')
        run('scripts/summarize_e6_measured_sites.py')
        run('scripts/run_same_site_space_geometry.py','--profiles',root/'inputs/same_site_contact_profiles.json','--out-dir',root/'same_site')
        checks=[('results/episode_eust_bootstrap_20261216_v1/episode_bootstrap.csv','episode_eust_bootstrap_20261216_v1/episode_bootstrap.csv'),
                ('results/space_measured_bridge_20261216_v2/short_horizon_bootstrap.csv','e1/short_horizon_bootstrap.csv'),
                ('results/space_measured_bridge_20261216_v2/same_site_geometry/measured_site_forecasts_420s.csv','space_measured_bridge_20261216_v2/same_site_geometry/measured_site_forecasts_420s.csv'),
                ('same_site/site_summary.csv','space_measured_bridge_20261216_v2/same_site_geometry/site_summary.csv')]
        records.extend(compare(root/a,saved/b) for a,b in checks)
    elif args.job=='queue':
        run('scripts/run_request_scale_benchmark.py')
        records.append(compare(root/'results/queue_scale_20261214/runs.csv',saved/'queue_scale_20261214/runs.csv'))
    elif args.job in ('learned','stability','qos','terminal'):
        if not args.wetlinks: p.error('--wetlinks is required; raw measurements are not distributed')
        wet=args.wetlinks.resolve()
        expected={'analysis_data_Enschede.csv':'a9bcdf7c1d54f91332b884b1b58aa24b0f746bb9b54d65709d59bb8006fbe816','analysis_data_Osnabrueck.csv':'80528a056c5947e31f1922d5ef9e259d1b8d99a983e355a561868d1060b4a321'}
        actual={hashlib.sha256(f.read_bytes()).hexdigest() for f in wet.glob('analysis_data_*.csv')}
        if actual!=set(expected.values()): raise ValueError('Raw input hashes differ from the two pinned WetLinks tables')
        dest=root/'fresh_results'
        if args.job in ('learned','stability'):
            script='run_learned_hazard_weights' if args.job=='learned' else 'audit_learned_weight_stability'
            run('scripts/'+script+'.py','--data',wet,'--output',dest)
            ref=saved/('learned_hazard_weights_20261214' if args.job=='learned' else 'learned_weight_review_20261214')
        else:
            script='run_reduced_diagonal_qos_refits' if args.job=='qos' else 'run_wetlinks_terminal_holdout'
            name='WET' if args.job=='qos' else 'DATA'
            module(script,f"m.OUT=m.Path({str(dest)!r});m.{name}=m.Path({str(wet)!r})")
            ref=saved/('reduced_diagonal_qos_refits_20261216_v1' if args.job=='qos' else 'terminal_holdout_20261214')
        records.extend(compare(dest/f.relative_to(ref),f) for f in sorted(ref.rglob('*.csv')))
    elif args.job=='l2d2':
        if not args.l2d2: p.error('--l2d2 required')
        run('scripts/run_l2d2_elevation_pilot.py','--data-dir',args.l2d2.resolve(),'--out-dir',root/'l2d2')
        records.append(compare(root/'l2d2/elevation_bin_summary.csv',saved/'l2d2_context/elevation_bin_summary.csv'))
        assert (root/'l2d2/l2d2_signal_vs_elevation.pdf').stat().st_size>1000
    elif args.job=='space':
        if not args.space_archive: p.error('--space-archive required; see pinned public acquisition command')
        run('scripts/run_space_hazard_joint_sensitivity.py','--source-archive',args.space_archive.resolve(),'--out-dir',root/'space_grid')
        for f in sorted((saved/'space_hazard_joint_sensitivity_20261214').glob('*.csv')): records.append(compare(root/'space_grid'/f.name,f))
    report={'job':args.job,'status':'PASSED','comparisons':records,'scope':'frozen scientific outputs; host timing is not expected to be identical'}
    (root/'supplement_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
