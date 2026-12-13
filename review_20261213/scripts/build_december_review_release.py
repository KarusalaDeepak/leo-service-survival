"""Allowlisted code/derived-results update. Never stages Git or raw data."""
from review_common import ROOT, dump, sha, prediction_pool
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

SCRIPTS=['run_orbit_refresh.py','acquire_orbit_refresh.py','summarize_orbit_refresh.py','reproduce_december_review.py',
 'run_review_robustness.py','summarize_review_robustness.py','audit_review_math.py',
 'run_athens_transfer.py','acquire_lens_transfer.py','evaluate_lens_transfer.py',
 'summarize_review_experiments.py','build_review_tables.py','build_review_followup_tables.py',
 'build_orbit_refresh_tables.py','build_december_review_release.py']
TESTS=['test_review_math_and_demand.py','test_athens_transfer.py','test_lens_frozen_transfer.py',
 'test_orbit_refresh_contract.py']

def main():
    p=argparse.ArgumentParser();p.add_argument('destination',type=Path);args=p.parse_args()
    dest=args.destination.resolve()
    assert (dest/'review_20261213/README.md').exists(), 'Update existing audited package only'
    completed=json.loads((ROOT/'results/review_robustness_20261213/analysis_manifest.json').read_text())
    assert completed['status']=='EXECUTED' and completed['runs']==3200
    for part, count in [('primary',2560),('sensitivity',864)]:
        assert json.loads((ROOT/'results/orbit_refresh_20261213'/part/'manifest.json').read_text())['runs']==count
    package=dest/'review_20261213';selected=[]
    def copy(relative):
        src=ROOT/relative;target=package/relative
        assert src.is_file() and not src.is_symlink(),src
        assert src.suffix not in ['.tex','.bib','.pdf','.docx','.pptx','.tle','.pkl']
        assert 'predictions.csv' not in src.name and not src.name.endswith('.bins.json')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
        selected.append(str(target.relative_to(dest)))
    for name in SCRIPTS:copy('scripts/'+name)
    for name in TESTS:copy('tests/'+name)
    copy('src/leo_service_survival/lens_adapter.py')
    copy('support/frozen_r61/src/leo_service_survival/lens_adapter.py')
    copy('support/frozen_r61/scripts/run_all.py')
    for module in ['decisions','diagnostics','geometry','reporting']:
        copy(f'support/frozen_r61/src/leo_service_survival/{module}.py')
    for name in ['orbit_refresh_20261213','review_math_audit_20261213','review_robustness_20261213']:
        for path in sorted((ROOT/'results'/name).rglob('*')):
            if path.is_file() and path.suffix in ['.csv','.json','.gz'] and 'smoke' not in path.parts:
                copy(str(path.relative_to(ROOT)))
    for name in ['athens_common_input_transfer_20261213','lens_br_u1_transfer_20261213']:
        for file in ['manifest.json','metrics.csv','protocol.json','coverage.json','session_audit.json','frozen_reduced_model.json']:
            if (ROOT/'results'/name/file).exists():copy(f'results/{name}/{file}')
    for name in ['summary','horizon_followup']:
        for path in sorted((ROOT/'results/orbit_refresh_analysis_20261213'/name).glob('*')):
            if path.is_file() and path.suffix in ['.csv','.json']:
                copy(str(path.relative_to(ROOT)))
    copy('results/orbit_refresh_analysis_20261213/rerun_audit.json')
    for path in (ROOT/'data/external/lens_br_u1_202611_transfer').glob('*.retrieval.json'):
        copy(str(path.relative_to(ROOT)))
    for path in ['data/external/lens_br_u1_202611_transfer/protocol.json',
                 'data/external/celestrak_refresh_20261213/retrieval.json']:
        copy(path)
    # Pin contact-to-public-episode assignments without publishing raw features.
    pool=prediction_pool();cum=np.cumsum(pool.sampling_probability.to_numpy());cum[-1]=1.
    mapping=package/'results/review_robustness_20261213/episode_assignment_indices.csv.gz'
    mapping.parent.mkdir(parents=True,exist_ok=True)
    contacts=[(ROOT/'results/orbit_refresh_20261213/contacts.csv','2026-12-13')]
    contacts += [(x,x.parent.name) for x in sorted((ROOT/'results/review_robustness_20261213').glob('*/contacts.csv')) if x.parent.name!='2026-12-13']
    with gzip.open(mapping,'wt') as out:
        out.write('day,assignment,contact_key,test_row_index\n')
        for path,day in contacts:
            for assignment in range(7201,7221):
                for key in pd.read_csv(path).key:
                    u=int.from_bytes(hashlib.sha256(f'{assignment}:{key}'.encode()).digest()[:8],'big')/2**64
                    ix=min(int(np.searchsorted(cum,u,side='right')),len(pool)-1)
                    out.write(f'{day},{assignment},{key},{int(pool.iloc[ix].test_row_index)}\n')
    selected.append(str(mapping.relative_to(dest)))
    manifest={name:dict(sha256=sha(dest/name),bytes=(dest/name).stat().st_size) for name in sorted(selected)}
    audit=package/'DECEMBER_UPDATE_MANIFEST.json'
    dump(audit,dict(files=manifest,scope='author code, generated orbital requests/contacts/action traces, derived summaries, public-source provenance',
        excluded=['manuscripts','reviewer correspondence','raw telemetry','raw TLE response','private episode prediction rows'],
        raw_tle='checksum and retrieval provenance retained; exact generated contacts bundled; raw source redistribution not asserted',
        no_refit=True))
    print('Allowlisted files:',len(selected),'bytes:',sum(x['bytes'] for x in manifest.values()))

if __name__=='__main__':main()
