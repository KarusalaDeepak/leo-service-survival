#!/usr/bin/env python3
"""Portable R59 diagnostics from hash-verified bundled derivatives only.

No raw source archive, absolute external path, network, hazard fitting or
metadata reconstruction is required. The original executed analyzer is unchanged.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import importlib.metadata
import numpy as np
import pandas as pd
import analyze_r59_calibration as statistics

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST_SHA256='84b297c6ff4f5fe9e64eabd672101cbdbd729f5943ae0f9f44239654ca2efb5a'
SAVED_INPUTS=('evaluation_predictions.csv.gz','verified_episode_calendar.csv','metadata_alignment.json')
SCIENTIFIC_OUTPUTS=('calibration_diagnostics.csv','reliability_bins.csv','conditional_day_intervals.csv',
                    'reliability_day_intervals.csv','synchronized_day_draws.csv',
                    'day_bootstrap_diagnostics.csv.gz','day_bootstrap_reliability.csv.gz')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_saved_inputs(directory):
    """Authenticate the frozen manifest and its actual bundled input bytes."""
    directory=Path(directory)
    manifest_path=directory/'manifest.json'
    if digest(manifest_path)!=EXPECTED_MANIFEST_SHA256:
        raise ValueError('not the pinned R59 validated source manifest')
    manifest=json.loads(manifest_path.read_text())
    for name in SAVED_INPUTS:
        if digest(directory/name)!=manifest['output_sha256'][name]:
            raise ValueError(f'bundled derivative hash mismatch: {name}')
    for name in ['scripts/analyze_r59_calibration.py','src/leo_service_survival/metrics.py']:
        if digest(ROOT/name)!=manifest['source_sha256'][name]:
            raise ValueError(f'executed statistical helper hash mismatch: {name}')
    if (manifest['bootstrap_draws'],manifest['bootstrap_seed'],manifest['calendar_days'])!=(1000,59059,14):
        raise ValueError('frozen bootstrap settings changed')
    if manifest['methods']!=list(statistics.METHODS) or manifest['bin_edges']!=statistics.EDGES.tolist():
        raise ValueError('frozen methods or bins changed')
    frame=pd.read_csv(directory/'evaluation_predictions.csv.gz',float_precision='round_trip')
    calendar=pd.read_csv(directory/'verified_episode_calendar.csv')
    metadata=json.loads((directory/'metadata_alignment.json').read_text())
    if not metadata.get('aligned_episode_ids') or not metadata.get('aligned_site_calendar') or metadata.get('original_episodes')!=821:
        raise ValueError('original metadata verification not established')
    if len(frame)!=383*12 or frame.duplicated(['test_row_index','horizon_bins']).any():
        raise ValueError('383 unique complete prediction trajectories required')
    if len(calendar)!=821 or calendar.test_row_index.duplicated().any() or calendar.episode_id.duplicated().any():
        raise ValueError('unique verified original calendar required')
    for _,part in frame.groupby('test_row_index'):
        if set(part.horizon_bins)!=set(range(1,13)) or part.episode_id.nunique()!=1 or part.site.nunique()!=1:
            raise ValueError('incomplete or inconsistent episode trajectory')
    for name in statistics.METHODS:
        values=frame[name].to_numpy(float)
        if not np.isfinite(values).all() or ((values<0)|(values>1)).any():raise ValueError('invalid saved probability')
        wide=frame.pivot(index='test_row_index',columns='horizon_bins',values=name).sort_index(axis=1)
        if (np.diff(wide.to_numpy(),axis=1)>1e-12).any():raise ValueError('nonmonotone saved curve')
    joined=frame.merge(calendar[['test_row_index','episode_id','site','as_recorded_day']],
                       on='test_row_index',how='left',validate='many_to_one',suffixes=('','_calendar'))
    if joined.as_recorded_day.isna().any() or not joined.episode_id.eq(joined.episode_id_calendar).all() or not joined.site.eq(joined.site_calendar).all():
        raise ValueError('saved prediction/calendar identity mismatch')
    if joined.as_recorded_day.nunique()!=14 or set(joined.analysis_block)!=set(statistics.EVALUATION):
        raise ValueError('frozen later cohort/day grouping changed')
    return joined.drop(columns=['episode_id_calendar','site_calendar']),manifest


def compare_scientific(actual,reference,expected_hash):
    """Prefer exact bytes; record bounded numeric fallback without hiding it."""
    if digest(actual)==expected_hash:return dict(status='byte_identical',max_absolute_numeric_difference=0.)
    if not Path(reference).exists():raise ValueError(f'nonidentical output and no numeric reference: {Path(actual).name}')
    left=pd.read_csv(actual,float_precision='round_trip');right=pd.read_csv(reference,float_precision='round_trip')
    if list(left.columns)!=list(right.columns) or left.shape!=right.shape:raise ValueError('scientific table shape/column mismatch')
    maximum=0.
    for name in left:
        a,b=left[name],right[name]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            np.testing.assert_allclose(a.to_numpy(float),b.to_numpy(float),rtol=1e-12,atol=1e-10,equal_nan=True)
            finite=np.isfinite(a.to_numpy(float))&np.isfinite(b.to_numpy(float))
            if finite.any():maximum=max(maximum,float(np.max(np.abs(a[finite].to_numpy(float)-b[finite].to_numpy(float)))))
        elif not a.fillna('<MISSING>').equals(b.fillna('<MISSING>')):
            raise ValueError(f'scientific categorical value mismatch: {name}')
    return dict(status='numeric_match_not_byte_identical',max_absolute_numeric_difference=maximum,rtol=1e-12,atol=1e-10)


def run(inputs,output):
    inputs,output=Path(inputs),Path(output)
    if output.exists():raise FileExistsError('unused reproduction output directory required')
    frame,source_manifest=load_saved_inputs(inputs)
    rows,bins=statistics.diagnostic_rows(frame,'all383','pooled')
    cells=sorted(set(zip(frame.site,frame.analysis_block)))
    if len(cells)!=4:raise ValueError('four site-by-block cells required')
    for site,block in cells:
        mask=frame.site.eq(site)&frame.analysis_block.eq(block)
        for part,label,scope in [(frame[mask],f'{site}|{block}','site_block'),
                                 (frame[~mask],f'omit:{site}|{block}','leave_one_cell_out')]:
            rr,_=statistics.diagnostic_rows(part,label,scope);rows.extend(rr)
    for name,column in [('site','site'),('block','analysis_block')]:
        for value in sorted(frame[column].unique()):
            rr,_=statistics.diagnostic_rows(frame[frame[column].ne(value)],f'omit:{value}',f'leave_one_{name}_out');rows.extend(rr)
    summary=pd.DataFrame(rows);reliability=pd.concat(bins,ignore_index=True)
    boot,bootbins,draws=statistics.bootstrap_diagnostics(frame)
    intervals=statistics.conditional_intervals(boot,['minutes','method'],
        ['observed_minus_predicted_weighted','observed_minus_prediction_all','offset_intercept','joint_intercept','slope','ess'])
    bin_intervals=statistics.conditional_intervals(bootbins,['minutes','method','bin_index'],['observed','predicted'])
    output.mkdir(parents=True,exist_ok=False)
    for name,table in [('calibration_diagnostics.csv',summary),('reliability_bins.csv',reliability),
                       ('conditional_day_intervals.csv',intervals),('reliability_day_intervals.csv',bin_intervals)]:
        table.to_csv(output/name,index=False,float_format='%.17g')
    draws.to_csv(output/'synchronized_day_draws.csv',index=False)
    for name,table in [('day_bootstrap_diagnostics.csv.gz',boot),('day_bootstrap_reliability.csv.gz',bootbins)]:
        table.to_csv(output/name,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    for name in SAVED_INPUTS:shutil.copyfile(inputs/name,output/name)
    statistics._plot(reliability,output,bin_intervals)
    comparisons={name:compare_scientific(output/name,inputs/name,source_manifest['output_sha256'][name]) for name in SCIENTIFIC_OUTPUTS}
    comparisons.update({name:dict(status='byte_identical_input_copy') for name in SAVED_INPUTS})
    comparison=dict(status='PASSED',source_manifest_sha256=EXPECTED_MANIFEST_SHA256,
                    scientific_output_count=len(SCIENTIFIC_OUTPUTS),input_copy_count=len(SAVED_INPUTS),comparisons=comparisons,
                    exclusions=['plotPDFtimestamps','newprovenancemanifest','sourceinputlocationlabels'],
                    scope='diagnosticsfromverifiedsavedderivatives;notrawmetadataregenerationorpredictorfitting')
    (output/'reproduction_comparison.json').write_text(json.dumps(comparison,indent=2,allow_nan=False)+'\n')
    manifest=dict(status='REPRODUCED_FROM_BUNDLED_VERIFIED_DERIVATIVES',source_manifest_sha256=EXPECTED_MANIFEST_SHA256,
                  statistical_helper_sha256=digest(Path(statistics.__file__)),reproduction_script_sha256=digest(Path(__file__)),
                  source_input_sha256={name:digest(inputs/name) for name in SAVED_INPUTS},
                  outside_source_archive_required=False,network_required=False,predictor_refitted=False,
                  bootstrap_draws=statistics.BOOTSTRAP_DRAWS,bootstrap_seed=statistics.BOOTSTRAP_SEED,
                  timezone='asrecordedday;notindependentlyverifiedUTC',
                  environment=dict(python=platform.python_version(),**{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','matplotlib']}),
                  output_sha256={p.name:digest(p) for p in sorted(output.iterdir())})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(comparison,indent=2),flush=True)
    return comparison


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=ROOT/'results/r59_calibration/validated')
    parser.add_argument('--output',type=Path,required=True)
    arguments=parser.parse_args();run(arguments.inputs,arguments.output)
