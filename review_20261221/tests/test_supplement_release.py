import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def test_saved_r59_manifest_and_inputs():
    import hashlib
    root=ROOT/'inputs/r59_validated'
    assert hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()=='84b297c6ff4f5fe9e64eabd672101cbdbd729f5943ae0f9f44239654ca2efb5a'
    manifest=json.loads((root/'manifest.json').read_text())
    for name in ['evaluation_predictions.csv.gz','verified_episode_calendar.csv','metadata_alignment.json']:
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==manifest['output_sha256'][name]

def test_synthetic_same_site_profile_contract():
    profiles=json.loads((ROOT/'inputs/same_site_contact_profiles.json').read_text())
    assert len(profiles)==784
    assert len({p['site'] for p in profiles})==5
    for p in profiles:
        assert len(p['sample_s'])==len(p['elevation_deg'])
        assert p['sample_s'][0]==0 and p['sample_s'][-1]==p['duration_s']
        assert (np.diff(p['sample_s'])>0).all()

def test_standalone_plot(tmp_path):
    import sys
    sys.path.insert(0,str(ROOT/'scripts'))
    from run_l2d2_elevation_pilot import plot_elevation
    target=tmp_path/'plot.pdf'
    plot_elevation(pd.read_csv(ROOT/'results/l2d2_context/elevation_bin_summary.csv'),target)
    assert target.read_bytes().startswith(b'%PDF')

def test_s16_snapshot_cohort():
    root=ROOT.parent/'results/manuscript'
    data=pd.read_csv(root/'wetlinks_model_runtime.csv')
    assert 821 in data.select_dtypes(include='number').to_numpy()
    times=pd.read_csv(root/'online_scoring_scalability.csv')
    np.testing.assert_allclose(times.median_scoring_ms,[30.015041,34.704,76.64424996,270.959042],atol=.001)

def test_comparison_preserves_measured_durations(tmp_path, monkeypatch):
    import sys
    import pytest
    sys.path.insert(0,str(ROOT/'scripts'))
    import verify_supplement_closure as verifier
    monkeypatch.setattr(verifier,'REPO',tmp_path)
    expected=tmp_path/'expected.csv'
    actual=tmp_path/'actual.csv'
    pd.DataFrame([dict(source_file='original.csv',sha256='same-hash',
                       median_burst_duration_seconds=15,runtime_seconds=1)]).to_csv(expected,index=False)
    pd.DataFrame([dict(source_file='alternate.csv',sha256='same-hash',
                       median_burst_duration_seconds=15,runtime_seconds=9)]).to_csv(actual,index=False)
    assert verifier.compare(actual,expected)['status']=='MATCH'
    changed=pd.read_csv(actual)
    changed['median_burst_duration_seconds']=16
    changed.to_csv(actual,index=False)
    with pytest.raises(AssertionError): verifier.compare(actual,expected)
