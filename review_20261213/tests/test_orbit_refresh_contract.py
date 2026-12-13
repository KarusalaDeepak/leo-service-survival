import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_common import ROOT,sha
import pandas as pd
import pytest

def test_controller_protocol_is_unchanged():
    old=json.loads((ROOT/'results/reviewer_experiments_2026-12-13/geometry/protocol.json').read_text())
    new=json.loads((ROOT/'results/orbit_refresh_20261213/protocol.json').read_text())
    for key in ('arms','assignments','configurations','horizon_seconds','inference','primary',
                'radio_budget','sample_step_seconds','sensitivity','sites','workloads'):
        assert old[key]==new[key],key
    assert old['tle_sha256']!=new['tle_sha256']
    assert old['start_utc']!=new['start_utc']

@pytest.mark.skipif(not (ROOT/'data/external/celestrak_refresh_20261213/active.tle').exists()
                   or not (ROOT/'data/external/celestrak_geometry_extension/active.tle').exists(),
                   reason='Raw source snapshots are obtained separately; excluded from code-only release')
def test_new_download_is_not_old_timestamp_relabel():
    root=ROOT/'data/external/celestrak_refresh_20261213'
    r=json.loads((root/'retrieval.json').read_text())
    assert sha(root/'active.tle')==r['sha256']
    assert r['http_status']==200 and r['original_snapshot_replaced'] is False
    assert r['request_start_utc']<r['retrieval_end_utc']
    assert sha(ROOT/'data/external/celestrak_geometry_extension/active.tle')=='db58ce236dc16b87a26bd68c412d137297d5f3cd2ad4d8952aa95bed08bfac3e'

def test_geometry_uses_fresh_selected_elements():
    root=ROOT/'results/orbit_refresh_20261213'
    s=pd.read_csv(root/'satellites.csv')
    c=pd.read_csv(root/'contacts.csv')
    assert len(s)==40 and s.age_days.abs().max()<=14
    assert set(c.sat).issubset(set(s.norad_id))
    assert (c.end>c.start).all()
    assert c.start.ge(0).all() and c.end.le(86400).all()
    a=pd.read_csv(root/'geometry_convergence.csv')
    assert a.coarse.equals(a.fine)
