import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import run_athens_transfer as study

def fixture():
    times = pd.date_range('2026-05-11T12:00Z', periods=120, freq='min')
    return pd.DataFrame(dict(timestamp_utc=times, target='1.1.1.1',
                             avg_ms=30., max_ms=40., loss_pct=0.)), dict(
        start_timestamp_utc='2026-05-11T12:00Z', end_timestamp_utc='2026-05-11T14:00Z')

def test_pilot_excluded_and_missing_bin_not_interpolated():
    raw, meta = fixture()
    raw = raw.drop(index=range(10,15))
    reg, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 1)
    assert not reg.iloc[2].observed
    assert np.isnan(reg.iloc[2].latency_mean_ms)
    episodes = study.make_episodes(reg, '1.1.1.1')
    assert episodes.iloc[0].event == 0
    assert episodes.iloc[0].duration_bins == 2

def test_same_limit_requires_two_bins_and_records_onset():
    raw, meta = fixture()
    raw.loc[10:19, 'loss_pct'] = 5
    reg, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 1)
    first = study.make_episodes(reg, '1.1.1.1').iloc[0]
    assert first.event == 1 and first.duration_bins == 2
    assert first.event_confirmation_time == pd.Timestamp('2026-05-11T12:15Z')

def test_different_limit_violations_do_not_confirm():
    raw, meta = fixture()
    raw.loc[10:14, 'loss_pct'] = 5
    raw.loc[15:19, ['avg_ms', 'max_ms']] = [100., 120.]
    reg, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 1)
    assert study.make_episodes(reg, '1.1.1.1').event.sum() == 0

def test_primary_and_coverage_sensitivity_differ_only_in_observation():
    raw, meta = fixture()
    raw = raw.drop(index=[11,12,13,14])
    a, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 1)
    b, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 3)
    assert a.iloc[2].observed and not b.iloc[2].observed

def test_features_use_no_future_samples():
    raw, meta = fixture()
    a, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 1)
    raw.loc[5:, 'avg_ms'] = 55
    raw.loc[5:, 'max_ms'] = 65
    b, _, _ = study.athens_regular(raw, meta, '1.1.1.1', 1)
    np.testing.assert_array_equal(a.iloc[0][list(study.FEATURES)], b.iloc[0][list(study.FEATURES)])

def test_censor_boundary_is_unknown():
    frame = pd.DataFrame(dict(duration_bins=[2, 2, 4], event=[0, 1, 0]))
    result = study.score(frame, np.array([.5,.5,.5]), 2)
    assert result['known'] == 2 and result['failures'] == 1 and result['unknown'] == 1
