"""Paths and immutable prediction inputs for the December reviewer experiments."""
from pathlib import Path
import os
import sys
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'support/frozen_r61'
os.environ['PAPER3_CODE_ROOT'] = str(FROZEN / 'support/paper3_reference')
sys.path.insert(0, str(FROZEN / 'scripts'))
sys.path.insert(0, str(FROZEN / 'src'))
# Prefer the new experiment entry points while preserving the old dependencies.
sys.path.insert(0, str(ROOT / 'scripts'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')

def prediction_pool():
    from leo_service_survival.metrics import ipcw_survival_targets
    frame = pd.read_csv(FROZEN / 'results/r59_calibration/validated/evaluation_predictions.csv.gz', float_precision='round_trip')
    end = frame[frame.horizon_bins.eq(12)].sort_values('test_row_index')
    known, target, weight = ipcw_survival_targets(end, 12)
    pool = end[known].copy()
    pool['sampling_probability'] = weight[known] / weight[known].sum()
    pool['failure'] = target[known] == 0
    for name in ('frozen_logistic', 'recent_rate', 'forward_logistic', 'continuous_isotonic'):
        wide = frame.pivot(index='test_row_index', columns='horizon_bins', values=name)
        pool[name + '_curve'] = [tuple(wide.loc[i, range(1, 13)]) for i in pool.test_row_index]
    assert len(pool) == 208
    return pool.reset_index(drop=True)
