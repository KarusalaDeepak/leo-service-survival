"""Post-review common-input transfer experiment; never refit on Athens.

Run --freeze first, then run without it. Original sixteen-input models and
results are untouched. The external archive was previously inspected for
schema/coverage and may have appeared in earlier observational summaries.
"""
import argparse
import datetime as dt
import json
import zipfile
from pathlib import Path

from review_common import ROOT, FROZEN, sha, dump
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from leo_service_survival.data import (
    build_wetlinks_episodes, calendar_block_split, _episodes_from_regular_series,
    _cause_from_row, _time_features,
)
from leo_service_survival.models import DiscreteHazardModel, KaplanMeierModel
from leo_service_survival.metrics import ipcw_survival_targets
from run_all import truncate

OUT = ROOT / 'results/athens_common_input_transfer_20261213'
ARCHIVE = ROOT / 'data/external/validation_candidates_20261213/athens_starlink/7_days_Starlink_measurements_NexaSphere.zip'
WET = ROOT / 'upstream/paper2/data/external/wetlinks_dataset/Preprocessed_Data'
FEATURES = ('latency_mean_ms', 'latency_max_ms', 'packet_loss_pct',
            'latency_roll3', 'loss_roll3', 'hour_sin', 'hour_cos')
HORIZONS = (1, 2, 3, 4, 6, 12)

def specification():
    return dict(
        study='post-review exploratory reduced-input external-site transfer',
        unchanged_sixteen_feature_validation=False, training='original WetLinks training calendar blocks only',
        external_tuning=False, features=list(FEATURES), horizons_bins=list(HORIZONS),
        method='single-risk linear discrete hazard; C=0.1 inherited from frozen baseline configuration',
        comparator='training-only Kaplan-Meier and always-survive persistence',
        endpoint='80 ms mean RTT or 1 percent loss, same limit in two adjacent 5-minute bins',
        minimum_observed_cycles_per_bin=[1, 3], primary_minimum=1,
        primary_target='1.1.1.1', secondary_target='8.8.8.8; same terminal, not independent replication',
        archive_sha256=sha(ARCHIVE),
        wetlinks_inputs={p.name: sha(p) for p in sorted(WET.glob('analysis_data_*.csv'))},
        missing_bins='censor; no interpolation; incomplete all-loss/no-RTT cycles remain unobserved',
        period='metadata start/end; April pilot excluded; partial boundary bins excluded',
        inference='descriptive target-specific IPCW metrics; no independent-campaign CI or superiority test',
        external_selection='dataset selected after manuscript review; prior schema and observational inspection disclosed',
    )

def athens_regular(raw, metadata, target, minimum):
    start, end = (pd.Timestamp(metadata[k]) for k in ('start_timestamp_utc', 'end_timestamp_utc'))
    r = raw.copy()
    r['timestamp'] = pd.to_datetime(r.timestamp_utc, utc=True, errors='raise')
    r = r[r.target.eq(target) & r.timestamp.between(start, end)].copy()
    if r.duplicated(['timestamp', 'target']).any():
        raise ValueError('duplicate target/timestamp rows')
    for c in ('avg_ms', 'max_ms', 'loss_pct'):
        r[c] = pd.to_numeric(r[c], errors='coerce')
    valid = r.avg_ms.ge(0) & r.max_ms.ge(r.avg_ms) & r.loss_pct.between(0, 100)
    r.loc[~valid, ['avg_ms', 'max_ms', 'loss_pct']] = np.nan
    reg = r.set_index('timestamp').resample('5min').agg(
        latency_mean_ms=('avg_ms', 'mean'), latency_max_ms=('max_ms', 'max'),
        packet_loss_pct=('loss_pct', 'mean'), cycles=('avg_ms', 'count')).reset_index()
    # Exclude bins only partly covered by the declared acquisition period.
    reg = reg[(reg.timestamp >= start.ceil('5min')) &
              (reg.timestamp + pd.Timedelta(minutes=5) <= end)].copy()
    reg['observed'] = reg.cycles.ge(minimum) & reg.latency_mean_ms.notna() & reg.packet_loss_pct.notna()
    reg.loc[~reg.observed, ['latency_mean_ms', 'latency_max_ms', 'packet_loss_pct']] = np.nan
    reg['usable'] = reg.observed & reg.latency_mean_ms.le(80) & reg.packet_loss_pct.le(1)
    reg['cause'] = reg.apply(_cause_from_row, axis=1, latency_limit_ms=80, loss_limit_pct=1)
    reg['latency_roll3'] = reg.latency_mean_ms.rolling(3, min_periods=1).mean()
    reg['loss_roll3'] = reg.packet_loss_pct.rolling(3, min_periods=1).mean()
    return _time_features(reg, 'timestamp'), len(r), int((~valid).sum())

def make_episodes(reg, target):
    records = _episodes_from_regular_series(
        reg, site='athens:' + target, timestamp_column='timestamp',
        observed_column='observed', usable_column='usable', cause_column='cause',
        feature_columns=FEATURES, bin_seconds=300, sustained_bad_bins=2, max_gap_bins=1)
    if not records:
        raise ValueError('no evaluable episode starts')
    return truncate(pd.DataFrame(records), 12)

def score(frame, probability, h):
    known, y, w = ipcw_survival_targets(frame, h)
    if not known.any():
        return dict(episodes=len(frame), known=0, failures=0, unknown=len(frame))
    return dict(episodes=len(frame), known=int(known.sum()), failures=int(np.sum(known & (y == 0))),
                unknown=int((~known).sum()), brier=float(np.mean(w*(y-probability)**2)),
                observed=float(w@y/w.sum()), predicted=float(w@probability/w.sum()),
                signed_gap=float(w@(probability-y)/w.sum()), effective_n=float(w.sum()**2/(w@w)),
                auc=float(roc_auc_score(y[known], probability[known], sample_weight=w[known]))
                if len(np.unique(y[known])) == 2 else None)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / 'protocol.json'
    if args.freeze:
        if protocol.exists():
            raise FileExistsError('protocol already frozen')
        dump(protocol, dict(frozen_utc=dt.datetime.now(dt.timezone.utc).isoformat(), specification=specification()))
        print('Protocol frozen before new endpoint/model evaluation.')
        return
    frozen = json.loads(protocol.read_text())
    assert frozen['specification'] == specification(), 'protocol/input change: refuse evaluation'
    if (OUT / 'metrics.csv').exists():
        raise FileExistsError('retain first run; choose a new explicitly versioned experiment for changes')
    full = truncate(build_wetlinks_episodes(WET).frame, 12)
    train, cal, test = calendar_block_split(full)
    # Exclude labels that extend beyond the last training calendar week.
    cutoff = train.start_time.max().normalize() + pd.Timedelta(days=7-train.start_time.max().weekday())
    before = len(train)
    train = train[pd.to_datetime(train.label_resolution_time, utc=True) < cutoff].copy()
    model = DiscreteHazardModel(FEATURES, nonlinear=False, competing=False, linear_c=0.1).fit(train)
    km = KaplanMeierModel().fit(train)
    frozen_model = dict(features=list(FEATURES), median=model.encoder.median_.tolist(),
                        mean=model.encoder.mean_.tolist(), scale=model.encoder.scale_.tolist(),
                        coefficient=model.model_.coef_.tolist(), intercept=model.model_.intercept_.tolist(),
                        classes=model.model_.classes_.tolist(), km_time=km.timeline_, km_survival=km.survival_,
                        training_episodes=len(train), training_events=int(train.event.sum()),
                        training_blocks=sorted(train.calendar_block.unique()), purged_labels=before-len(train),
                        training_cutoff=str(cutoff), calibration_rows_unused=len(cal), wetlinks_test_rows_unused=len(test))
    dump(OUT / 'frozen_reduced_model.json', frozen_model)
    with zipfile.ZipFile(ARCHIVE) as z:
        member = lambda name: next(n for n in z.namelist() if Path(n).name == name)
        metadata = json.loads(z.read(member('metadata.json')))
        raw = pd.read_csv(z.open(member('latency.csv')))
    metrics, coverage, predictions = [], [], []
    for minimum in (1, 3):
        for target in ('1.1.1.1', '8.8.8.8'):
            reg, source_rows, invalid = athens_regular(raw, metadata, target, minimum)
            frame = make_episodes(reg, target)
            curves = {'reduced_linear_hazard': model.predict_survival(frame, HORIZONS),
                      'training_km': km.predict_survival(frame, HORIZONS),
                      'always_survive': np.ones((len(frame), len(HORIZONS)))}
            coverage.append(dict(target=target, minimum_cycles=minimum, source_rows=source_rows,
                                 invalid_cycles=invalid, bins=len(reg), observed_bins=int(reg.observed.sum()),
                                 episodes=len(frame), events=int(frame.event.sum()),
                                 censor_reasons=frame.censor_reason.value_counts().to_dict()))
            for method, curve in curves.items():
                assert np.all(np.diff(curve, axis=1) <= 1e-12)
                for j, h in enumerate(HORIZONS):
                    metrics.append(dict(target=target, minimum_cycles=minimum, method=method,
                                        horizon_minutes=5*h, **score(frame, curve[:, j], h)))
                    for i, row in frame.reset_index(drop=True).iterrows():
                        predictions.append(dict(target=target, minimum_cycles=minimum, method=method,
                                                horizon_minutes=5*h, episode_id=row.episode_id,
                                                start_time=str(row.start_time), duration_bins=int(row.duration_bins),
                                                event=int(row.event), probability=float(curve[i,j])))
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv.gz', index=False)
    dump(OUT/'coverage.json', coverage)
    dump(OUT/'manifest.json', dict(status='EXECUTED', protocol_sha256=sha(protocol),
         code_sha256=sha(__file__), model_sha256=sha(OUT/'frozen_reduced_model.json'),
         metrics_sha256=sha(OUT/'metrics.csv'), original_results_modified=False,
         external_model_fitting=False, external_independent_sites=1, target_independence=False))
    print(pd.DataFrame(metrics).query('minimum_cycles == 1 and horizon_minutes == 60').to_string(index=False))

if __name__ == '__main__':
    main()
