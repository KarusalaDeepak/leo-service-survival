"""Exploratory frozen-model check on complete LENS ping sessions from four sites.

This is a reduced-input external transfer check, not validation of the full
WetLinks model, physical SPACE hazards, spacecraft RF, or EO delivery.
"""

from __future__ import annotations

import hashlib
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_ADAPTER_PATH = next((p for p in (
    SRC / "leo_service_survival/lens_adapter.py",
    ROOT.parent / "src/leo_service_survival/lens_adapter.py",
) if p.is_file()), SRC / "leo_service_survival/lens_adapter.py")
_SPEC = importlib.util.spec_from_file_location("p4_lens_adapter", _ADAPTER_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load LENS adapter: {_ADAPTER_PATH}")
_ADAPTER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ADAPTER)
_PING_REPLY = _ADAPTER._PING_REPLY
_epoch_decimal_to_ns = _ADAPTER._epoch_decimal_to_ns
_list_tar_members = _ADAPTER._list_tar_members
_ping_member_text = _ADAPTER._ping_member_text

DATA = ROOT / "data/external/lens/public_measurement_subset"
_MODEL_REL = "results/athens_common_input_transfer_20261213/frozen_reduced_model.json"
MODEL_PATH = next((p for p in (ROOT / _MODEL_REL, ROOT.parent / "review_20261213" / _MODEL_REL)
                   if p.is_file()), ROOT / _MODEL_REL)
OUT = ROOT / "results/lens_multiregion_external_check_20261221_v3"
SITES = ("brisbane", "ghana", "seattle", "victoria")
HORIZONS = (1, 2, 3, 6, 12)
FEATURES = (
    "latency_mean_ms",
    "latency_max_ms",
    "packet_loss_pct",
    "latency_roll3",
    "loss_roll3",
    "hour_sin",
    "hour_cos",
)
SUMMARY = re.compile(
    r"(?P<sent>\d+) packets transmitted,\s*(?P<received>\d+) received,\s*"
    r"(?P<loss>[0-9.]+)% packet loss,\s*time (?P<duration_ms>\d+)ms"
)
SESSION_START = re.compile(r"(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_session(archive: Path, member: str, site: str) -> tuple[pd.DataFrame, dict]:
    match = SESSION_START.search(Path(member).name)
    if match is None:
        raise ValueError(f"cannot parse session start from {member}")
    start = pd.Timestamp(match.group(1), tz="UTC")
    timestamps_ns: list[int] = []
    raw_sequences: list[int] = []
    rtts: list[float] = []
    summary = None
    with _ping_member_text(
        archive, member, nested_archive=member.endswith(".txt.tar.zst")
    ) as handle:
        for line in handle:
            probe = _PING_REPLY.match(line.strip())
            if probe:
                timestamps_ns.append(_epoch_decimal_to_ns(probe.group("epoch")))
                raw_sequences.append(int(probe.group("seq")))
                rtts.append(float(probe.group("rtt")))
            else:
                candidate = SUMMARY.search(line)
                if candidate:
                    summary = candidate.groupdict()
    if summary is None or not raw_sequences:
        raise ValueError(f"missing complete ping summary or replies: {member}")

    sent = int(summary["sent"])
    received = int(summary["received"])
    duration_s = int(summary["duration_ms"]) / 1000.0
    if received != len(raw_sequences):
        raise ValueError(f"reply count does not match ping summary in {member}")
    seq = np.empty(len(raw_sequences), dtype=np.int64)
    wraps = 0
    previous = None
    for index, raw in enumerate(raw_sequences):
        if previous is not None and previous - raw > 32768:
            wraps += 65536
        seq[index] = raw + wraps
        previous = raw
    order = np.argsort(seq, kind="stable")
    seq = seq[order]
    elapsed = (np.asarray(timestamps_ns, dtype=np.int64) - start.value)[order] / 1e9
    rtts = np.asarray(rtts, dtype=float)[order]
    if seq[0] < 1 or seq[-1] > sent or np.unique(seq).size != len(seq):
        raise ValueError(f"unwrapped sequence is inconsistent with summary in {member}")
    inferred_loss = sent - received
    seq_loss = (seq[0] - 1) + int(np.diff(seq).sum() - (len(seq) - 1)) + (sent - seq[-1])
    if seq_loss != inferred_loss:
        raise ValueError(
            f"sequence gaps ({seq_loss}) disagree with summary losses ({inferred_loss}) in {member}"
        )

    if np.any(np.diff(elapsed) < 0):
        # Replies can be observed out of order. Sorting by sequence gives the
        # stable probe-time order needed to place missing sequence numbers.
        elapsed = np.maximum.accumulate(elapsed)
    # Missing probe times are linearly located between adjacent received
    # sequence numbers. At 5-min aggregation, this assigns boundary gaps
    # without inventing successful packets.
    all_sequence = np.arange(1, sent + 1, dtype=np.int64)
    estimated_time = np.interp(all_sequence, seq, elapsed, left=0.0, right=duration_s)
    bin_index = np.minimum(np.floor(np.clip(estimated_time, 0, duration_s - 1e-9) / 300).astype(int), 11)
    sent_per_bin = np.bincount(bin_index, minlength=12)
    received_per_bin = np.bincount(bin_index[seq - 1], minlength=12)
    loss_per_bin = sent_per_bin - received_per_bin
    if np.any(loss_per_bin < 0):
        raise AssertionError(f"negative inferred packet loss in {member}")
    rtt_sum = np.bincount(bin_index[seq - 1], weights=rtts, minlength=12)
    rtt_max = np.full(12, np.nan)
    for b in range(12):
        values = rtts[bin_index[seq - 1] == b]
        if values.size:
            rtt_max[b] = float(np.max(values))
    rtt_mean = np.divide(
        rtt_sum,
        received_per_bin,
        out=np.full(12, np.nan),
        where=received_per_bin > 0,
    )
    frame = pd.DataFrame(
        {
            "site": site,
            "session": Path(member).name,
            "timestamp": start + pd.to_timedelta(np.arange(12) * 5, unit="min"),
            "sent": sent_per_bin,
            "received": received_per_bin,
            "lost": loss_per_bin,
            "latency_mean_ms": rtt_mean,
            "latency_max_ms": rtt_max,
            "packet_loss_pct": np.divide(
                100 * loss_per_bin,
                sent_per_bin,
                out=np.full(12, np.nan),
                where=sent_per_bin > 0,
            ),
        }
    )
    info = {
        "site": site,
        "session": Path(member).name,
        "start_utc": start.isoformat(),
        "duration_s": duration_s,
        "sent": sent,
        "received": received,
        "loss_pct_summary": float(summary["loss"]),
        "loss_pct_from_sequence": 100 * inferred_loss / sent,
        "unwrapped_sequence_validated": True,
    }
    return frame, info


def episode_from_session(bins: pd.DataFrame) -> dict | None:
    if len(bins) != 12 or bins.sent.le(0).any():
        return None
    latency_bad = bins.latency_mean_ms.gt(80).fillna(False).to_numpy()
    loss_bad = bins.packet_loss_pct.gt(1).to_numpy()
    exceeded_limits = []
    for latency, loss in zip(latency_bad, loss_bad):
        if latency and loss:
            exceeded_limits.append({"latency", "loss"})
        elif latency:
            exceeded_limits.append({"latency"})
        elif loss:
            exceeded_limits.append({"loss"})
        else:
            exceeded_limits.append(set())
    # Start an episode only when the initial 5-min bin is service-usable.
    if exceeded_limits[0]:
        return None
    event_bin = None
    event_cause = None
    for index in range(1, 11):
        persistent = exceeded_limits[index] & exceeded_limits[index + 1]
        if persistent:
            event_bin = index
            event_cause = "joint" if len(persistent) == 2 else next(iter(persistent))
            break
    features = bins.iloc[0].copy()
    latency_roll = bins.latency_mean_ms.rolling(3, min_periods=1).mean().iloc[0]
    loss_roll = bins.packet_loss_pct.rolling(3, min_periods=1).mean().iloc[0]
    hour = bins.timestamp.iloc[0].hour + bins.timestamp.iloc[0].minute / 60
    return {
        "site": str(bins.site.iloc[0]),
        "session": str(bins.session.iloc[0]),
        "start_time": bins.timestamp.iloc[0],
        "duration_bins": 12,
        "event_bin": event_bin,
        "event_cause": event_cause,
        "latency_mean_ms": float(features.latency_mean_ms),
        "latency_max_ms": float(features.latency_max_ms),
        "packet_loss_pct": float(features.packet_loss_pct),
        "latency_roll3": float(latency_roll),
        "loss_roll3": float(loss_roll),
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
    }


def predict_survival(frame: pd.DataFrame, model: dict) -> np.ndarray:
    values = frame[list(model["features"])].to_numpy(float)
    values = np.where(np.isfinite(values), values, np.asarray(model["median"]))
    base = (values - np.asarray(model["mean"])) / np.asarray(model["scale"])
    coefficient = np.asarray(model["coefficient"])[0]
    intercept = float(model["intercept"][0])
    hazards = []
    for step in range(1, max(HORIZONS) + 1):
        time = np.column_stack(
            [np.full(len(frame), step / 12), np.full(len(frame), np.log1p(step))]
        )
        design = np.column_stack([base, time, time[:, :1] * base[:, :1]])
        logits = np.clip(design @ coefficient + intercept, -40, 40)
        hazards.append(np.clip(1.0 / (1.0 + np.exp(-logits)), 1e-8, 0.95))
    return np.cumprod(1 - np.asarray(hazards).T, axis=1)


def binary_auc(event: np.ndarray, risk: np.ndarray) -> float | None:
    """Mann–Whitney AUC, with average ranks for ties; None for one class."""
    event = np.asarray(event, dtype=bool)
    positives = int(event.sum())
    negatives = len(event) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = pd.Series(np.asarray(risk, dtype=float)).rank(method="average").to_numpy()
    return float((ranks[event].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def main() -> None:
    global DATA, MODEL_PATH, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA, help='directory containing the four site archive directories')
    parser.add_argument('--model', type=Path, default=MODEL_PATH, help='frozen seven-input model JSON')
    parser.add_argument('--output', type=Path, required=True, help='new output directory; never replaces existing results')
    parser.add_argument('--verify-against', type=Path, help='published lens_summary directory; checks input hashes and all site/horizon metrics')
    args = parser.parse_args()
    DATA, MODEL_PATH, OUT = args.data.resolve(), args.model.resolve(), args.output.resolve()
    if OUT.exists():
        raise FileExistsError('use a new output directory; retain previous runs')
    archives_by_site = {}
    for site in SITES:
        archives = sorted(p for d in DATA.glob(f'{site}_*') for p in d.glob('*ping*.tar.zst'))
        if len(archives) != 1:
            raise ValueError(f'expected one fixed archive for {site}, found {len(archives)}')
        archives_by_site[site] = archives[0]
    source_hashes = {str(p.relative_to(DATA)): sha256(p) for p in archives_by_site.values()}
    model_hash = sha256(MODEL_PATH)
    if args.verify_against:
        reference_protocol = json.loads((args.verify_against / 'protocol.json').read_text())
        if model_hash != reference_protocol['model_sha256']:
            raise ValueError('frozen model hash differs from published protocol')
        expected_sources = {Path(k).name: v for k, v in reference_protocol['source_sha256'].items()}
        if {Path(k).name: v for k,v in source_hashes.items()} != expected_sources:
            raise ValueError('source archive hashes differ from published protocol')
    OUT.mkdir(parents=True)
    model = json.loads(MODEL_PATH.read_text())
    protocol = {
        "status": "exploratory_retrospective_external_site_check",
        "data_selection": "all available LENS public ping-session members in the four locally acquired site archives",
        "sites": list(SITES),
        "endpoint": "mean RTT >80 ms or packet loss >1% in two adjacent 5-minute bins; same limits as WetLinks",
        "probe_processing": "wrap-aware ICMP sequence counts; sequence gaps are losses; missing probe times linearly placed between received sequence timestamps for 5-minute bin allocation",
        "model": "frozen seven-input WetLinks-trained linear discrete-hazard comparator; no LENS fitting, tuning, or calibration",
        "known_limit": "site archives and outcomes had been inspected in prior coverage audits; not confirmatory or preregistered",
        "interpretation": "regional external transfer check only; not full 16-input model, physical SPACE hazard, or EO RF validation",
        "source_sha256": source_hashes,
        "model_sha256": model_hash,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    sessions = []
    bins_all = []
    for site in SITES:
        archives = sorted(
            archive
            for directory in DATA.glob(f"{site}_*")
            for archive in directory.glob("*ping*.tar.zst")
        )
        if len(archives) != 1:
            raise ValueError(f"expected one fixed archive for {site}, found {len(archives)}")
        archive = archives[0]
        for member in _list_tar_members(archive):
            if not (member.endswith(".txt.tar.zst") or member.endswith(".txt")):
                continue
            try:
                bins, info = read_session(archive, member, site)
            except ValueError as error:
                sessions.append({"site": site, "session": Path(member).name, "status": "excluded", "reason": str(error)})
                continue
            bins_all.append(bins)
            episode = episode_from_session(bins)
            info["status"] = "included" if episode is not None else "excluded"
            info["reason"] = "complete 12-bin session with usable start" if episode is not None else "initial bin not usable or incomplete session"
            sessions.append(info)
            if episode is not None:
                bins.attrs["episode"] = episode

    episodes = [b.attrs["episode"] for b in bins_all if "episode" in b.attrs]
    if not episodes:
        raise RuntimeError("no complete usable-start sessions")
    episode_frame = pd.DataFrame(episodes)
    predictions = predict_survival(episode_frame, model)
    metric_rows = []
    for site in SITES:
        indices = np.flatnonzero(episode_frame.site.to_numpy() == site)
        for horizon in HORIZONS:
            if len(indices) == 0:
                metric_rows.append({"site": site, "horizon_min": 5 * horizon, "episodes": 0, "events": 0})
                continue
            event_bin = episode_frame.iloc[indices].event_bin.to_numpy()
            outcome = np.asarray([1.0 if pd.isna(value) or value > horizon else 0.0 for value in event_bin])
            forecast = predictions[indices, horizon - 1]
            metric_rows.append(
                {
                    "site": site,
                    "horizon_min": 5 * horizon,
                    "episodes": len(indices),
                    "events_by_horizon": int((outcome == 0).sum()),
                    "observed_survival": float(outcome.mean()),
                    "mean_predicted_survival": float(forecast.mean()),
                    "brier": float(np.mean((forecast - outcome) ** 2)),
                    "auc": binary_auc(1 - outcome, 1 - forecast),
                    "inference": "descriptive; site/session dependence; no confidence interval",
                }
            )
    pd.DataFrame(sessions).to_csv(OUT / "session_audit.csv", index=False)
    pd.concat(bins_all, ignore_index=True).to_csv(OUT / "five_minute_bins.csv.gz", index=False)
    episode_frame.to_csv(OUT / "eligible_session_episodes.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(OUT / "site_metrics.csv", index=False)
    manifest = {
        "status": "exploratory_descriptive_transfer_check_completed",
        "site_count": len(SITES),
        "eligible_sessions": int(len(episode_frame)),
        "eligible_sessions_by_site": episode_frame.groupby("site").size().to_dict(),
        "sixty_minute_events_by_site": {
            str(site): int(((episode_frame.site == site) & episode_frame.event_bin.notna()).sum())
            for site in SITES
        },
        "frozen_reduced_input_model": MODEL_PATH.name,
        "model_sha256": sha256(MODEL_PATH),
        "protocol_sha256": sha256(OUT / "protocol.json"),
        "code_sha256": sha256(Path(__file__)),
        "inference": "descriptive only; no campaign-level intervals; sessions are not independent campaigns",
        "scope": "seven-input Internet RTT/loss transfer check only; not full WetLinks predictor, physical hazard calibration, spacecraft RF, or EO mission delivery",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.verify_against:
        expected = pd.read_csv(args.verify_against / 'site_metrics.csv').set_index(['site','horizon_min']).sort_index()
        actual = pd.DataFrame(metric_rows).set_index(['site','horizon_min']).sort_index()
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, atol=1e-12, rtol=1e-12)
        old_manifest = json.loads((args.verify_against / 'manifest.json').read_text())
        for key in ('eligible_sessions','eligible_sessions_by_site','sixty_minute_events_by_site'):
            if manifest[key] != old_manifest[key]:
                raise AssertionError(f'manifest mismatch: {key}')
        report = dict(status='PASSED', source_archives=4, source_hashes_match=True,
            frozen_model_hash_match=True, sessions=len(sessions), eligible_sessions=len(episode_frame),
            site_horizon_rows=len(metric_rows), all_site_horizon_metrics='MATCH',
            counts='MATCH', absolute_tolerance=1e-12, relative_tolerance=1e-12,
            code_sha256=sha256(Path(__file__)), adapter_sha256=sha256(_ADAPTER_PATH),
            output_metrics_sha256=sha256(OUT/'site_metrics.csv'),
            reference_metrics_sha256=sha256(args.verify_against/'site_metrics.csv'),
            scope='Exact archived inputs and frozen model; reproduction, not new independent evidence.')
        (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print("\nSession coverage:")
    print(pd.DataFrame(sessions).groupby(["site", "status"], dropna=False).size().to_string())


if __name__ == "__main__":
    main()
