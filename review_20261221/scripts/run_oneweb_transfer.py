"""Exploratory external transfer from the public January 2025 OneWeb ping trace.

This is deliberately a reduced-input transfer test: the archive has ping RTT,
packet sequence information and terminal AIM/SINR logs, but not WetLinks'
throughput and colocated-weather inputs. It does not validate EO RF or a mission.
The single long ping session is supplied by the user/download step; raw data are
not copied into the paper artifact.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from review_common import ROOT, sha, dump

SCRIPTS = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from leo_service_survival.data import _cause_from_row, _episodes_from_regular_series, _time_features
from leo_service_survival.metrics import ipcw_survival_targets
from run_athens_transfer import FEATURES, HORIZONS, make_episodes, score
from evaluate_lens_transfer import predict_saved

MODEL = ROOT / "results/athens_common_input_transfer_20261213/frozen_reduced_model.json"
WETLINKS = ROOT / "upstream/paper2/data/external/wetlinks_dataset/Preprocessed_Data"
DEFAULT_PING = Path("data/oneweb_extract/202501/ping/202501/ping-oneweb-gw-250107-075911.txt")
DEFAULT_OUT = ROOT / "results/oneweb_jan2025_transfer_20261214_reconciled"
DEFAULT_AIM_DIR = Path("data/oneweb_extract/202501/aim/202501")

LINE = re.compile(
    r"^\[(?P<epoch>[0-9.]+)\]\s+.*icmp_seq=(?P<seq>\d+)"
    r"(?P<tail>.*)$"
)
RTT = re.compile(r"time=(?P<rtt>[0-9.]+)\s*ms", re.I)
SEQ = re.compile(r"icmp_seq=(\d+)")
PING_SUMMARY = re.compile(r"(?P<sent>\d+) packets transmitted,.*time (?P<duration>\d+)ms")


def parse_ping_trace(path: Path, *, interval_seconds: float = 0.1) -> tuple[pd.DataFrame, dict]:
    """Aggregate timestamped ping replies and inferred sequence losses to 5-min bins.

    Missing sequence numbers are assigned to bins by linear interpolation
    between adjacent observed send-time estimates. A returned ICMP error is
    counted as a sent but lost echo probe. Lines without per-record timestamps
    are excluded, so the un-timestamped files in the archive are not mixed in.
    """
    bins: dict[int, dict[str, float]] = defaultdict(
        lambda: {"sent": 0.0, "lost": 0.0, "received": 0.0, "rtt_sum": 0.0, "rtt_max": 0.0}
    )
    previous_seq: int | None = None
    previous_send: float | None = None
    first_seq: int | None = None
    last_seq: int | None = None
    records = 0
    replies = 0
    error_replies = 0
    unparsed = 0
    negative_time_steps = 0
    sequence_total = 0
    observed_times: list[float] = []
    archive_summary: dict | None = None
    missing_by_sequence: dict[int, list[float]] = defaultdict(list)
    out_of_order_corrected = 0
    out_of_order_unmatched = 0

    def add_probe(send_time: float, *, rtt_ms: float | None) -> None:
        key = int(send_time // 300.0)
        b = bins[key]
        b["sent"] += 1
        if rtt_ms is None:
            b["lost"] += 1
        else:
            b["received"] += 1
            b["rtt_sum"] += rtt_ms
            b["rtt_max"] = max(b["rtt_max"], rtt_ms)

    with path.open("r", errors="replace") as handle:
        for line in handle:
            match = LINE.match(line)
            if not match:
                summary_match = PING_SUMMARY.search(line)
                if summary_match:
                    archive_summary = {
                        "transmitted": int(summary_match.group("sent")),
                        "duration_ms": int(summary_match.group("duration")),
                    }
                if "icmp_seq=" in line:
                    unparsed += 1
                continue
            epoch = float(match.group("epoch"))
            seq = int(match.group("seq")) % 65536
            tail = match.group("tail")
            rtt_match = RTT.search(tail)
            rtt_ms = float(rtt_match.group("rtt")) if rtt_match else None
            send_time = epoch - rtt_ms / 1000.0 if rtt_ms is not None else epoch
            records += 1
            replies += int(rtt_ms is not None)
            error_replies += int(rtt_ms is None)
            observed_times.append(send_time)

            if previous_seq is None:
                first_seq = seq
                last_seq = seq
                sequence_total = 1
                add_probe(send_time, rtt_ms=rtt_ms)
            else:
                mod_delta = (seq - previous_seq) % 65536
                if mod_delta == 0:
                    # A duplicate or a full counter-cycle cannot be resolved
                    # from the 16-bit sequence field alone.
                    unparsed += 1
                    continue
                dt = send_time - float(previous_send)
                if dt < 0:
                    # ping prints replies in arrival order; a delayed reply can
                    # therefore appear after a later probe. Count that reply
                    # in its own send-time bin, but do not treat the backward
                    # sequence jump as 65,535 missing probes or move the
                    # chronological anchor backwards.
                    negative_time_steps += 1
                    candidates = missing_by_sequence.get(seq, [])
                    if candidates:
                        nearest = min(range(len(candidates)), key=lambda i: abs(candidates[i] - send_time))
                        inferred_time = candidates[nearest]
                        if abs(inferred_time - send_time) <= 0.01:
                            assigned = bins[int(inferred_time // 300.0)]
                            if assigned["lost"] < 1:
                                raise ValueError("out-of-order reply matched a probe not marked lost")
                            assigned["sent"] -= 1
                            assigned["lost"] -= 1
                            candidates.pop(nearest)
                            add_probe(send_time, rtt_ms=rtt_ms)
                            out_of_order_corrected += 1
                        else:
                            out_of_order_unmatched += 1
                    else:
                        out_of_order_unmatched += 1
                    continue
                expected_delta = max(1, int(round(max(dt, 0.0) / interval_seconds)))
                delta = mod_delta + 65536 * int(round((expected_delta - mod_delta) / 65536))
                delta = max(mod_delta, delta)
                # Timestamp interpolation is used only for missing probes.
                for step in range(1, delta):
                    interp = float(previous_send) + dt * (step / delta)
                    add_probe(interp, rtt_ms=None)
                    missing_by_sequence[(previous_seq + step) % 65536].append(interp)
                add_probe(send_time, rtt_ms=rtt_ms)
                sequence_total += delta
                last_seq = seq
            previous_seq = seq
            previous_send = send_time

    if not bins:
        raise ValueError("no timestamped ICMP records found")
    if archive_summary is None:
        raise ValueError("ping summary trailer missing; cannot audit inferred transmitted count")
    if sequence_total != archive_summary["transmitted"]:
        raise ValueError(
            f"sequence accounting ({sequence_total}) does not match archive summary "
            f"({archive_summary['transmitted']}); refusing to score loss endpoint"
        )
    binned_sent = int(sum(b["sent"] for b in bins.values()))
    binned_received = int(sum(b["received"] for b in bins.values()))
    binned_lost = int(sum(b["lost"] for b in bins.values()))
    if (out_of_order_unmatched or binned_sent != archive_summary["transmitted"]
            or binned_received != replies
            or binned_lost != archive_summary["transmitted"] - replies):
        raise ValueError(
            "five-minute probe accounting failed reconciliation: "
            f"sent={binned_sent}/{archive_summary['transmitted']}, "
            f"received={binned_received}/{replies}, lost={binned_lost}/"
            f"{archive_summary['transmitted']-replies}, unmatched_reorders={out_of_order_unmatched}"
        )
    first_bin, last_bin = min(bins), max(bins)
    index = pd.date_range(
        pd.to_datetime(first_bin * 300, unit="s", utc=True),
        pd.to_datetime(last_bin * 300, unit="s", utc=True),
        freq="5min",
    )
    rows = []
    # This trace reports ten million transmitted probes over 1,005,365.279 s.
    expected_rate = sequence_total / max(observed_times[-1] - observed_times[0], 1.0)
    required_sent = int(np.floor(0.90 * expected_rate * 300.0))
    for stamp in index:
        key = int(stamp.timestamp() // 300)
        b = bins.get(key, {"sent": 0.0, "lost": 0.0, "received": 0.0, "rtt_sum": 0.0, "rtt_max": 0.0})
        sent, received, lost = int(b["sent"]), int(b["received"]), int(b["lost"])
        mean = b["rtt_sum"] / received if received else np.nan
        loss_pct = 100.0 * lost / sent if sent else np.nan
        rows.append({
            "timestamp": stamp,
            "sent": sent,
            "received": received,
            "lost": lost,
            "latency_mean_ms": mean,
            "latency_max_ms": b["rtt_max"] if received else np.nan,
            "packet_loss_pct": loss_pct,
            "observed": sent >= required_sent and (received > 0 or loss_pct > 1.0),
        })
    reg = pd.DataFrame(rows)
    reg.loc[~reg.observed, ["latency_mean_ms", "latency_max_ms", "packet_loss_pct"]] = np.nan
    reg["usable"] = reg.observed & reg.latency_mean_ms.le(80.0) & reg.packet_loss_pct.le(1.0)
    reg["cause"] = reg.apply(_cause_from_row, axis=1, latency_limit_ms=80.0, loss_limit_pct=1.0)
    reg["latency_roll3"] = reg.latency_mean_ms.rolling(3, min_periods=1).mean()
    reg["loss_roll3"] = reg.packet_loss_pct.rolling(3, min_periods=1).mean()
    reg = _time_features(reg, "timestamp")
    audit = {
        "file": str(path),
        "file_sha256": sha(path),
        "timestamped_records": records,
        "successful_echo_replies": replies,
        "icmp_error_replies_counted_as_lost": error_replies,
        "unparsed_or_ambiguous_records": unparsed,
        "negative_send_time_steps": negative_time_steps,
        "out_of_order_replies_reconciled_to_sequence_gaps": out_of_order_corrected,
        "out_of_order_replies_unmatched": out_of_order_unmatched,
        "first_sequence_mod_65536": first_seq,
        "last_sequence_mod_65536": last_seq,
        "inferred_transmitted_probes": sequence_total,
        "archive_reported_transmitted_probes": archive_summary["transmitted"],
        "archive_reported_duration_ms": archive_summary["duration_ms"],
        "first_send_utc": pd.to_datetime(observed_times[0], unit="s", utc=True).isoformat(),
        "last_send_utc": pd.to_datetime(observed_times[-1], unit="s", utc=True).isoformat(),
        "estimated_probe_rate_hz": expected_rate,
        "minimum_probes_per_bin_90pct": required_sent,
        "five_minute_bins": len(reg),
        "observed_bins": int(reg.observed.sum()),
        "insufficient_coverage_bins": int((~reg.observed).sum()),
        "sequence_loss_assignment": "linearly interpolated between chronological reply anchors; delayed out-of-order replies are reclassified from their matched missing sequence slot to received at send time; per-bin totals must match the archive summary",
        "features_present": ["latency_mean_ms", "latency_max_ms", "packet_loss_pct", "latency_roll3", "loss_roll3", "hour_sin", "hour_cos"],
        "features_missing_from_external_archive": ["latency_std_ms", "download_mbps", "upload_mbps", "temperature_c", "humidity_pct", "rain_mm", "wind_mps", "pressure_hpa", "rain_latency_interaction"],
    }
    return reg, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ping-file", type=Path, default=DEFAULT_PING)
    parser.add_argument("--aim-dir", type=Path, default=DEFAULT_AIM_DIR)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--interval-seconds", type=float, default=0.1)
    args = parser.parse_args()
    if not args.ping_file.is_file():
        raise FileNotFoundError(args.ping_file)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.csv", "episodes.csv", "five_minute_coverage.csv", "protocol.json"):
        if (args.outdir / name).exists():
            raise FileExistsError(f"retain first OneWeb evaluation: {args.outdir / name}")

    from leo_service_survival.data import build_wetlinks_episodes, calendar_block_split
    from leo_service_survival.models import KaplanMeierModel, DiscreteHazardModel

    if not MODEL.is_file():
        raise FileNotFoundError(f"frozen WetLinks reduced-feature model missing: {MODEL}")
    if not WETLINKS.is_dir():
        raise FileNotFoundError(f"WetLinks source not found: {WETLINKS}")
    reg, audit = parse_ping_trace(args.ping_file, interval_seconds=args.interval_seconds)
    # Parse only the first four AIM columns: some archive rows contain an
    # unquoted JSON field with commas, so a generic CSV parser shifts columns.
    aim_bins: dict[pd.Timestamp, dict] = {}
    aim_files = 0
    aim_rows = 0
    aim_start = pd.Timestamp(audit["first_send_utc"])
    aim_end = pd.Timestamp(audit["last_send_utc"]) + pd.Timedelta(minutes=5)
    if args.aim_dir.is_dir():
        for aim_path in sorted(args.aim_dir.glob("AIM_355866000274220_2025_01_*.csv")):
            try:
                file_day = int(aim_path.name.split("_")[4])
            except (IndexError, ValueError):
                continue
            if file_day < aim_start.day or file_day > aim_end.day:
                continue
            aim_files += 1
            # C-engine parsing is safe for the first four fields; index_col=False
            # prevents the archive's unquoted JSON commas in the final field
            # from shifting timestamp/SINR/satellite columns.
            aim_frame = pd.read_csv(aim_path, usecols=[0, 1, 3], index_col=False, on_bad_lines="skip")
            aim_frame.columns = ["timestamp", "sinr", "satellite"]
            aim_frame["timestamp"] = pd.to_datetime(
                aim_frame.timestamp, format="%Y-%m-%dT%H:%M:%S.%fZ", utc=True, errors="coerce"
            )
            aim_frame["sinr"] = pd.to_numeric(aim_frame.sinr, errors="coerce")
            aim_frame = aim_frame[aim_frame.timestamp.between(aim_start, aim_end)].copy()
            if aim_frame.empty:
                continue
            aim_frame["bin"] = aim_frame.timestamp.dt.floor("5min")
            grouped = aim_frame.groupby("bin", sort=False).agg(
                sinr_sum=("sinr", "sum"), sinr_n=("sinr", "count"), rows=("timestamp", "size")
            )
            for key, row in grouped.iterrows():
                target = aim_bins.setdefault(key, {"sinr_sum": 0.0, "sinr_n": 0, "satellites": set(), "rows": 0})
                target["sinr_sum"] += float(row.sinr_sum)
                target["sinr_n"] += int(row.sinr_n)
                target["rows"] += int(row.rows)
            for key, satellites in aim_frame.groupby("bin", sort=False).satellite:
                aim_bins[key]["satellites"].update(str(s) for s in satellites.unique() if str(s) != "0")
            aim_rows += len(aim_frame)
    reg["aim_sinr_mean_db"] = [
        aim_bins.get(pd.Timestamp(ts), {}).get("sinr_sum", 0.0) /
        max(1, aim_bins.get(pd.Timestamp(ts), {}).get("sinr_n", 0))
        if aim_bins.get(pd.Timestamp(ts), {}).get("sinr_n", 0) else np.nan
        for ts in reg.timestamp
    ]
    reg["aim_sinr_samples"] = [aim_bins.get(pd.Timestamp(ts), {}).get("sinr_n", 0) for ts in reg.timestamp]
    reg["aim_distinct_satellites"] = [len(aim_bins.get(pd.Timestamp(ts), {}).get("satellites", set())) for ts in reg.timestamp]
    matched_rf = reg[reg.observed & reg.aim_sinr_mean_db.notna()]
    rf_summary = {
        "aim_terminal_id": "355866000274220",
        "aim_files_scanned": aim_files,
        "aim_rows_in_ping_period": aim_rows,
        "five_minute_bins_with_sinr": int(reg.aim_sinr_mean_db.notna().sum()),
        "observed_ping_bins_with_sinr": int(len(matched_rf)),
        "median_sinr_samples_per_matched_bin": float(matched_rf.aim_sinr_samples.median()) if len(matched_rf) else None,
        "distinct_satellite_ids_in_matched_bins": int(len(set().union(*[aim_bins[pd.Timestamp(ts)].get("satellites", set()) for ts in matched_rf.timestamp if pd.Timestamp(ts) in aim_bins]))) if len(matched_rf) else 0,
        "spearman_sinr_vs_mean_rtt": float(matched_rf.aim_sinr_mean_db.corr(matched_rf.latency_mean_ms, method="spearman")) if len(matched_rf) > 2 else None,
        "spearman_sinr_vs_packet_loss": float(matched_rf.aim_sinr_mean_db.corr(matched_rf.packet_loss_pct, method="spearman")) if len(matched_rf) > 2 else None,
        "interpretation": "descriptive same-terminal radio context only; not EO RF, causal attribution, or a model feature",
    }
    records = _episodes_from_regular_series(
        reg,
        site="oneweb-iowa-2025-01",
        timestamp_column="timestamp",
        observed_column="observed",
        usable_column="usable",
        cause_column="cause",
        feature_columns=FEATURES,
        bin_seconds=300,
        sustained_bad_bins=2,
        max_gap_bins=2,
    )
    if not records:
        raise ValueError("the common service endpoint produced no usable episode starts")
    frame = pd.DataFrame(records)
    frame = frame[frame.duration_bins.le(12) | frame.event.eq(1)].copy().reset_index(drop=True)

    # Load, but do not refit, the reduced-input model already trained only on
    # WetLinks. Check byte identity and the exact common feature contract.
    model_record = json.loads(MODEL.read_text())
    if tuple(model_record["features"]) != FEATURES:
        raise ValueError("frozen reduced-feature model contract changed")
    curves = predict_saved(frame, model_record, horizons=HORIZONS)
    metrics = []
    for method, curve in curves.items():
        for j, h in enumerate(HORIZONS):
            metrics.append({"method": method, "horizon_minutes": 5 * h, **score(frame, curve[:, j], h)})

    reg.to_csv(args.outdir / "five_minute_coverage.csv", index=False)
    frame.to_csv(args.outdir / "episodes.csv", index=False)
    pd.DataFrame(metrics).to_csv(args.outdir / "metrics.csv", index=False)
    dump(args.outdir / "ping_audit.json", audit)
    dump(args.outdir / "protocol.json", {
        "status": "EXECUTED_EXPLORATORY_EXTERNAL_TRANSFER",
        "source": "LENS OneWeb January 2025 public archive, Zenodo record 15786348; one Iowa user terminal; CC BY-SA 4.0",
        "model": str(MODEL),
        "model_sha256": sha(MODEL),
        "model_refit_on_external_data": False,
        "model_feature_count": len(FEATURES),
        "full_sixteen_feature_validation": False,
        "endpoint": "mean RTT >80 ms or packet loss >1% in two adjacent five-minute bins; sequence gaps are allocated by interpolated send time and out-of-order replies reconciled to their missing-sequence slots",
        "episode_rule": "shared same-limit persistence episode construction; 60-minute administrative horizon",
        "external_model_selection_or_calibration": False,
        "not_validated": ["EO RF", "mission-linked requests", "scheduler actions", "ground receipts", "independent operator campaign population"],
        "ping_audit": audit,
        "paired_aim_radio_context": rf_summary,
        "episode_count": len(frame),
        "event_count": int(frame.event.sum()),
        "censoring_reasons": frame.censor_reason.value_counts().to_dict(),
        "wetlinks_training_source": str(WETLINKS),
    })
    print("Coverage:", audit)
    print("Paired AIM/SINR context:", rf_summary)
    print("Episodes:", len(frame), "events:", int(frame.event.sum()))
    print(pd.DataFrame(metrics).query("horizon_minutes == 60").to_string(index=False))


if __name__ == "__main__":
    main()
