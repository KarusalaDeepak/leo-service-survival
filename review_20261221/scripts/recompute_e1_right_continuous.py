"""Recompute E1 measured-forecast summaries using the E2 action convention.

This is a convention-sensitivity audit only: it reuses the existing contact
set, forecast pool, hash assignments, and inputs. It does not refit a model or
create new measurements.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from review_common import ROOT, prediction_pool, dump, sha

BASE = ROOT / "results/space_measured_bridge_20261216_v2"
OUT = BASE / "e1_right_continuous"
CONTACTS = ROOT / "results/orbit_refresh_20261213/contacts.csv"
STEP = 300.0
LAMBDA = 0.6
ASSIGNMENTS = range(7201, 7205)
TOP_SITES = ("fairbanks", "kiruna", "hyderabad", "canberra")


def metrics(duration: float, curve: tuple[float, ...] | list[float]) -> tuple[float, float, float, float]:
    """Integrate the E2 convention: S=1 before 300 s; S_k after boundary k."""
    duration = max(0.0, float(duration))
    probs = np.clip(np.asarray(curve, dtype=float), 0.0, 1.0)
    eust = isc = 0.0
    left = 0.0
    while left < duration:
        if left < STEP:
            end = min(duration, STEP)
            p = 1.0
        else:
            idx = min(int(left // STEP) - 1, len(probs) - 1)
            end = min(duration, (idx + 2) * STEP)
            p = float(probs[idx])
        width = end - left
        eust += width * p
        isc += width * p * (1 - p)
        left = end
    if duration <= 0:
        drop = 0.0
    elif duration < STEP:
        drop = 0.0
    else:
        idx = min(int(np.ceil(duration / STEP)) - 1, len(probs) - 1)
        drop = 1.0 - float(probs[idx])
    return eust, isc, eust - LAMBDA * isc, drop


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / "contact_metrics.csv"
    if out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite {out_csv}")
    contacts = pd.read_csv(CONTACTS, dtype={"sat": str})
    pool = prediction_pool().set_index("episode_id")
    cumulative = pool.sampling_probability.to_numpy().cumsum()
    cumulative[-1] = 1.0
    rows = []
    for assignment in ASSIGNMENTS:
        for _, contact in contacts.iterrows():
            key = str(contact.key)
            digest = hashlib.sha256(f"{assignment}:{key}".encode()).digest()
            u = int.from_bytes(digest[:8], "big") / 2**64
            ix = min(int(np.searchsorted(cumulative, u, side="right")), len(pool) - 1)
            episode = pool.iloc[ix]
            curve = episode.frozen_logistic_curve
            eust, isc, utility, drop = metrics(float(contact.end - contact.start), curve)
            rows.append({"key": key, "assignment": assignment,
                         "duration_s": float(contact.end - contact.start),
                         "episode_id": str(episode.name), "eust_s": eust,
                         "isc_s": isc, "utility_s": utility,
                         "drop_probability": drop})
    measured = pd.DataFrame(rows)
    measured.to_csv(out_csv, index=False)
    summary = measured.agg({"duration_s": "mean", "eust_s": "mean",
                            "isc_s": "mean", "utility_s": "mean",
                            "drop_probability": "mean"}).to_frame().T
    summary.to_csv(OUT / "summary.csv", index=False)

    candidates = contacts[(contacts["rank"] < 20)
                          & contacts.gs.isin(TOP_SITES)
                          & contacts["mask"].eq(10)].copy()
    candidates = candidates.merge(measured[["key", "assignment", "utility_s"]], on="key")
    candidates["geometry"] = candidates.end - candidates.start
    ranks = []
    for assignment, group in candidates.groupby("assignment"):
        for epoch in np.arange(0, 86400, STEP, dtype=float):
            window = group[(group.start >= epoch) & (group.start < epoch + 1800)]
            if len(window) < 5:
                continue
            x = window.geometry.to_numpy(float)
            y = window.utility_s.to_numpy(float)
            ranks.append({"assignment": int(assignment), "epoch_start_s": epoch,
                          "n_candidates": len(window),
                          "spearman": float(spearmanr(x, y).statistic),
                          "kendall": float(kendalltau(x, y).statistic),
                          "top1_same": bool(window.iloc[int(np.argmax(x))].key
                                            == window.iloc[int(np.argmax(y))].key)})
    rank_frame = pd.DataFrame(ranks)
    rank_frame.to_csv(OUT / "window_metrics.csv", index=False)
    rank_summary = rank_frame.agg({"spearman": "mean", "kendall": "mean",
                                   "top1_same": "mean", "n_candidates": "mean"}).to_frame().T
    rank_summary["windows"] = rank_frame.epoch_start_s.nunique()
    rank_summary["assignment_window_rows"] = len(rank_frame)
    rank_summary.to_csv(OUT / "window_summary.csv", index=False)
    dump(OUT / "protocol.json", {
        "status": "RECOMPUTED_CONVENTION_SENSITIVITY",
        "convention": "E2 right-continuous action curve: S=1 before 300 s; forecast at each bin boundary applies from that boundary onward",
        "scope": "Same TLE contacts, frozen predictions, episode assignment pool and hashes as E1; no refitting or new outcomes",
        "source_sha256": {"contacts": sha(CONTACTS),
                          "contact_profiles": sha(BASE / "contact_profiles.csv")},
        "outputs": [out_csv.name, "summary.csv", "window_metrics.csv", "window_summary.csv"],
    })
    print("Contact summary:\n", summary.to_string(index=False))
    print("Window summary:\n", rank_summary.to_string(index=False))


if __name__ == "__main__":
    main()
