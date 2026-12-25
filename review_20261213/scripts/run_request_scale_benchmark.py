"""Post-review queue-size/runtime and process high-water-memory audit.

Uses the frozen orbital contacts and service-episode pool. This is a controlled
simulator benchmark, not an independent mission or hardware validation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
RESULTS = ROOT / "results/queue_scale_20261214"
CONTACTS = ROOT / "results/orbit_refresh_20261213/contacts.csv"
SIZES = (25, 50, 100, 200, 400)
ARMS = ("link_edf", "rolling_nominal", "rolling_isotonic")
REPEATS = (9201, 9202, 9203, 9204, 9205)
STATIONS = ("fairbanks", "kiruna", "hyderabad", "canberra")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_workload_n(cfg, seed, contacts, n):
    """Same generator as the frozen anchor, replacing 100 by n everywhere."""
    rng = np.random.default_rng(seed)
    frame = contacts[(contacts["rank"] < cfg["fleet"])
                     & contacts.gs.isin(STATIONS[:cfg["stations"]])
                     & contacts["mask"].eq(cfg["mask"])].copy()
    sats = sorted(frame.sat.unique())
    rates = dict(zip(sats, rng.choice([.5, 1., 1.5], len(sats))))
    frame["rate_gb_s"] *= frame.sat.map(rates)
    capacity = (frame.assign(capacity=(frame.end - frame.start - 10)
                             * frame.rate_gb_s)
                .groupby("sat").capacity.sum().to_dict())
    tasks, jobs, totals = {}, [], defaultdict(float)
    per_sat = math.ceil(n / len(sats))
    for i in range(n):
        sid = sats[i % len(sats)]
        ready = float(rng.integers(0, 43200))
        deadline = min(86400., ready + cfg["deadline_hours"] * 3600)
        volume = (cfg["load"] * capacity[sid] / per_sat
                  * float(rng.choice([.5, 1., 2.])))
        priority = int(rng.integers(1, 11))
        tid = f"req{i}"
        tasks[tid] = dict(id=tid, priority=priority, deadline=deadline,
                          atoms=[dict(volume=volume)])
        jobs.append(dict(id=tid, task=tid, sat=sid, ready=ready,
                         deadline=deadline, priority=priority, volume=volume))
        totals[sid] += volume
    return dict(tasks=tasks, jobs=jobs, fixed={},
                storage={s: 2. * v for s, v in totals.items()},
                contacts=frame.to_dict("records"), config=cfg,
                workload_seed=seed, load=1.)


def child(n, arm):
    # Imports are delayed until after setting thread limits in the experiment module.
    import run_review_geometry as rg
    from review_common import prediction_pool

    rg.make_workload = lambda cfg, seed, contacts: make_workload_n(cfg, seed, contacts, n)
    all_contacts = pd.read_csv(CONTACTS, dtype={"sat": str})
    cfg = dict(name=f"queue{n}", fleet=20, stations=4, mask=10, load=.5,
               deadline_hours=6, buffer=2., priority="uniform")
    contacts = all_contacts[(all_contacts["rank"] < cfg["fleet"])
                            & all_contacts.gs.isin(STATIONS)
                            & all_contacts["mask"].eq(cfg["mask"])].copy()
    rg.init(contacts, prediction_pool())
    rows = []
    for seed in REPEATS:
        runs, _ = rg.simulate_case((cfg, seed, seed, 0., 0., "ipcw", "replay", [arm]))
        row = runs[0]
        rows.append(dict(n_requests=n, arm=arm, seed=seed,
                         runtime_seconds=row["runtime_seconds"],
                         completed=row["completed"], delivered_percent=row["delivered_percent"]))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB. The target environment is macOS.
    peak_mib = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    print(json.dumps(dict(rows=rows, process_peak_rss_mib=peak_mib,
                          python=sys.version.split()[0], platform=platform.platform())))


def run_parent():
    if RESULTS.exists():
        raise FileExistsError(f"Refusing to overwrite {RESULTS}")
    RESULTS.mkdir(parents=True)
    all_rows, memory = [], []
    for n in SIZES:
        for arm in ARMS:
            proc = subprocess.run([sys.executable, str(HERE), "--child", str(n), arm],
                                  check=True, capture_output=True, text=True,
                                  cwd=HERE.parent)
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            all_rows.extend(result["rows"])
            memory.append(dict(n_requests=n, arm=arm,
                               process_peak_rss_mib=result["process_peak_rss_mib"]))
            print(f"finished N={n}, arm={arm}", flush=True)
    runs = pd.DataFrame(all_rows)
    runs.to_csv(RESULTS / "runs.csv", index=False)
    mem = pd.DataFrame(memory)
    mem.to_csv(RESULTS / "process_peak_memory.csv", index=False)
    summary = (runs.groupby(["n_requests", "arm"])
               .agg(runtime_median_s=("runtime_seconds", "median"),
                    runtime_min_s=("runtime_seconds", "min"),
                    runtime_max_s=("runtime_seconds", "max"),
                    completed_mean=("completed", "mean"),
                    delivered_percent_mean=("delivered_percent", "mean"))
               .reset_index().merge(mem, on=["n_requests", "arm"]))
    summary.to_csv(RESULTS / "summary.csv", index=False)
    source_paths = [
        HERE,
        ROOT / "scripts/run_review_geometry.py",
        ROOT / "scripts/review_scheduler.py",
        ROOT / "scripts/review_rolling_planner.py",
        ROOT / "scripts/review_common.py",
        ROOT / "support/frozen_r61/results/r59_calibration/validated/evaluation_predictions.csv.gz",
    ]
    protocol = dict(
        status="POST_REVIEW_CONTROLLED_SIMULATOR_BENCHMARK",
        date="2026-12-14", sizes=list(SIZES), arms=list(ARMS), repeats=list(REPEATS),
        geometry="Frozen 2026-11-05 generated orbital contacts; anchor 20 satellites, 4 stations, 10-degree mask.",
        offered_load="Per-satellite total nominal offered volume is held approximately fixed as request count increases; individual request volumes shrink with N. This isolates queue bookkeeping/planning size, not increasing total traffic load.",
        service="Same frozen 208-episode measured Internet-service prediction pool, deterministically assigned to contacts; not EO RF observations.",
        memory="Process high-water RSS from resource.getrusage, including interpreter and imported libraries; reported as host-specific process memory, not controller-only allocation.",
        inference="Five paired workload/episode-assignment seeds per size and arm; descriptive medians/ranges, not independent mission confidence intervals.",
        host=platform.platform(), python=sys.version.split()[0],
        inputs={"contacts_sha256": digest(CONTACTS),
                "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths}},
        caveats=["controlled simulation, not operational validation", "single host and one orbital contact set", "per-request task sizes vary with N", "no onboard deadline guarantee"])
    (RESULTS / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child(int(sys.argv[2]), sys.argv[3])
    else:
        run_parent()
