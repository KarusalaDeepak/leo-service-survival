"""Replay the same queue with a shared-rate curve and forward logistic."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_r38_queue as q
from run_r38_calibration import tune, refit


def curves(frame, name):
    return {int(i): tuple(row) for i, row in frame.pivot(
        index="test_row_index", columns="horizon_bins", values=name
    ).reindex(columns=q.r30.HORIZONS).iterrows()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", type=Path, default=q.ROOT/"results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz")
    p.add_argument("--instance", type=Path, default=q.r30.PAPER3/"data/external/eos_bench/eos_s1_overlay.json")
    p.add_argument("--capacity-profile", choices=("nominal","duration_matched"), required=True)
    p.add_argument("--timing", choices=("right_edge","early_stop"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    q.STOP_OFFSET = 300 if a.timing == "early_stop" else 0
    base, _, _ = q.r30.calibrate_and_score(q.r30.load_frozen_predictions(a.predictions))
    grid = tune(base)
    adjusted, _ = refit(base, grid.iloc[0].c)
    rows = []
    for policy in ("recent_rate", "forward_logistic"):
        expected = curves(adjusted, policy)
        if policy == "recent_rate" and len(set(expected.values())) != 1:
            raise ValueError("recent-rate curve must be episode independent")
        # Reuse the identical forecast-policy code path; only the curve changes.
        surrogate = adjusted.assign(temporal_isotonic=adjusted[policy])
        for seed in range(20):
            instance, tasks, jobs, fixed, contacts, hidden = q.make_inputs(a.instance, surrogate, seed)
            if a.capacity_profile == "duration_matched":
                _, scaffold = q.common_scaffold(instance)
                seconds = [amount/(rate/8) for plan in scaffold
                           for _, _, _, _, rate, amount in plan.deliveries]
                contacts = [replace(c, rate_gb_s=c.rate_gb_s*float(np.median(seconds))/900)
                            for c in contacts]
            for load in (1.,1.3,1.5):
                for overhead in (0,10,30):
                    result = q.simulate(tasks,jobs,fixed,contacts,hidden,instance["storage"],
                                        "isotonic",load,overhead)
                    # Discard internal shadow-comparison fields; these arms
                    # do not redefine frozen/isotonic same-state comparisons.
                    keys = ("request_count_completed","released_requests","priority","goodput",
                            "occupied_seconds","payload_seconds","pre_stop_setup_seconds",
                            "post_stop_seconds","mean_backlog_gb")
                    rows.append(dict(policy=policy, seed=seed, load=load, overhead=overhead,
                                     **{key:result[key] for key in keys}))
            print(policy, seed+1, flush=True)
    pd.DataFrame(rows).to_csv(a.output_dir/"runs.csv",index=False)
    paths = [a.predictions, a.instance, Path(__file__), Path(q.__file__),
             Path(__file__).with_name("run_r38_calibration.py")]
    audit = {"timing":a.timing,"profile":a.capacity_profile,"seeds":20,
             "forward_c":float(grid.iloc[0].c),"rows":len(rows),
             "sha256":{x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                       for x in paths+[a.output_dir/"runs.csv"]}}
    (a.output_dir/"manifest.json").write_text(json.dumps(audit,indent=2)+"\n")

if __name__ == "__main__":
    main()
