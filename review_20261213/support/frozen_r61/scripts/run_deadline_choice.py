"""New paired workload; see docs/deadline_choice_protocol.md. Run into a new directory."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import run_r38_queue as q
from run_r38_calibration import predict

ROOT = q.ROOT
INPUT = ROOT / "results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
CAL = ROOT / "results/r38_calibration"
PROTOCOL = ROOT / "docs/deadline_choice_protocol.md"
ARMS = (*q.POLICIES, "recent_rate", "forward_logistic")
NAMES = ("frozen_logistic", "temporal_isotonic", "recent_rate", "forward_logistic")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshots():
    frame, _, _ = q.r30.calibrate_and_score(q.r30.load_frozen_predictions(INPUT))
    coeff = pd.read_csv(CAL/"forward_coefficients.csv").set_index("minutes")
    for h, part in frame.groupby("horizon_bins"):
        a = coeff.loc[5*h, ["intercept", "slope"]].to_numpy()
        frame.loc[part.index, "forward_logistic"] = predict(part, None if np.isnan(a).all() else a)
    wide = frame.pivot(index="test_row_index", columns="horizon_bins", values="forward_logistic")
    wide.loc[:, :] = np.minimum.accumulate(wide.to_numpy(), axis=1)
    frame["forward_logistic"] = [wide.at[i,h] for i,h in zip(frame.test_row_index, frame.horizon_bins)]
    ev = frame[frame.analysis_block.isin(q.r30.EVALUATION_BLOCKS)].copy()
    ref = pd.read_csv(CAL/"horizon_scores.csv").set_index(["minutes", "forecast"])
    for h, part in ev.groupby("horizon_bins"):
        _, y, w = q.r30.ipcw_survival_targets(part, h)
        for name in NAMES:
            s = part[name].to_numpy()
            np.testing.assert_allclose([s.mean(), np.mean(w*(y-s)**2)],
                ref.loc[(5*h,name), ["mean","brier"]].to_numpy(), rtol=0, atol=1e-11)
    last = ev[ev.horizon_bins.eq(12)].sort_values("test_row_index")
    keep, y, w = q.r30.ipcw_survival_targets(last, 12)
    last = last[keep]
    weights = w[keep]/sum(w[keep])
    assert len(last)==208 and np.all(y[keep]==last.observed_survival_target.to_numpy())
    scores = [ev.pivot(index="test_row_index", columns="horizon_bins", values=n)
              .sort_index(axis=1).loc[last.test_row_index].to_numpy() for n in NAMES]
    assert all(a.shape==(208,12) and np.isfinite(a).all() for a in scores)
    return last, weights, scores


def run(out):
    last,w,scores = snapshots()
    out.mkdir(parents=True,exist_ok=False)
    paths = [PROTOCOL, Path(__file__), Path(q.__file__), Path(q.r30.__file__),
             ROOT/"scripts/run_r38_calibration.py",ROOT/"src/leo_service_survival/metrics.py",
             INPUT,CAL/"forward_coefficients.csv",CAL/"horizon_scores.csv"]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    q.STOP_OFFSET=0
    curves = [[tuple(v) for v in a] for a in scores]
    ids = last.test_row_index.to_numpy()
    stops = np.where(last.observed_survival_target.eq(1), np.inf, last.duration_bins.to_numpy()*300.)
    design=[]; results=[]
    for batch in range(40):
        geom=np.random.Generator(np.random.PCG64(501000+batch))
        draw=np.random.Generator(np.random.PCG64(601000+batch))
        for request in range(100):
            payload=int(geom.integers(600,791)); slack=int(geom.integers(15,91))
            end=payload+10+slack; rate=.001; amount=payload*rate
            assert payload+10<end<2*(payload+10) and end<900
            ix=draw.choice(len(last),4,replace=True,p=w)
            tasks={"req":{"priority":1,"atoms":[{"volume":amount}]}}
            jobs=[dict(id="q", task="req", sat="s", ready=0, deadline=end, priority=1, volume=amount)]
            cs=[q.PublicContact(str(k),"s",str(k),0,end,rate,curves[0][i],curves[1][i])
                for k,i in enumerate(ix)]
            hidden={c.key:float(stops[i]) for c,i in zip(cs,ix)}
            design.append([batch,request,payload,slack,end,*ids[ix]])
            first_edf=None
            for arm in ARMS:
                cat=(cs if arm in q.POLICIES else
                     [replace(c,isotonic=curves[NAMES.index(arm)][i]) for c,i in zip(cs,ix)])
                r=q.simulate(tasks,jobs,{},cat,hidden,{"s":2.},arm if arm in q.POLICIES else "isotonic",
                             load=1,overhead=10,capture_actions=True)
                actions=r["actions"]
                assert actions and actions[0][0]==0 and r["storage_rejections"]==0
                assert r["released_requests"]==1 and 0<=r["goodput"]<=1+1e-9
                first=actions[0][2]; used=len({a[2] for a in actions})
                if arm=="edf": first_edf=first
                results.append([batch,request,arm,r["request_count_completed"],amount,
                                r["goodput"]*amount,r["occupied_seconds"],first,
                                int(first!=first_edf),used])
    layout=pd.DataFrame(design,columns=["batch","request","payload_s","slack_s","deadline_s",
                                        *[f"episode_receiver_{i}" for i in range(4)]])
    df=pd.DataFrame(results,columns="batch request arm completed requested_gb delivered_gb occupied_s first_receiver different_first receivers_used".split())
    assert len(layout)==4000 and len(df)==24000 and not df.duplicated(["batch","request","arm"]).any()
    layout.to_csv(out/"workloads.csv",index=False)
    df.to_csv(out/"outcomes.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    totals=df.groupby("arm").agg(completions=("completed","sum"),on_time_pct=("completed","mean"),
        requested=("requested_gb","sum"),delivered=("delivered_gb","sum"),
        different_first_pct=("different_first","mean"),max_receivers_tried=("receivers_used","max")).loc[list(ARMS)]
    totals["on_time_pct"]*=100; totals["different_first_pct"]*=100
    totals["volume_pct"]=100*totals.delivered/totals.requested
    totals.to_csv(out/"summary.csv")
    counts=df.groupby(["batch","arm"]).completed.sum().unstack()
    deltas=(counts.isotonic-counts.edf).to_numpy()
    rng=np.random.Generator(np.random.PCG64(701000))
    ci=np.quantile(deltas[rng.integers(0,40,(20000,40))].mean(axis=1),[.025,.975])
    status={"batch_count":40,"request_count":4000,"runs":24000,"difference_per_100":float(deltas.mean()),
            "interval":ci.tolist(),"request_budget_seconds":[int(layout.deadline_s.min()),int(layout.deadline_s.max())],
            "max_distinct_receivers_actually_used":int(df.receivers_used.max()),
            "input_files":hashes,"outputs":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"manifest.json").write_text(json.dumps(status,indent=2)+"\n")
    print(totals.to_string());print(json.dumps({k:v for k,v in status.items() if k not in ("input_files","outputs")}))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);run(p.parse_args().out)
