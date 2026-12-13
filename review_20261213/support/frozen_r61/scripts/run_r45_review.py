"""Reproduce the capacity-constrained queue and conditional forecast audit."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import run_r38_queue as q
from run_r38_calibration import refit, tune
from run_r39_forecast_controls import curves

FORECASTS = ("frozen_logistic", "temporal_isotonic", "recent_rate", "forward_logistic")


def union_seconds(spans):
    total, end = 0, -float("inf")
    for a,b in sorted(spans):
        total += max(0, b-max(a,end))
        end = max(end,b)
    return total


def budget_mask(contacts, jobs):
    ready = sum(j["volume"] for j in jobs)*1.3
    allowed, capacity = [], 0.
    for c in sorted(contacts, key=lambda c:(q.stable_int(["r45-capacity", c.key]), c.key)):
        spans = [(max(c.start,j["ready"]),min(c.end,j["deadline"])) for j in jobs
                 if j["sat"]==c.sat and max(c.start,j["ready"])<min(c.end,j["deadline"])]
        potential = c.rate_gb_s*union_seconds(spans)
        if potential and capacity+potential<=.9*ready:
            allowed.append(c.key)
            capacity += potential
    return set(allowed), capacity, ready


def audit_landmarks(frame):
    ev = frame[frame.analysis_block.isin(q.r30.EVALUATION_BLOCKS)]
    maps = {name:curves(ev,name) for name in FORECASTS}
    meta = ev[ev.horizon_bins.eq(12)].copy()
    rows = []
    for a in (750,1650,2550):
        end = (a+600)//300
        for ack in (False,True):
            cutoff = (a if ack else a-300)//300
            risk = meta[meta.duration_bins.gt(cutoff)].copy()
            risk.duration_bins -= cutoff
            known,y,w = q.r30.ipcw_survival_targets(risk,end-cutoff)
            for name in FORECASTS:
                values = []
                for i in risk.test_row_index:
                    curve = maps[name][i]
                    contact = q.PublicContact("key","sat","gs",0,3600,1.,curve,curve)
                    state = {"key":{"usable_through":a}} if ack else {}
                    d = q.information_denominator(contact,a,curve,state)
                    assert np.isclose(d,max(1e-6,curve[cutoff-1]))
                    values.append(min(1.,curve[end-1]/d))
                p = np.asarray(values)
                rows.append(dict(minutes=a/60,information="ideal_ack" if ack else "no_alarm",
                                 forecast=name,at_risk=len(y),known=int(known.sum()),
                                 failures=int((known & (y==0)).sum()),predicted=p.mean(),
                                 observed=np.average(y,weights=w),brier=np.mean(w*(y-p)**2)))
    return pd.DataFrame(rows)


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    pred = q.ROOT/"results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
    overlay = q.r30.PAPER3/"data/external/eos_bench/eos_s1_overlay.json"
    base,_,_ = q.r30.calibrate_and_score(q.r30.load_frozen_predictions(pred))
    frame,_ = refit(base,tune(base).iloc[0].c)
    audit_landmarks(frame).to_csv(out/"landmarks.csv",index=False)
    eligible = q.r32.add_frozen_curves(frame,12)
    maps = {name:curves(frame,name) for name in ("recent_rate","forward_logistic")}
    rows,mask0 = [],None
    q.STOP_OFFSET = 0
    for seed in range(20):
        instance,tasks,jobs,fixed,all_contacts,hidden = q.make_inputs(overlay,frame,seed)
        contacts = [replace(c,rate_gb_s=c.rate_gb_s*.0045) for c in all_contacts]
        mask,capacity,ready = budget_mask(contacts,jobs)
        if mask0 is None:
            mask0 = mask
        assert mask==mask0 and len({j["task"] for j in jobs})==59 and capacity < ready
        kept = [c for c in contacts if c.key in mask]
        ids = {c.key:int(q.r30.keyed_episode(seed,tuple(json.loads(c.key)),eligible).test_row_index)
               for c in kept}
        for policy in (*q.POLICIES,*maps):
            choices = ([replace(c,isotonic=maps[policy][ids[c.key]]) for c in kept]
                       if policy in maps else kept)
            r=q.simulate(tasks,jobs,fixed,choices,hidden,instance["storage"],
                         "isotonic" if policy in maps else policy,1.3,10)
            delivered=r["goodput"]*sum(sum(a["volume"] for a in t["atoms"]) for t in tasks.values())*1.3
            assert delivered<=capacity+1e-6 and r["request_count_completed"]<59
            rows.append(dict(seed=seed,policy=policy,completed=r["request_count_completed"],
                             goodput=r["goodput"],delivered_gb=delivered,occupied_s=r["occupied_seconds"]))
        print("assignment",seed,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/"runs.csv",index=False)
    df.groupby("policy")[["completed","goodput","delivered_gb","occupied_s"]].mean().to_csv(out/"means.csv")
    boot=np.random.default_rng(4501).integers(0,20,(20000,20))
    contrasts=[]
    for col in ("completed","goodput"):
        wide=df.pivot(index="seed",columns="policy",values=col)
        for ref in ("frozen","edf"):
            diff=(wide.isotonic-wide[ref]).to_numpy()
            lo,hi=np.quantile(diff[boot].mean(axis=1),[.025,.975])
            contrasts.append(dict(outcome=col,reference=ref,delta=diff.mean(),low=lo,high=hi))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    hashes={p.name:q.r31.sha256(p) for p in (pred,overlay,Path(__file__),q.ROOT/"docs/r45_protocol.md",Path(q.__file__))}
    (out/"manifest.json").write_text(json.dumps(dict(ready_gb=ready,upper_gb=capacity,
        original_contacts=len(all_contacts),kept=len(mask),contact_keys=sorted(mask),sha256=hashes),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
