"""Paired perfect-stop EDF diagnostic, not an optimal planning oracle."""
from pathlib import Path
from dataclasses import replace
import argparse
import numpy as np
import pandas as pd
import run_r47_selection_patterns as panel

q = panel.q


def capacity(j, cs):
    return sum(c.rate_gb_s*max(0,min(c.end,j["deadline"])-max(c.start,j["ready"]))
               for c in cs if c.sat==j["sat"])


def upper(jobs, cs, load):
    impossible={j["task"] for j in jobs if capacity(j,cs)+1e-7 < j["volume"]*load}
    return len({j["task"] for j in jobs}-impossible)


def run(out, ladder=False):
    out.mkdir(parents=True,exist_ok=False)
    q.STOP_OFFSET=0
    pred=q.ROOT/"results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
    overlay=q.r30.PAPER3/"data/external/eos_bench/eos_s1_overlay.json"
    frame,_,_=q.r30.calibrate_and_score(q.r30.load_frozen_predictions(pred))
    ev=frame[frame.analysis_block.isin(q.r30.EVALUATION_BLOCKS)&frame.horizon_bins.eq(12)].sort_values("test_row_index")
    known,_,w=q.r30.ipcw_survival_targets(ev,12)
    pool=q.r32.add_frozen_curves(frame,12).reset_index(drop=True)
    assert list(pool.test_row_index)==list(ev[known].test_row_index)
    w=w[known]/w[known].sum()
    extra=np.maximum(w-1/len(pool),0); residual=np.cumsum(extra/extra.sum()); residual[-1]=1
    x,tasks,jobs,fixed,cs,_=q.make_inputs(overlay,frame,0)
    cs=[replace(c,rate_gb_s=c.rate_gb_s*.0045) for c in cs]
    masks,_=panel.geometry(cs,jobs)
    stress=float(np.quantile([capacity(j,cs)/j["volume"] for j in jobs],.25))
    masks["offered_load"]=masks["ample"]
    if ladder:
        masks={f"load_{v}":masks["ample"] for v in (2.6,5.2,10.4,20.8)}
    archive=pd.read_csv(q.ROOT/"results/r47_sensitivity/runs.csv").set_index(["seed","law","pattern","policy"])
    rows=[]
    for seed in range(20):
        draws=[panel.assignment(seed,c,w,residual) for c in cs]
        for z,law in enumerate(("uniform","ipcw")):
            full=[]; hidden={}
            for c,pair in zip(cs,draws):
                r=pool.iloc[pair[z]]
                full.append(replace(c,frozen=r.curve_frozen_logistic,isotonic=r.curve_temporal_isotonic))
                hidden[c.key]=float("inf") if r.observed_survival_target else c.start+300*int(r.duration_bins)
            for pattern,keys in masks.items():
                original=[c for c in full if c.key in keys]
                clipped=[replace(c,end=min(c.end,hidden[c.key])) for c in original if hidden[c.key]>c.start]
                load=stress if pattern=="offered_load" else 1.3
                if ladder: load=float(pattern.split("_")[1])
                bound=upper(jobs,clipped,load)
                for policy in ("edf","frozen","isotonic","perfect_stop_edf"):
                    oracle=policy=="perfect_stop_edf"
                    if not ladder and pattern!="offered_load" and not oracle:
                        r=archive.loc[(seed,law,pattern,policy)]
                        n,vol,occ=r.completed,r.goodput,r.occupied_seconds
                    else:
                        r=q.simulate(tasks,jobs,fixed,clipped if oracle else original,hidden,x["storage"],
                                     "edf" if oracle else policy,load,10)
                        if oracle: assert abs(r["post_stop_seconds"])<1e-6
                        n,vol,occ=r["request_count_completed"],r["goodput"],r["occupied_seconds"]
                    assert 0<=n<=bound and 0<=vol<=1+1e-7
                    rows.append((seed,law,pattern,load,policy,n,vol,occ,bound))
    df=pd.DataFrame(rows,columns="seed law pattern load policy completed volume occupied ceiling".split())
    assert len(df)==(640 if ladder else 3680) and not df.duplicated(["seed","law","pattern","policy"]).any()
    df.to_csv(out/"cells.csv",index=False)
    df["panel"]=df.pattern.where(~df.pattern.str.startswith("new"),"additional_20")
    df.groupby(["law","panel","policy"])[["load","completed","volume","occupied","ceiling"]].mean().to_csv(out/"means.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--ladder",action="store_true")
    args=p.parse_args();run(args.output,args.ladder)
