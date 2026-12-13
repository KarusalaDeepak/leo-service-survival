"""Cross fixed shortage patterns with original and IPCW episode assignment."""
import argparse
import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import run_r45_review as base

q = base.q
ARMS = (*q.POLICIES, "recent_rate", "forward_logistic")


def geometry(cs, jobs):
    ready = 1.3*sum(j["volume"] for j in jobs)
    caps = {}
    for c in cs:
        spans = [(max(c.start,j["ready"]), min(c.end,j["deadline"])) for j in jobs if c.sat==j["sat"]]
        caps[c.key] = c.rate_gb_s*base.union_seconds([(a,b) for a,b in spans if a<b])
    legacy,_,_ = base.budget_mask(cs,jobs)
    masks = {"ample":{c.key for c in cs}, "original":legacy}
    for i in range(20):
        keep,total=set(),0.
        for k in sorted(caps,key=lambda k:(q.stable_int(["r47-capacity",i,k]),k)):
            if caps[k]>0 and total+caps[k]<=.9*ready:
                keep.add(k)
                total+=caps[k]
        masks[f"new{i:02}"]=keep
    assert len(set(map(frozenset,masks.values())))==22
    info={k:dict(contacts=len(s),upper_gb=sum(caps[j] for j in sorted(s)),keys=sorted(s)) for k,s in masks.items()}
    assert all(v["upper_gb"]<=.9*ready+1e-9 for k,v in info.items() if k!="ample")
    return masks,info


def assignment(seed, c, weights, residual):
    ident=json.loads(c.key)
    n=len(weights)
    original=q.stable_int([seed,*ident])%n
    u=q.stable_int(["retain",seed,*ident])/2**64
    if u < min(1.,weights[original]*n):
        return original,original
    v=q.stable_int(["resample",seed,*ident])/2**64
    return original,min(n-1,int(np.searchsorted(residual,v,side="right")))


def init(bundle):
    global shared
    shared=bundle
    q.STOP_OFFSET=0


def one(seed):
    tasks,jobs,fixed,storage,cs,masks,rows,weights,residual=shared
    draws=[assignment(seed,c,weights,residual) for c in cs]
    out=[]
    for z,law in enumerate(("uniform","ipcw")):
        catalogs={p:[] for p in ARMS}
        hidden={}
        for c,choices in zip(cs,draws):
            failed,step,frozen,iso,recent,forward=rows[choices[z]]
            hidden[c.key]=c.start+step*300 if failed else float("inf")
            ordinary=replace(c,frozen=frozen,isotonic=iso)
            for p in ARMS:
                catalogs[p].append(ordinary if p in q.POLICIES else
                                   replace(ordinary,isotonic=recent if p=="recent_rate" else forward))
        for pattern,keys in masks.items():
            for p in ARMS:
                keep=[c for c in catalogs[p] if c.key in keys]
                r=q.simulate(tasks,jobs,fixed,keep,hidden,storage,p if p in q.POLICIES else "isotonic",1.3,10)
                out.append((seed,law,pattern,p,r["request_count_completed"],r["goodput"],r["occupied_seconds"]))
    return out


def check_anchors(df):
    orig=q.ROOT/"results"
    scarce=pd.read_csv(orig/"r45_review/runs.csv").rename(columns={"occupied_s":"occupied_seconds"})
    ample=pd.concat([pd.read_csv(orig/f"r{n}_duration_matched_right_edge/runs.csv") for n in (38,39)])
    ample=ample[(ample.load==1.3)&(ample.overhead==10)].rename(columns={"request_count_completed":"completed"})
    for name,ref in (("ample",ample),("original",scarce)):
        cols=["completed","goodput","occupied_seconds"]
        get=lambda x:x.set_index(["seed","policy"]).sort_index()[cols]
        a=get(df[(df.law=="uniform")&(df.pattern==name)])
        b=get(ref)
        assert len(a)==120 and a.index.equals(b.index)
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)


def run(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    pred=q.ROOT/"results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
    overlay=q.r30.PAPER3/"data/external/eos_bench/eos_s1_overlay.json"
    frame,_,_=q.r30.calibrate_and_score(q.r30.load_frozen_predictions(pred))
    frame,_=base.refit(frame,base.tune(frame).iloc[0].c)
    ev=frame[frame.analysis_block.isin(q.r30.EVALUATION_BLOCKS)&frame.horizon_bins.eq(12)].sort_values("test_row_index")
    known,y,w=q.r30.ipcw_survival_targets(ev,12)
    pool=q.r32.add_frozen_curves(frame,12)
    assert list(pool.test_row_index)==list(ev[known].test_row_index) and len(pool)==208 and len(ev)==383
    weights=w[known]/w[known].sum()
    uniform=1./len(pool)
    surplus=np.maximum(weights-uniform,0)
    np.testing.assert_allclose(np.minimum(weights,uniform)+surplus,weights)
    residual=np.cumsum(surplus/surplus.sum())
    residual[-1]=1.
    curves={p:base.curves(frame,p) for p in ("recent_rate","forward_logistic")}
    rows=[(not bool(r.observed_survival_target),int(r.duration_bins),r.curve_frozen_logistic,
           r.curve_temporal_isotonic,curves["recent_rate"][r.test_row_index],
           curves["forward_logistic"][r.test_row_index]) for r in pool.itertuples()]
    x,tasks,jobs,fixed,cs,_=q.make_inputs(overlay,frame,0)
    cs=[replace(c,rate_gb_s=c.rate_gb_s*.0045) for c in cs]
    masks,info=geometry(cs,jobs)
    bundle=(tasks,jobs,fixed,x["storage"],cs,masks,rows,weights,residual)
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=(bundle,)) as proc:
        collected=[]
        for i,part in enumerate(proc.imap(one,range(20))):
            collected.extend(part)
            print("verified engine run for assignment",i,flush=True)
    df=pd.DataFrame(collected,columns=["seed","law","pattern","policy","completed","goodput","occupied_seconds"])
    assert len(df)==5280 and not df.duplicated(["seed","law","pattern","policy"]).any()
    check_anchors(df)
    df.to_csv(out/"runs.csv",index=False)
    means=df.groupby(["pattern","law","policy"],as_index=False)[["completed","goodput"]].mean()
    means.to_csv(out/"pattern_means.csv",index=False)
    summaries=[]
    for (law,),part in means[means.pattern.str.startswith("new")].groupby(["law"]):
        for metric in ("completed","goodput"):
            wide=part.pivot(index="pattern",columns="policy",values=metric)
            for ref in ("edf","frozen"):
                delta=(wide.isotonic-wide[ref])*(100 if metric=="goodput" else 1)
                summaries.append((law,metric,ref,delta.mean(),delta.min(),delta.max(),
                                  int((delta< -1e-10).sum()),int((delta.abs()<=1e-10).sum()),int((delta>1e-10).sum())))
    pd.DataFrame(summaries,columns="law metric reference mean minimum maximum lower tied higher".split()).to_csv(out/"contrasts.csv",index=False)
    manifest=dict(masks=info,uniform_failure_mass=float((1-y[known]).mean()),
                  weighted_failure_mass=float(weights@(1-y[known])),seeds=20,anchors_verified=240,
                  sha256={p.name:q.r31.sha256(p) for p in [pred,overlay,Path(__file__),Path(q.__file__),q.ROOT/"docs/r47_protocol.md"]})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    run(args.output,args.workers)
