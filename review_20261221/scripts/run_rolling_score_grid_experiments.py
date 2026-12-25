"""Exploratory rolling-controller score-grid, shape, dose, and action audit.

All comparisons reuse the frozen orbital workloads and hash-assigned WetLinks
episodes. They are controller/simulator sensitivity analyses, not independent
campaigns or spacecraft RF validation.
"""
from __future__ import annotations

import hashlib, json, math, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
PACKAGE = HERE.parents[1]
from review_common import ROOT, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan

OUT = PACKAGE / "results/rolling_score_grid_exploration_20261218_v1"
CONTACTS = POOL = PROFILE = None
METRICS = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")
GRID_STEPS = (150., 300., 450., 600., 900., 1200.)
DOSES = (0., .10, .244, .40)
SEED = 20261218


def build_pool():
    """Reproduce the frozen IPCW assignment weights without importing SciPy."""
    frozen = ROOT / "support/frozen_r61"
    frame = pd.read_csv(frozen / "results/r59_calibration/validated/evaluation_predictions.csv.gz",
                        float_precision="round_trip")
    end = frame[frame.horizon_bins.eq(12)].sort_values("test_row_index").copy()
    duration = end.duration_bins.to_numpy(int); event = end.event.to_numpy(int)
    failed = (event == 1) & (duration <= 12); survived = duration > 12
    known = failed | survived
    # Reverse-KM for the censoring process, using the frozen censor-first tie rule.
    censor_event = 1 - event; at_risk = len(end); g_after = {}; g = 1.
    for t in sorted(set(duration.tolist())):
        n_c = int(((duration == t) & (censor_event == 1)).sum())
        n_all = int((duration == t).sum())
        if at_risk > 0 and n_c: g *= 1. - n_c / at_risk
        g_after[int(t)] = max(g, 1e-3); at_risk -= n_all
    def g_at(t): return g_after[max((u for u in g_after if u <= t), default=min(g_after))] if any(u <= t for u in g_after) else 1.
    weights = np.zeros(len(end), float)
    for i in np.flatnonzero(failed): weights[i] = 1. / g_at(int(duration[i]))
    if survived.any():
        gh = g_at(12)
        weights[survived] = 1. / gh
    pool = end.loc[known].copy()
    pool["sampling_probability"] = weights[known] / weights[known].sum()
    pool["failure"] = (event[known] == 1) & (duration[known] <= 12)
    for name in ("frozen_logistic", "recent_rate", "forward_logistic", "continuous_isotonic"):
        wide = frame.pivot(index="test_row_index", columns="horizon_bins", values=name)
        pool[name + "_curve"] = [tuple(wide.loc[i, range(1, 13)]) for i in pool.test_row_index]
    if len(pool) != 208:
        raise AssertionError(f"Frozen known-outcome pool changed: {len(pool)}")
    return pool.reset_index(drop=True)


def profile_survival(r):
    t = np.asarray(json.loads(r["profile_seconds"]), float)
    gb = np.asarray(json.loads(r["profile_geo_basis"]), float)
    bb = np.asarray(json.loads(r["profile_beam_base"]), float)
    rb = np.asarray(json.loads(r["profile_rain_base"]), float)
    h = np.clip(.001 * gb, 0, .05) + .002 * bb + .005 * rb
    cum = np.r_[0., np.cumsum((h[:-1] + h[1:]) * .5 * np.diff(t))]
    return t, np.exp(-cum)


def eust_ratio(curve_func, duration, step):
    """Relative EUST under the engine convention: S=1 before first boundary."""
    duration = float(duration)
    if duration <= 0: return 1.
    area = min(duration, step)
    left = max(0., duration - step)
    k = 1
    while left > 1e-10:
        width = min(step, left)
        area += width * float(curve_func(k * step))
        left -= width
        k += 1
    return area / duration


def smooth_curve(target_reduction, step, durations, shape="exp", n=12):
    target = 1. - float(target_reduction)
    if target >= 1. - 1e-12:
        return tuple([1.] * n), 0.
    def vals(param):
        if shape == "exp": return lambda t: math.exp(-param * t)
        return lambda t: max(0., 1. - param * t)
    lo, hi = 0., (1e-2 if shape == "exp" else 1. / max(min(durations), 1.))
    def mean_ratio(param): return float(np.mean([eust_ratio(vals(param), d, step) for d in durations]))
    while mean_ratio(hi) > target and hi < 10:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if mean_ratio(mid) > target: lo = mid
        else: hi = mid
    param = (lo + hi) / 2
    return tuple(float(vals(param)(i * step)) for i in range(1, n + 1)), param


def dose_curve(first_boundary_discount, step, n=12):
    """Exponential score curve with an exact discount at its first grid knot."""
    d = float(first_boundary_discount)
    rate = 0. if d <= 0 else -math.log1p(-d) / step
    return tuple(math.exp(-rate * i * step) for i in range(1, n + 1)), rate


def sample_smooth(parameter, shape, step, n=12):
    if shape == "exp": return tuple(math.exp(-parameter * i * step) for i in range(1, n + 1))
    return tuple(max(0., 1. - parameter * i * step) for i in range(1, n + 1))


def build_curves(profile):
    bykey = {str(r["key"]): r for r in profile.to_dict("records")}
    durations = np.asarray([float(r["duration_s"]) for r in bykey.values()], float)
    curves = {}
    for step in GRID_STEPS:
        for r in bykey.values():
            t, s = profile_survival(r)
            curves[(str(r["key"]), step)] = tuple(float(np.interp(i * step, t, s, left=1., right=s[-1])) for i in range(1, 13))
    smooth = {}
    for shape in ("exp", "linear"):
        curve, parameter = smooth_curve(.244, 300., durations, shape)
        smooth[(shape, .244, 300.)] = (curve, parameter)
        smooth[(shape, .244, 600.)] = (sample_smooth(parameter, shape, 600.), parameter)
    for step in (300., 600.):
        for dose in DOSES:
            curve, parameter = dose_curve(dose, step)
            smooth[("exp", dose, step)] = (curve, parameter)
    return bykey, curves, smooth, durations


def make_arm_specs(config_name, spec, assignment, profile_by_key, curves, smooth):
    names = {"geometry", "geometry_cap_300", "space_shuffle_300"}
    if config_name == "anchor":
        names |= {"space_grid_150", "space_grid_300", "space_grid_450", "space_grid_600", "space_grid_900", "space_grid_1200",
                  "space_exp_match_300", "space_linear_match_300", "space_exp_match_600", "space_linear_match_600"}
        for dose in DOSES:
            names.add(f"exp_dose_{dose:.3f}_300")
            names.add(f"exp_dose_{dose:.3f}_600")
    # Only the six grid arms are replicated over the other nine settings.
    else:
        names = {"geometry", "space_grid_150", "space_grid_300", "space_grid_450", "space_grid_600", "space_grid_900", "space_grid_1200"}
    keys = sorted(profile_by_key)
    # Reproducible curve-assignment permutation, stratified by site, mask and
    # 150-s contact-duration band to avoid making duration the shuffled factor.
    grouped = {}
    for key in keys:
        r = profile_by_key[key]
        bucket = (r["site"], int(r["mask"]), int(float(r["duration_s"]) // 150))
        grouped.setdefault(bucket, []).append(key)
    shuffled = {}
    rng = np.random.default_rng(SEED + int(assignment))
    for bucket, members in grouped.items():
        perm = list(members)
        rng.shuffle(perm)
        if len(perm) > 1 and perm == members: perm = perm[1:] + perm[:1]
        shuffled.update(dict(zip(members, perm)))
    out = {}
    for name in sorted(names):
        if name == "geometry": out[name] = ("geometry", 300., "step", {})
        elif name == "geometry_cap_300": out[name] = ("geometry", 300., "step", {"max_chunk_s": 300.})
        elif name.startswith("space_grid_"):
            step = float(name.rsplit("_", 1)[1]); out[name] = ("space", step, "step", {})
        elif name == "space_shuffle_300": out[name] = ("shuffle", 300., "step", {})
        elif name.startswith("space_exp_match_") or name.startswith("space_linear_match_"):
            shape = "exp" if "exp" in name else "linear"; step = float(name.rsplit("_", 1)[1])
            out[name] = (shape, step, "linear", {})
        elif name.startswith("exp_dose_"):
            _, _, dose, step = name.split("_"); out[name] = (f"dose:{float(dose)}", float(step), "linear", {})
    return out, shuffled


def init(contacts, pool, profile):
    global CONTACTS, POOL, PROFILE
    CONTACTS, POOL, PROFILE = contacts, pool, profile
    base.init(contacts, pool)


def simulate_case(task):
    config_name, workload, assignment = task
    cfg = next(c for c in base.CONFIGS if c["name"] == config_name)
    spec = base.make_workload(cfg, workload, CONTACTS)
    arm_specs, shuffled = make_arm_specs(config_name, spec, assignment, PROFILE[0], PROFILE[1], PROFILE[2])
    probabilities = POOL.sampling_probability.to_numpy(float); cumulative = np.cumsum(probabilities); cumulative[-1] = 1.
    profile_by_key = PROFILE[0]; curves = PROFILE[1]; smooth = PROFILE[2]
    profiles_by_key = profile_by_key
    profile_rows = {str(r["key"]): r for r in profiles_by_key.values()}
    space_curve_bykey = {key: curves[(key, 300.)] for key in profile_by_key}
    rows, action_rows, decomp_rows = [], [], []
    for name, (kind, step, interp, options) in arm_specs.items():
        contacts, hidden, chunks_by_job, contacts_by_job = [], {}, {}, {}
        for row in spec["contacts"]:
            key = str(row["key"])
            u = int.from_bytes(hashlib.sha256(f"{assignment}:{key}".encode()).digest()[:8], "big") / 2**64
            ep = POOL.iloc[min(int(np.searchsorted(cumulative, u, side="right")), len(POOL)-1)]
            p = profile_rows[key]
            if kind == "geometry": curve = tuple([1.] * 12)
            elif kind == "space": curve = curves[(key, step)]
            elif kind == "shuffle": curve = space_curve_bykey[shuffled.get(key, key)]
            elif kind in ("exp", "linear"):
                curve = smooth[(kind, .244, step)][0]
            elif kind.startswith("dose:"):
                curve = smooth[("exp", float(kind.split(":",1)[1]), step)][0]
            else: raise ValueError(kind)
            if row["link_eligible"]:
                contacts.append(base.q.PublicContact(key,row["sat"],row["gs"],row["start"],row["end"],row["rate_gb_s"],curve,curve))
                hidden[key] = row["start"] + 300 * int(ep.duration_bins) if ep.failure else math.inf
            else: hidden[key] = row["start"]
        plan = build_public_reservation_plan(spec["tasks"],spec["jobs"],{},contacts,spec["storage"],load=1.,overhead=10.)
        result = engine.simulate(spec["tasks"],spec["jobs"],{},contacts,hidden,spec["storage"],"isotonic",load=1.,overhead=10.,
            capture_actions=True,residual_rate=0.,reservation_plan=plan,reclaim="observed",planner="rolling",forecast=kind!="geometry",
            ack_delay=0.,rolling_options={**options,"step_s":step,"first_boundary_s":step,"interpolation":interp})
        received, done = base.validate(result,spec,contacts,hidden,0.,0.)
        high = {j["id"] for j in spec["jobs"] if j["priority"] >= 8}; total = sum(j["volume"] for j in spec["jobs"]); htotal=sum(j["volume"] for j in spec["jobs"] if j["id"] in high)
        rows.append(dict(config=config_name,workload=workload,assignment=assignment,arm=name,
            completed=len(done),high_completed=len(high & set(done)),delivered_percent=100.*sum(received.values())/total,
            high_delivered_percent=100.*sum(received[j] for j in high)/htotal if htotal else 0.,
            action_count=len(result["actions"]),first_chunk_mean_s=float(np.mean([a[3] for a in result["actions"]])) if result["actions"] else 0.))
        if config_name == "anchor" and name in {"geometry","geometry_cap_300","space_grid_300","space_grid_600","space_exp_match_300","space_linear_match_300"}:
            for start, job, contact, duration in result["actions"]:
                action_rows.append(dict(config=config_name,workload=workload,assignment=assignment,arm=name,
                    start_s=start,job_id=job,contact_key=contact,chunk_s=duration))
                chunks_by_job.setdefault(job, []).append(duration); contacts_by_job.setdefault(job,set()).add(contact)
            jobs = {j["id"]:j for j in spec["jobs"]}
            for job_id, j in jobs.items():
                decomp_rows.append(dict(config=config_name,workload=workload,assignment=assignment,arm=name,job_id=job_id,
                    started=job_id in chunks_by_job,finished=job_id in done,chunk_count=len(chunks_by_job.get(job_id,[])),
                    unique_contacts=len(contacts_by_job.get(job_id,set())),chunk_seconds=json.dumps(chunks_by_job.get(job_id,[])),
                    contact_keys=json.dumps(sorted(contacts_by_job.get(job_id,set())))))
    return rows, action_rows, decomp_rows


def summarize(frame):
    rng = np.random.default_rng(SEED); records=[]
    for config, group in frame.groupby("config"):
        pivot={arm:g.set_index(["workload","assignment"]) for arm,g in group.groupby("arm")}
        if "geometry" not in pivot: continue
        keys=list(pivot["geometry"].index)
        for arm, ag in pivot.items():
            if arm == "geometry": continue
            for metric in METRICS:
                d=np.array([ag.loc[k,metric]-pivot["geometry"].loc[k,metric] for k in keys],float)
                boot=np.mean(d[rng.integers(0,len(d),size=(20000,len(d)))],axis=1)
                records.append(dict(config=config,arm=arm,contrast=f"{arm}-geometry",outcome=metric,mean_difference=float(d.mean()),
                    lo95=float(np.quantile(boot,.025)),hi95=float(np.quantile(boot,.975)),pairs=len(d),
                    interval="pointwise percentile paired bootstrap over workload-assignment pairs; exploratory"))
    return pd.DataFrame(records)


def main(workers=8, limit=None):
    protocol=OUT/"protocol.md"
    if not protocol.exists(): raise FileNotFoundError("Freeze protocol.md before execution")
    results=OUT/("test_results_v2" if limit is not None else "results")
    results.mkdir(exist_ok=True)
    if any(results.iterdir()): raise FileExistsError(f"Output directory is not empty: {results}")
    contacts=pd.read_csv(ROOT/"results/orbit_refresh_20261213/contacts.csv",dtype={"sat":str})
    pool=build_pool()
    profile=pd.read_csv(ROOT/"results/space_measured_bridge_20261216_v2/contact_profiles.csv",dtype={"sat":str})
    bykey={str(r["key"]):r for r in profile.to_dict("records")}
    durations=np.asarray([float(r["duration_s"]) for r in bykey.values()])
    curve_map={}
    for step in GRID_STEPS:
        for key,r in bykey.items():
            t,s=profile_survival(r);curve_map[(key,step)]=tuple(float(np.interp(i*step,t,s,left=1.,right=s[-1])) for i in range(1,13))
    smooth={}
    for shape in ("exp","linear"):
        curve, parameter = smooth_curve(.244,300.,durations,shape)
        smooth[(shape,.244,300.)]=(curve,parameter)
        smooth[(shape,.244,600.)]=(sample_smooth(parameter,shape,600.),parameter)
    for step in (300.,600.):
        for dose in DOSES: smooth[("exp",dose,step)]=(dose_curve(dose,step)[0],dose_curve(dose,step)[1])
    tasks=[]
    for cfg in base.CONFIGS:
        for w in range(7201,7209):
            for a in range(7201,7205): tasks.append((cfg["name"],w,a))
    if limit is not None: tasks = tasks[:int(limit)]
    started=time.perf_counter(); all_rows=[]; all_actions=[]; all_decomp=[]
    args=(contacts,pool,(bykey,curve_map,smooth))
    with mp.get_context("spawn").Pool(workers,initializer=init,initargs=args) as p:
        for i,(rows,action_rows,decomp_rows) in enumerate(p.imap(simulate_case,tasks),1):
            all_rows.extend(rows);all_actions.extend(action_rows);all_decomp.extend(decomp_rows)
            if i%8==0 or i==len(tasks):
                pd.DataFrame(all_rows).to_csv(results/"runs.csv",index=False)
                print(f"{i}/{len(tasks)} paired cases; {len(all_rows)} runs",flush=True)
    frame=pd.DataFrame(all_rows)
    means=frame.groupby(["config","arm"])[list(METRICS)+["action_count","first_chunk_mean_s"]].mean().reset_index()
    means.to_csv(results/"means.csv",index=False)
    summarize(frame).to_csv(results/"paired_pointwise_intervals.csv",index=False)
    pd.DataFrame(all_actions).to_csv(results/"anchor_action_log.csv",index=False)
    decomp=pd.DataFrame(all_decomp);decomp.to_csv(results/"anchor_request_decomposition.csv",index=False)
    if len(decomp):
        summary=decomp.groupby("arm").agg(requests_started=("started","sum"),requests_finished=("finished","sum"),
            chunks=("chunk_count","sum"),contacts_used=("unique_contacts","sum"),started_requests=("started","sum")).reset_index()
        completed=decomp[decomp.finished]
        c=completed.groupby("arm").agg(completed_requests=("finished","sum"),chunks_per_completed_request=("chunk_count","mean"),
            contacts_per_completed_request=("unique_contacts","mean"))
        summary=summary.merge(c,on="arm",how="left")
        summary.to_csv(results/"anchor_decomposition_summary.csv",index=False)
    dump(results/"manifest.json",dict(status="EXECUTED_EXPLORATORY",runs=len(frame),cases=len(tasks),arms_by_config=frame.groupby("config").arm.nunique().to_dict(),
        grid_steps_seconds=list(GRID_STEPS),dose_levels=list(DOSES),workers=workers,elapsed_seconds=time.perf_counter()-started,
        protocol_sha256=sha(protocol),code_sha256=sha(Path(__file__)),engine_sha256=sha(HERE.parent/"review_scheduler.py"),
        outcome_scope="simulator mechanisms only; asynchronous service/contact assignment; no RF or mission validation",
        output_hashes={p.name:sha(p) for p in results.iterdir() if p.is_file()}))
    print(means.to_string(index=False))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=8);parser.add_argument("--limit",type=int,default=None)
    args=parser.parse_args();main(args.workers,args.limit)
