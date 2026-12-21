"""Post-review controls for the SPACE assumed-hazard contact ranking.

These arms isolate (i) a constant 24.4% survival shrink, (ii) shuffled
within-contact elevation order, and (iii) leave-one-hazard-component-out
profiles. All are paired against the frozen SPACE arm on the same generated
workloads, episode assignments, reservations, hidden outcomes and dispatcher.
They are exploratory extensions, not preregistered confirmatory tests.
"""
from __future__ import annotations

import hashlib, json, math, multiprocessing as mp, time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from review_common import ROOT, prediction_pool, dump, sha
import review_scheduler as engine
import run_review_geometry as base
from r58_service_scheduler import build_public_reservation_plan

BRIDGE = ROOT / "scripts/run_space_measured_bridge.py"
import importlib.util
_spec = importlib.util.spec_from_file_location("space_bridge", BRIDGE)
_bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bridge)

OUT = ROOT / "results/space_hazard_controls_20261216_v1"
ARMS = ("space_assumed", "constant_shrink", "shuffled_elevation",
        "without_geometry", "without_beam", "without_rain")
OUTCOMES = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")
PROFILE = CONTACTS = POOL = None


def init(contacts, pool, profile):
    global CONTACTS, POOL, PROFILE
    CONTACTS, POOL, PROFILE = contacts, pool, profile
    threadpool_limits(1)


def curve_from_hazard(seconds, hazard):
    seconds = np.asarray(seconds, float)
    hazard = np.maximum(np.asarray(hazard, float), 0.)
    cum = np.r_[0., np.cumsum((hazard[:-1] + hazard[1:]) * .5 * np.diff(seconds))]
    surv = np.exp(-cum)
    return tuple(float(np.interp(t, seconds, surv, left=1., right=surv[-1]))
                 for t in np.arange(300., 3601., 300.))


def component_curve(row, omit=None):
    t = np.asarray(json.loads(row["profile_seconds"]), float)
    geo = np.asarray(json.loads(row["profile_geo_basis"]), float)
    beam = np.asarray(json.loads(row["profile_beam_base"]), float)
    rain = np.asarray(json.loads(row["profile_rain_base"]), float)
    cfg = _bridge.ASSUMED
    h = np.zeros_like(t)
    if omit != "geometry": h += cfg["alpha_geo"] * geo
    if omit != "beam": h += cfg["alpha_beam"] * beam
    if omit != "rain": h += cfg["alpha_rain"] * rain
    return curve_from_hazard(t, h)


def make_contact_arms(spec, assignment, profile_map, pool):
    probs = pool.sampling_probability.to_numpy(float)
    cumulative = np.cumsum(probs); cumulative[-1] = 1.
    arms = {name: [] for name in ARMS}; hidden = {}
    groups = {}
    for key, row in profile_map.items():
        groups.setdefault((row["site"], int(row["mask"])), []).append(key)
    shuffled_donor = {}
    for group_keys in groups.values():
        ordered = sorted(group_keys)
        if len(ordered) > 1:
            shuffled_donor.update({key: ordered[(i + 1) % len(ordered)] for i, key in enumerate(ordered)})
        else:
            shuffled_donor[ordered[0]] = ordered[0]
    for r in spec["contacts"]:
        u = int.from_bytes(hashlib.sha256(f"{assignment}:{r['key']}".encode()).digest()[:8], "big") / 2**64
        ep = pool.iloc[min(int(np.searchsorted(cumulative, u, side="right")), len(pool)-1)]
        p = profile_map[r["key"]]
        profiles = {
            "space_assumed": tuple(json.loads(p["assumed_curve"])),
            "constant_shrink": tuple([1.-0.2443898] * 12),
            # Reassign a complete, physically smooth SPACE elevation/hazard
            # profile from another contact at the same site and elevation mask.
            "shuffled_elevation": tuple(json.loads(profile_map[shuffled_donor[r["key"]]]["assumed_curve"])),
            "without_geometry": component_curve(p, omit="geometry"),
            "without_beam": component_curve(p, omit="beam"),
            "without_rain": component_curve(p, omit="rain"),
        }
        for name in ARMS:
            c = profiles[name]
            arms[name].append(base.q.PublicContact(r["key"], r["sat"], r["gs"], r["start"], r["end"],
                                                   r["rate_gb_s"], c, c))
        hidden[r["key"]] = (r["start"] + 300 * int(ep.duration_bins)
                             if ep.failure else math.inf)
        if not r["link_eligible"]: hidden[r["key"]] = r["start"]
    eligible = {r["key"] for r in spec["contacts"] if r["link_eligible"]}
    return {a: [c for c in rows if c.key in eligible] for a, rows in arms.items()}, hidden


def simulate_case(args):
    cfg, workload, assignment = args
    spec = base.make_workload(cfg, workload, CONTACTS)
    profile_map = {r["key"]: r for r in PROFILE.to_dict("records")}
    contact_arms, hidden = make_contact_arms(spec, assignment, profile_map, POOL)
    plan = build_public_reservation_plan(spec["tasks"], spec["jobs"], {}, contact_arms["space_assumed"],
                                        spec["storage"], load=1., overhead=10.)
    rows = []
    for arm in ARMS:
        cs = contact_arms[arm]
        result = engine.simulate(spec["tasks"], spec["jobs"], {}, cs, hidden, spec["storage"], "isotonic",
            load=1., overhead=10., capture_actions=True, residual_rate=0., reservation_plan=plan,
            reclaim="observed", planner="rolling", forecast=True, ack_delay=0.)
        received, done = base.validate(result, spec, cs, hidden, 0., 0.)
        hi = {j["id"] for j in spec["jobs"] if j["priority"] >= 8}
        total = sum(j["volume"] for j in spec["jobs"])
        htotal = sum(j["volume"] for j in spec["jobs"] if j["id"] in hi)
        rows.append(dict(scenario=cfg["name"], workload=workload, assignment=assignment, arm=arm,
            completed=len(done), high_completed=len(hi & set(done)),
            delivered_percent=100*sum(received.values())/total,
            high_delivered_percent=100*sum(received[j] for j in hi)/htotal if htotal else 0.,
            changed_first_actions=result.get("phase3", {}).get("changed_first_actions", 0),
            decisions=result.get("phase3", {}).get("decisions", 0),
            action_sha256=hashlib.sha256(json.dumps(result["actions"], sort_keys=True).encode()).hexdigest()))
    return rows


def main(workers=4):
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists(): raise FileExistsError(f"Refusing to overwrite frozen protocol: {protocol_path}")
    protocol = dict(status="EXPLORATORY_EXTENSION_PROTOCOL_FROZEN_BEFORE_RUN", date="2026-12-16",
      arms=list(ARMS), workloads="8 seeds x 4 assignments x 10 orbital configurations",
      paired_controls="All arms share workload, hashed service episode assignment, hidden outcomes, reservations, and CAED/CRR dispatcher.",
      constant_shrink="S(t)=1-0.2443898 at every 300-s bin; 0.2443898 is the previously reported mean SPACE per-contact fractional EUST shortfall.",
      shuffled_elevation="Within each site and elevation-mask group, deterministically rotate complete SPACE survival profiles across contacts; this breaks the contact-to-profile match without introducing within-pass discontinuities.",
      leave_one_out="Recompute SPACE survival after setting one hazard component to zero; other terms and published coefficients unchanged.",
      outcome_family=list(OUTCOMES), inference="Exploratory paired contrasts, 20,000 two-axis bootstrap resamples of workload and assignment; no confirmatory or superiority claim.",
      limitation="Synthetic asynchronous WetLinks-to-orbit assignment; not synchronized RF or independent mission observations.")
    dump(protocol_path, protocol)
    contacts = pd.read_csv(ROOT / "results/orbit_refresh_20261213/contacts.csv", dtype={"sat":str})
    pool = prediction_pool()
    profile = pd.read_csv(ROOT / "results/space_measured_bridge_20261216_v2/contact_profiles.csv", dtype={"sat":str})
    tasks = [(cfg,w,a) for cfg in base.CONFIGS for w in range(7201,7209) for a in range(7201,7205)]
    started=time.perf_counter(); allrows=[]
    with mp.get_context("spawn").Pool(workers, initializer=init, initargs=(contacts,pool,profile)) as pp:
        for i,result in enumerate(pp.imap(simulate_case,tasks)):
            allrows.extend(result)
            if (i+1)%10==0 or i+1==len(tasks):
                pd.DataFrame(allrows).to_csv(OUT/"runs.csv",index=False)
                print(f"{i+1}/{len(tasks)} matched cases, {len(allrows)} arm-runs",flush=True)
    frame=pd.DataFrame(allrows)
    frame.groupby(["scenario","arm"])[list(OUTCOMES)+["changed_first_actions","decisions"]].mean().reset_index().to_csv(OUT/"means.csv",index=False)
    rng=np.random.default_rng(20261216); bootrows=[]
    wide=frame.pivot(index=["scenario","workload","assignment"],columns="arm",values=list(OUTCOMES))
    for scenario in sorted(frame.scenario.unique()):
        sub=wide.loc[scenario]; ws=sorted(set(k[0] for k in sub.index)); ass=sorted(set(k[1] for k in sub.index))
        for arm in ARMS[1:]:
            for metric in OUTCOMES:
                mat=np.array([[sub.loc[(w,a),(metric,arm)]-sub.loc[(w,a),(metric,"space_assumed")]
                               for a in ass] for w in ws])
                draws=np.empty(20000)
                for j in range(len(draws)):
                    wi=rng.integers(0,len(ws),len(ws)); ai=rng.integers(0,len(ass),len(ass))
                    draws[j]=mat[np.ix_(wi,ai)].mean()
                bootrows.append(dict(scenario=scenario,arm=arm,outcome=metric,mean_difference=mat.mean(),
                    lo95=np.quantile(draws,.025),hi95=np.quantile(draws,.975),paired_cases=mat.size))
    pd.DataFrame(bootrows).to_csv(OUT/"paired_contrasts.csv",index=False)
    dump(OUT/"manifest.json",dict(status="EXECUTED",runs=len(frame),cases=len(tasks),elapsed_seconds=time.perf_counter()-started,
      protocol_sha256=sha(protocol_path),results_sha256={n:sha(OUT/n) for n in ("runs.csv","means.csv","paired_contrasts.csv")},
      claim_boundary=protocol["limitation"]))
    print(pd.read_csv(OUT/"means.csv").query("scenario == 'anchor'").to_string(index=False))


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--workers",type=int,default=4)
    main(p.parse_args().workers)
