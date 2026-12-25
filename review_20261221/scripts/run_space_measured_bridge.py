"""Controlled SPACE-assumption vs measured-service bridge for Paper 4.

This experiment deliberately keeps three evidence types separate:
orbital geometry from a public TLE snapshot, assumed engineering hazards from
the SPACE model, and Internet-service outcomes from WetLinks.  Pairing the
latter two sources is an offline synthetic assignment, not a synchronized
satellite RF measurement.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/space_measured_bridge_20261216_v2"
sys.path.insert(0, str(ROOT / "scripts"))
import review_common as rc
import run_review_geometry as geom

START = "2026-12-13T00:00:00Z"
TLE = ROOT / "data/external/celestrak_refresh_20261213/active.tle"
ASSUMED = dict(alpha_geo=.001, alpha_beam=.002, alpha_rain=.005,
               lambda_risk=.6, omega_th=1.2, elev_min=.1, elev_max=90.,
               sin_floor=.1, geo_cap=.05, handover_period=15.,
               handover_window=1.5, rain_decay=15.)
RANGES = dict(alpha_geo=(.0005,.002), alpha_beam=(.001,.004),
              alpha_rain=(.003,.008), lambda_risk=(.3,1.))
STEP = 300.0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def survival_metrics(duration: float, curve: tuple[float, ...] | list[float], lam: float):
    """Left-step convention: bin-k survival is held over the preceding 300 s."""
    duration = max(0.0, float(duration))
    eust = isc = 0.0
    left = duration
    for p in curve:
        width = min(STEP, left)
        if width <= 0:
            break
        p = float(np.clip(p, 0, 1))
        eust += width * p
        isc += width * p * (1-p)
        left -= width
    if left > 0 and len(curve)>0:
        p=float(np.clip(curve[-1],0,1)); eust += left*p; isc += left*p*(1-p)
    idx = max(0, min(len(curve)-1, int(math.ceil(duration/STEP)-1))) if len(curve)>0 else 0
    drop = 1-float(curve[idx]) if len(curve)>0 else float("nan")
    return eust, isc, eust-lam*isc, drop


def hazard_curve(elevation: np.ndarray, seconds: np.ndarray, cfg=ASSUMED,
                 epoch_offset_s: float = 0.0):
    clipped = np.clip(elevation, cfg['elev_min'], cfg['elev_max'])
    rate = np.gradient(np.radians(clipped), seconds) * 180/math.pi
    geo_basis = np.abs(rate)/np.maximum(np.sin(np.radians(clipped)),cfg['sin_floor'])
    hgeo = np.clip(cfg['alpha_geo']*geo_basis,0,cfg['geo_cap'])
    # The periodic proxy is tied to orbital-day time; do not restart its phase
    # at each contact.
    near = np.mod(datetime.fromisoformat(START.replace('Z','+00:00')).timestamp()
                  + epoch_offset_s + seconds,
                  cfg['handover_period']) < cfg['handover_window']
    hbeam = cfg['alpha_beam']*near*(np.abs(rate)>cfg['omega_th'])
    hrain = cfg['alpha_rain']*np.exp(-elevation/cfg['rain_decay'])
    h = hgeo+hbeam+hrain
    cum = np.r_[0., np.cumsum((h[:-1]+h[1:])*.5*np.diff(seconds))]
    return np.exp(-cum)


def make_orbital_profiles(contacts=None):
    """Recompute contact-aligned assumed survival from the frozen TLE snapshot."""
    from skyfield.api import EarthSatellite, load, wgs84
    spec_path=ROOT/'src/leo_service_survival/eo_geometry_extension.py'
    import importlib.util
    spec=importlib.util.spec_from_file_location('bridge_geo',spec_path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    entries=module.read_tle(TLE,40)
    ts=load.timescale(builtin=True)
    epoch=ts.from_datetime(datetime.fromisoformat(START.replace('Z','+00:00')))
    coarse=np.arange(0,86401,10,dtype=float); coarse_times=epoch+coarse/86400
    if contacts is None:
        contacts=pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str})
    profiles=[]
    for name,l1,l2 in entries:
        sid=str(int(l1[2:7])); sat=EarthSatellite(l1,l2,name,ts)
        if not contacts.sat.eq(sid).any(): continue
        for site,(lat,lon) in geom.SITES.items():
            subset=contacts[(contacts.sat==sid)&(contacts.gs==site)]
            if subset.empty: continue
            rel=sat-wgs84.latlon(lat,lon)
            el=rel.at(coarse_times).altaz()[0].degrees
            for mask,part in subset.groupby('mask'):
                spans=module.mask_windows(coarse,el,float(mask))
                for i,(a,b) in enumerate(spans):
                    key=f'{sid}:{site}:{int(mask)}:{i}'
                    if key not in set(part.key): continue
                    row=part.loc[part.key.eq(key)].iloc[0]
                    dur=float(row.end-row.start)
                    # Sample each window on 15-s intervals and interpolate the
                    # 10-s geometry used to define its edges.  Endpoints are
                    # included, so non-multiple durations are represented.
                    t=np.arange(0,dur,15.,dtype=float)
                    if len(t)==0 or t[0]!=0:t=np.r_[0.,t]
                    if t[-1] < dur:t=np.r_[t,dur]
                    elev=np.interp(float(row.start)+t,coarse,el)
                    clipped=np.clip(elev,ASSUMED['elev_min'],ASSUMED['elev_max'])
                    rate=np.gradient(np.radians(clipped),t)*180/math.pi
                    geobase=np.abs(rate)/np.maximum(np.sin(np.radians(clipped)),ASSUMED['sin_floor'])
                    beam_base=(np.mod(datetime.fromisoformat(START.replace('Z','+00:00')).timestamp()+float(row.start)+t,
                                      ASSUMED['handover_period'])<ASSUMED['handover_window']) & (np.abs(rate)>ASSUMED['omega_th'])
                    rainbase=np.exp(-elev/ASSUMED['rain_decay'])
                    s=hazard_curve(elev,t,epoch_offset_s=float(row.start))
                    points=np.arange(300.,3601.,300.)
                    scurve=tuple(float(np.interp(x,t,s)) for x in points)
                    eust,isc,u,drop=survival_metrics(dur,scurve,ASSUMED['lambda_risk'])
                    profiles.append(dict(key=key,sat=sid,site=site,mask=int(mask),
                        contact_start_s=float(row.start),
                        duration_s=dur,mid_elevation_deg=float(row.mid_elevation_deg),
                        eust_assumed_s=eust,isc_assumed_s=isc,u_assumed_s=u,
                        drop_assumed=drop,assumed_curve=json.dumps(scurve),
                        profile_seconds=json.dumps(t.tolist()),
                        profile_geo_basis=json.dumps(geobase.tolist()),
                        profile_beam_base=json.dumps(beam_base.astype(float).tolist()),
                        profile_rain_base=json.dumps(rainbase.tolist())))
    out=pd.DataFrame(profiles)
    if len(out)!=len(contacts):
        missing=set(contacts.key)-set(out.key)
        raise RuntimeError(f"profile/contact mismatch: {len(out)} vs {len(contacts)}, missing={len(missing)}")
    return out


def day_bootstrap(values: pd.DataFrame, value_col: str, n=5000, seed=20261216):
    rng=np.random.default_rng(seed)
    days=sorted(values.day.unique())
    if len(days)<2: return (float('nan'),float('nan'),len(days))
    grouped={d:values.loc[values.day.eq(d),value_col].dropna().to_numpy() for d in days}
    estimates=[]
    for _ in range(n):
        chosen=rng.choice(days,size=len(days),replace=True)
        z=np.concatenate([grouped[d] for d in chosen if len(grouped[d])])
        if len(z):estimates.append(float(np.mean(z)))
    return (float(np.quantile(estimates,.025)),float(np.quantile(estimates,.975)),len(days))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        raise FileExistsError(f"Completed results already exist at {OUT}")
    contacts=pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str})
    packaged = ROOT/'inputs/contact_profiles.csv'
    if packaged.exists():
        import shutil
        if sha(packaged) != '2f5061ace2d825d3cd96bd6e97375306e6e6fddbc91532f4c26344fa53e4b76e' or sha(ROOT/'results/orbit_refresh_20261213/contacts.csv') != 'eecd83f61e2e72e9755484887e4a44b687a075a0d543bd6ca19e2c1d1575d48c':
            raise ValueError('Orbital profiles or contact inventory differ from the frozen E1 inputs')
        profile=pd.read_csv(packaged,dtype={'sat':str},float_precision='round_trip')
        shutil.copyfile(packaged,OUT/'contact_profiles.csv')
    else:
        profile=make_orbital_profiles()
        profile.to_csv(OUT/'contact_profiles.csv',index=False)
    predictions=pd.read_csv(rc.FROZEN/'results/r59_calibration/validated/evaluation_predictions.csv.gz')
    cal=pd.read_csv(rc.FROZEN/'results/r59_calibration/validated/verified_episode_calendar.csv')
    pool=rc.prediction_pool()
    # Keep both the frozen logistic (confirmatory model input) and the later
    # isotonic curve (exploratory sensitivity used in the existing orbit run).
    curve_by_id={str(r.episode_id):r for _,r in pool.iterrows()}
    cumulative=pool.sampling_probability.to_numpy().cumsum();cumulative[-1]=1.
    allrows=[]
    for assignment in range(7201,7205):
        for _,c in contacts.iterrows():
            digest=hashlib.sha256(f'{assignment}:{c.key}'.encode()).digest()
            u=int.from_bytes(digest[:8],'big')/2**64
            ix=min(int(np.searchsorted(cumulative,u,side='right')),len(pool)-1)
            ep=pool.iloc[ix]
            row=profile.loc[profile.key.eq(c.key)].iloc[0]
            duration=float(c.end-c.start)
            outputs={'geometry':(duration,0.,duration,0.),
                     'assumed':(row.eust_assumed_s,row.isc_assumed_s,row.u_assumed_s,row.drop_assumed)}
            for method,field in [('measured_frozen','frozen_logistic_curve'),
                                 ('measured_isotonic','continuous_isotonic_curve')]:
                outputs[method]=survival_metrics(duration,getattr(ep,field),ASSUMED['lambda_risk'])
            base=dict(key=c.key,assignment=assignment,sat=c.sat,site=c.gs,mask=c['mask'],
                      duration_s=duration,episode_id=ep.episode_id)
            for method,vals in outputs.items():
                eust,isc,utility,drop=vals
                allrows.append(dict(**base,model=method,eust_s=eust,isc_s=isc,utility_s=utility,
                                    overestimation=(duration-eust)/duration,drop_probability=drop))
    e1=pd.DataFrame(allrows)
    e1=e1.merge(cal[['episode_id','as_recorded_day']],on='episode_id',how='left').rename(columns={'as_recorded_day':'episode_day'})
    e1.to_csv(OUT/'e1_contact_metrics.csv',index=False)
    summary=e1.groupby('model').agg(n=('key','nunique'),duration_mean_s=('duration_s','mean'),
        eust_mean_s=('eust_s','mean'),overestimation_mean=('overestimation','mean'),
        drop_probability_mean=('drop_probability','mean'),utility_mean_s=('utility_s','mean')).reset_index()
    summary.to_csv(OUT/'e1_summary.csv',index=False)
    ranks=[]
    for assignment,g in e1.groupby('assignment'):
        w=g.pivot(index='key',columns='model',values='utility_s')
        # geometric criterion is duration; assumed and measured criterion use U.
        # scipy correlates by position; pivot sorts the contact keys.
        geo=g.drop_duplicates('key').set_index('key').duration_s.loc[w.index]
        for left,right in [('geometry','assumed'),('geometry','measured_frozen'),
                           ('assumed','measured_frozen'),('assumed','measured_isotonic')]:
            x=geo if left=='geometry' else w[left]
            y=geo if right=='geometry' else w[right]
            ranks.append(dict(assignment=assignment,left=left,right=right,
                spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic)))
    pd.DataFrame(ranks).to_csv(OUT/'e1_rank_correlations.csv',index=False)
    # 14 synchronized days are available.  Bootstrap the 383 episode-level
    # 420-s EUST summaries by recorded day (the same conditional convention as
    # the frozen calibration artifact).  A 14-day block-length bootstrap would
    # have only one block and is therefore not estimable.
    measured=e1[e1.model.eq('measured_frozen')].copy()
    episode_curves=predictions[predictions.horizon_bins.eq(12)].merge(
        cal[['episode_id','as_recorded_day']],on='episode_id',how='left')
    episode_rows=[]
    for _,ep in episode_curves.iterrows():
        # Reconstruct all 12 ordered predictions for this episode.
        curve_rows=predictions[predictions.test_row_index.eq(ep.test_row_index)].sort_values('horizon_bins')
        curve=curve_rows.frozen_logistic.to_numpy()
        eu,isc,u,drop=survival_metrics(420.,curve,ASSUMED['lambda_risk'])
        episode_rows.append(dict(episode_id=ep.episode_id,day=ep.as_recorded_day,
                                 eust_s=eu,utility_s=u,isc_s=isc,drop_probability=drop))
    episode_summary=pd.DataFrame(episode_rows)
    episode_summary.to_csv(OUT/'e5_episode_eust_at_420s.csv',index=False)
    intervals=[]
    for metric in ['eust_s','utility_s','overestimation','drop_probability']:
        frame=episode_summary if metric!='overestimation' else episode_summary.assign(
            overestimation=1-episode_summary.eust_s/420.)
        lo,hi,nd=day_bootstrap(frame.rename(columns={'day':'day'}),metric)
        intervals.append(dict(model='measured_frozen',horizon_s=420,metric=metric,lo95=lo,hi95=hi,
                               resampled_calendar_days=nd,interpretation='conditional as-recorded-day bootstrap; not a 14-day block or campaign interval'))
    # SPACE coefficient ranges are uniform scenario draws, not probability
    # distributions learned from failure observations.
    rng=np.random.default_rng(16122026)
    coeff=[]
    for draw in range(1000):
        cfg=ASSUMED.copy()
        for k,(lo,hi) in RANGES.items():cfg[k]=float(rng.uniform(lo,hi))
        coeff.append(cfg)
    # Monte Carlo sensitivity over the legacy Table-IV coefficient ranges.
    # Uniform draws are a transparent scenario distribution, not posterior
    # uncertainty or fitted physical failure rates.
    coeff_frame=pd.DataFrame(coeff)
    decoded=[(float(p.contact_start_s),np.asarray(json.loads(p.profile_seconds),float),
              np.asarray(json.loads(p.profile_geo_basis),float),
              np.asarray(json.loads(p.profile_beam_base),float),
              np.asarray(json.loads(p.profile_rain_base),float))
             for p in profile.itertuples(index=False)]
    scenario_rows=[]
    for draw,cfg in coeff_frame.iterrows():
        means=[]
        for offset,t,gb,bb,rb in decoded:
            rate_h=np.clip(cfg.alpha_geo*gb,0,ASSUMED['geo_cap'])+cfg.alpha_beam*bb+cfg.alpha_rain*rb
            cum=np.r_[0.,np.cumsum((rate_h[:-1]+rate_h[1:])*.5*np.diff(t))]
            sv=np.exp(-cum)
            eu=float(np.trapz(sv,x=t));ic=float(np.trapz(sv*(1-sv),x=t))
            means.append((eu,eu-cfg.lambda_risk*ic))
        z=np.asarray(means)
        scenario_rows.append(dict(draw=int(draw),mean_eust_s=float(z[:,0].mean()),
                                  mean_utility_s=float(z[:,1].mean())))
    scen=pd.DataFrame(scenario_rows)
    scen.to_csv(OUT/'space_coefficient_scenario_metrics.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'e5_uncertainty_limits.csv',index=False)
    coeff_frame.to_csv(OUT/'space_coefficient_scenarios.csv',index=False)
    limits=[]
    for metric in ['mean_eust_s','mean_utility_s']:
        limits.append(dict(model='SPACE_assumed_hazard',metric=metric,
            lo95=float(scen[metric].quantile(.025)),hi95=float(scen[metric].quantile(.975)),
            interpretation='2.5-97.5% coefficient-range scenario quantiles; not a confidence interval'))
    pd.DataFrame(limits).to_csv(OUT/'e5_space_scenario_ranges.csv',index=False)
    protocol=dict(status='EXECUTED_OFFLINE_COMPARISON',date='2026-12-16',
      orbital_source='CelesTrak active TLE snapshot retrieved 2026-12-13; geometry contacts from orbit_refresh_20261213',
      measured_source='Frozen WetLinks prediction release; episodes assigned to contacts by SHA-256 and IPCW sampling weights',
      measured_model='frozen_logistic is primary; continuous_isotonic is exploratory',
      assumed_model='SPACE engineering hazard proxies with alpha_geo=.001, alpha_beam=.002, alpha_rain=.005, lambda=.6',
      integration='measured curves held constant in 300-second left-step bins; first 5-minute forecast represents the first bin; no sub-bin inference; periodic assumed-hazard proxy phase uses each contact start within the orbital day',
      inference='The service evaluation has 14 as-recorded days. A 14-day block-length bootstrap would contain one block and cannot estimate variation. Reported measured intervals use synchronized day resampling; SPACE coefficient-range sensitivity uses 1000 independent uniform scenario draws and is not a confidence interval.',
      claim_boundary='The WetLinks-to-orbit assignment is synthetic and asynchronous; this is not synchronized spacecraft RF or EO mission validation',
      files={'contacts':'results/orbit_refresh_20261213/contacts.csv','predictions':str((rc.FROZEN/'results/r59_calibration/validated/evaluation_predictions.csv.gz').relative_to(ROOT)),
             'verified_calendar':str((rc.FROZEN/'results/r59_calibration/validated/verified_episode_calendar.csv').relative_to(ROOT))},
      source_sha256={'tle':None if packaged.exists() else sha(TLE),
                     'profiles':sha(OUT/'contact_profiles.csv'),
                     'contacts':sha(ROOT/'results/orbit_refresh_20261213/contacts.csv')})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(summary.to_string(index=False))
    print('E1 rows',len(e1),'unique contacts',e1.key.nunique(),'measured episode days',episode_summary.day.nunique())


if __name__=='__main__': main()
