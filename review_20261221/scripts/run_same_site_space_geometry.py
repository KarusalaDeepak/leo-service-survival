"""Same-location SPACE-hazard geometry replay for WetLinks stations.

The TLE interval is December 2026; WetLinks service episodes are from February
to March 2024.  Thus this is a same-site, different-time comparison, not a
matched contact/service observation.
"""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import argparse,importlib.util,json,math
import numpy as np,pandas as pd
from skyfield.api import EarthSatellite,load,wgs84
from review_common import ROOT,sha
from run_space_measured_bridge import hazard_curve,survival_metrics,ASSUMED

OUT=ROOT/'results/space_measured_bridge_20261216_v2/same_site_geometry'
TLE=ROOT/'data/external/celestrak_refresh_20261213/active.tle'
SITES={'utwente':(52.2215,6.8937),'uos-rz':(52.2797,8.0472),
       'fairbanks':(64.8378,-147.7164),'hyderabad':(17.385,78.4867),
       'canberra':(-35.2809,149.1300)}
START='2026-12-13T00:00:00+00:00';DAYS=3;STEP=10.;MASK=10.

def contact_profiles():
    spec=importlib.util.spec_from_file_location('same_site_geo',ROOT/'src/leo_service_survival/eo_geometry_extension.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    entries=module.read_tle(TLE,40);ts=load.timescale(builtin=True)
    epoch=ts.from_datetime(datetime.fromisoformat(START));seconds=np.arange(0,DAYS*86400+STEP,STEP)
    times=epoch+seconds/86400;rows=[]
    for name,l1,l2 in entries:
        sat=EarthSatellite(l1,l2,name,ts);sid=str(int(l1[2:7]))
        for site,(lat,lon) in SITES.items():
            rel=sat-wgs84.latlon(lat,lon);elev=rel.at(times).altaz()[0].degrees
            spans=module.mask_windows(seconds,elev,MASK)
            for ix,(a,b) in enumerate(spans):
                a=math.ceil(a);b=math.floor(b);duration=b-a
                if duration<180:continue
                first=np.searchsorted(seconds,a);last=np.searchsorted(seconds,b,side='right')
                win_elev=elev[first:last]
                if len(win_elev)<2 or float(np.mean(win_elev))<30:continue
                sample=np.arange(0,duration,15.,dtype=float)
                if len(sample)==0 or sample[0]!=0:sample=np.r_[0.,sample]
                if sample[-1]<duration:sample=np.r_[sample,duration]
                es=np.interp(a+sample,seconds,elev)
                yield dict(site=site,norad_id=sid,window=ix,start_utc=(epoch+float(a)/86400).utc_iso(),
                    duration_s=duration,mean_elevation_deg=float(np.mean(win_elev)),
                    sample_s=sample.tolist(),elevation_deg=es.tolist(),epoch_offset_s=float(a))

def main():
    global OUT, TLE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profiles',type=Path,help='generated geometry profiles; no raw TLE required')
    p.add_argument('--tle',type=Path,default=TLE)
    p.add_argument('--out-dir',type=Path,default=OUT)
    p.add_argument('--export-profiles',type=Path)
    args=p.parse_args();OUT=args.out_dir;TLE=args.tle
    OUT.mkdir(parents=True,exist_ok=True)
    profiles=json.loads(args.profiles.read_text()) if args.profiles else list(contact_profiles())
    if args.export_profiles:
        args.export_profiles.parent.mkdir(parents=True,exist_ok=True)
        args.export_profiles.write_text(json.dumps(profiles,separators=(',',':'))+'\n')
    rows=[]
    for profile in profiles:
                site=profile['site'];sid=profile['norad_id'];ix=profile['window'];duration=profile['duration_s']
                sample=np.array(profile['sample_s']);es=np.array(profile['elevation_deg'])
                surv=hazard_curve(es,sample,epoch_offset_s=profile['epoch_offset_s'])
                horizons=np.arange(300.,3601.,300.)
                curve=tuple(np.interp(h,sample,surv) for h in horizons)
                eu,isc,u,drop=survival_metrics(duration,curve,ASSUMED['lambda_risk'])
                hgrid=np.r_[sample[sample<420.],420.]
                hs=np.interp(hgrid,sample,surv)
                eu420=float(np.trapz(hs,x=hgrid));isc420=float(np.trapz(hs*(1-hs),x=hgrid))
                rows.append(dict(site=site,norad_id=sid,window=ix,start_utc=profile['start_utc'],
                    duration_s=duration,mean_elevation_deg=profile['mean_elevation_deg'],eust_assumed_s=eu,
                    u_assumed_s=u,drop_assumed=drop,overestimation=(duration-eu)/duration,
                    eust_assumed_420_s=eu420,utility_assumed_420_s=eu420-.6*isc420,
                    drop_assumed_420=float(1-np.interp(420.,sample,surv))))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'site_contacts.csv',index=False)
    summary=frame.groupby('site').agg(windows=('duration_s','size'),mean_duration_s=('duration_s','mean'),
        mean_eust_assumed_s=('eust_assumed_s','mean'),mean_u_assumed_s=('u_assumed_s','mean'),
        mean_overestimation=('overestimation','mean'),mean_drop=('drop_assumed','mean'),
        mean_eust_assumed_420_s=('eust_assumed_420_s','mean'),
        mean_utility_assumed_420_s=('utility_assumed_420_s','mean'),
        mean_drop_assumed_420=('drop_assumed_420','mean')).reset_index()
    summary.to_csv(OUT/'site_summary.csv',index=False)
    protocol=dict(status='EXECUTED_GEOMETRY_ONLY_SAME_SITE_COMPARISON',date='2026-12-16',
       sites=SITES,period_days=DAYS,step_seconds=STEP,elevation_mask_deg=MASK,
       filters='contact duration >=180 s and mean elevation >=30 deg; no RF signal or physical cause is simulated',
       measured_service_period='2024-02-26 through 2024-03-12; WetLinks predictions retained separately',
       boundary='site coordinates are aligned approximately, but orbital geometry and measured service are two years apart and are not pass-matched',
       source_sha256=sha(args.profiles or TLE),
       input_kind='generated_contact_profiles' if args.profiles else 'raw_tle_geometry_regeneration')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(summary.to_string(index=False))

if __name__=='__main__':main()
