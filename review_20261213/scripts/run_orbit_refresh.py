"""Repeat the declared orbital panel with newly retrieved orbital elements.

All controller, workload-generation, baseline and uncertainty settings are
inherited unchanged. The new elements and their contemporaneous propagation
date necessarily change contact opportunities and capacity-scaled workloads.
Historical results remain separately identified, never silently overwritten.
"""
from review_common import ROOT, dump, sha
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.util
import json
import math
import numpy as np
import pandas as pd
import run_review_geometry as original

OUT = ROOT/'results/orbit_refresh_20261213'
SOURCE = ROOT/'data/external/celestrak_refresh_20261213'
START = '2026-12-13T00:00:00Z'

def geometries():
    from skyfield.api import EarthSatellite, load, wgs84
    spec=importlib.util.spec_from_file_location('geometry_source',ROOT/'src/leo_service_survival/eo_geometry_extension.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tle=SOURCE/'active.tle'
    metadata=json.loads((SOURCE/'retrieval.json').read_text())
    assert sha(tle)==metadata['sha256'] and metadata['http_status']==200
    entries=module.read_tle(tle,40);ts=load.timescale(builtin=True)
    epoch=ts.from_datetime(datetime.fromisoformat(START.replace('Z','+00:00')))
    seconds=np.arange(0,86401,10.);times=epoch+seconds/86400
    rows=[];convergence=[];satellites=[]
    for rank,(name,a,b) in enumerate(entries):
        sat=EarthSatellite(a,b,name,ts);sid=str(int(a[2:7]))
        age=float(epoch-sat.epoch)
        if abs(age)>14:
            raise ValueError(f'Element age exceeds declared 14-day safeguard: {sid} {age}')
        satellites.append(dict(rank=rank,name=name,norad_id=sid,epoch_utc=sat.epoch.utc_iso(),age_days=age))
        for site,(lat,lon) in original.SITES.items():
            relative=sat-wgs84.latlon(lat,lon)
            elevations=relative.at(times).altaz()[0].degrees
            for mask in [10,20]:
                spans=module.mask_windows(seconds,elevations,mask)
                if rank<2 and site in list(original.SITES)[:2]:
                    fine_s=np.arange(0,86401,2.);fine_el=relative.at(epoch+fine_s/86400).altaz()[0].degrees
                    fine=module.mask_windows(fine_s,fine_el,mask)
                    if len(spans)!=len(fine):
                        raise ValueError('Contact count differs at finer propagation grid')
                    convergence.append(dict(satellite=sid,site=site,mask=mask,coarse=len(spans),fine=len(fine),
                        maximum_boundary_error_s=max((abs(x-y) for pair,fp in zip(spans,fine) for x,y in zip(pair,fp)),default=0)))
                for i,(start,end) in enumerate(spans):
                    start=math.ceil(start);end=math.floor(end)
                    if end-start<=10:continue
                    middle=(start+end)/2
                    alt,_,distance=relative.at(epoch+middle/86400).altaz()
                    fspl=92.45+20*math.log10(8.2)+20*math.log10(distance.km)
                    cn=25+30-fspl-2-(-228.6+10*math.log10(500)+10*math.log10(20e6))
                    rows.append(dict(key=f'{sid}:{site}:{mask}:{i}',sat=sid,rank=rank,gs=site,start=start,end=end,
                                     mask=mask,mid_elevation_deg=float(alt.degrees),range_km=float(distance.km),
                                     cn_db=cn,link_eligible=cn>=8,rate_gb_s=.00625))
    pd.DataFrame(satellites).to_csv(OUT/'satellites.csv',index=False)
    return pd.DataFrame(rows),pd.DataFrame(convergence),sha(tle)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','smoke','primary','sensitivity'])
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    original.OUT=OUT
    if args.mode=='prepare':
        original.geometries=geometries
        original.prepare()
        path=OUT/'protocol.json';protocol=json.loads(path.read_text())
        protocol.update(start_utc=START,study='timestamped orbital-input refresh',
                        original_snapshot_replaced=False,
                        acquisition=json.loads((SOURCE/'retrieval.json').read_text()),
                        element_age_safeguard_days=14,
                        scope='new controlled orbit date, reused forecasts; not independent service/mission data')
        protocol['code_sha256'][str(Path(__file__).relative_to(ROOT))]=sha(__file__)
        dump(path,protocol)
    else:
        original.main(args.mode,args.workers)

if __name__=='__main__':main()
