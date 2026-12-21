"""Independent orbital-input experiment and safe AEOS range-data helpers.

Orbital visibility is not a measured network service or camera-access promise.
The scheduler workload, payload/rate and camera opportunity definition are
declared constructed overlays. No old contact table is assigned new provenance.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import importlib, math, re, sys
import numpy as np

EO_NAME_PATTERN=r'LANDSAT|SENTINEL|GAOFEN|YAOGAN|FLOCK|DOVE|SKYSAT|TERRA$|AQUA$|ALOS|CARTOSAT|RESOURCESAT|OCEANSAT|WORLDVIEW|GEOEYE'

def checksum_ok(line: str) -> bool:
    return len(line)==69 and line[-1].isdigit() and sum(int(x) if x.isdigit() else 1 if x=='-' else 0 for x in line[:68])%10==int(line[-1])

def read_tle(path: str|Path, limit: int=50) -> list[tuple[str,str,str]]:
    lines=Path(path).read_text().splitlines()
    if len(lines)%3:raise ValueError('Expected named three-line TLE groups')
    entries=[]
    for index in range(0,len(lines),3):
        name,a,b=lines[index:index+3]
        if not re.search(EO_NAME_PATTERN,name.strip(),re.I):continue
        if not (a.startswith('1 ') and b.startswith('2 ') and a[2:7]==b[2:7] and checksum_ok(a) and checksum_ok(b)):
            raise ValueError('Malformed selected TLE')
        motion=float(b[52:63])
        if 11.0<motion<17.0:entries.append((name.strip(),a,b))
    entries.sort(key=lambda x:int(x[1][2:7]))
    if len(entries)<limit:raise ValueError('Not enough EO-name-filtered contemporaneous elements')
    return entries[:limit]

def mask_windows(seconds, elevations, mask):
    """Interpolate threshold crossings; retain only intervals inside the horizon.

    Grid spacing can miss a shorter-than-grid contact. The executable audit
    compares steps and never interprets convergence as orbital ground truth.
    """
    x=np.asarray(seconds,dtype=float); y=np.asarray(elevations,dtype=float)-float(mask)
    if len(x)<2 or len(x)!=len(y) or np.any(np.diff(x)<=0) or not np.isfinite(y).all():raise ValueError('Invalid elevation series')
    inside=y>=0; starts=[];ends=[]
    if inside[0]:starts.append(float(x[0]))
    for i in np.flatnonzero(inside[1:]!=inside[:-1]):
        crossing=float(x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i]))
        (starts if inside[i+1] else ends).append(crossing)
    if inside[-1]:ends.append(float(x[-1]))
    if len(starts)!=len(ends):raise AssertionError('Unpaired contacts')
    return [(a,b) for a,b in zip(starts,ends) if b>a]

def propagate_contacts(entries, sites, start_utc, horizon_seconds=86400, step_seconds=10, masks=(10,20)):
    from skyfield.api import EarthSatellite, load, wgs84
    if step_seconds<=0 or horizon_seconds<=0:raise ValueError('Positive step and horizon required')
    ts=load.timescale(builtin=True)
    start=datetime.fromisoformat(start_utc.replace('Z','+00:00')).astimezone(timezone.utc)
    offsets=np.arange(0,horizon_seconds+step_seconds,step_seconds,dtype=float)
    offsets[-1]=horizon_seconds
    times=ts.from_datetime(start)+offsets/86400
    contacts=[]; ages=[]
    for name,a,b in entries:
        satellite=EarthSatellite(a,b,name,ts)
        ages.append(float(ts.from_datetime(start)-satellite.epoch))
        for site_id,(lat,lon) in sites.items():
            elevation=(satellite-wgs84.latlon(lat,lon)).at(times).altaz()[0].degrees
            if not np.isfinite(elevation).all():raise ValueError('SGP4 propagation produced invalid elevations')
            for mask in masks:
                for begin,end in mask_windows(offsets,elevation,mask):
                    contacts.append(dict(satellite=str(int(a[2:7])),name=name,site=site_id,mask_degrees=mask,begin_s=begin,end_s=end))
    return contacts,dict(min_tle_age_days=min(ages),max_tle_age_days=max(ages))

def conservative_intervals(contacts,site,mask,satellite_ids):
    result=defaultdict(list)
    for row in contacts:
        if row['site']!=site or row['mask_degrees']!=mask or row['satellite'] not in satellite_ids:continue
        begin,end=math.ceil(row['begin_s']),math.floor(row['end_s'])
        if end>begin:result[row['satellite']].append((begin,end))
    for rows in result.values():rows.sort()
    return result

def make_geometry_instance(entries,contacts,mask,seed,*,task_count=200,rate_gbps=.05,payload_gb=.2,horizon_seconds=86400):
    """Construct repeatable hypothetical tiled-imaging tasks on new LOS contacts."""
    from parameter_registry import LEGACY_MARGIN_CONFIG
    rng=np.random.default_rng(seed)
    ids={str(int(a[2:7])) for _,a,_ in entries}
    targets=('dharwad','vijayawada','bengaluru')
    target_contacts={site:conservative_intervals(contacts,site,mask,ids) for site in targets}
    tasks=[];obs=defaultdict(list)
    for i in range(task_count):
        target=targets[i%len(targets)];arrival=int(rng.integers(0,horizon_seconds//2))
        deadline=min(horizon_seconds,arrival+horizon_seconds//2)
        aid=f'obs::{i}';tasks.append(dict(id=f'req::{i}',priority=int(rng.integers(1,11)),arrival=arrival,deadline=deadline,atoms=[dict(id=aid,duration=20,volume=payload_gb)]))
        for sid,windows in target_contacts[target].items():
            for begin,end in windows:
                if end-begin>=20:obs[aid].append((sid,begin,end))
        obs[aid].sort(key=lambda x:(x[1],x[0],x[2]))
    ground=conservative_intervals(contacts,'hyderabad',mask,ids)
    downlinks={sid:[('hyderabad',begin,end,rate_gbps) for begin,end in windows] for sid,windows in ground.items()}
    return dict(name=f'celestrak_{len(entries)}_mask{mask}_seed{seed}',stress='declared_geometry_overlay',tasks=tasks,obs=obs,downlinks=downlinks,isl={},raw={},storage={sid:20.0 for sid in ids},satellites=len(ids),discarded_obs=0,margin_config=LEGACY_MARGIN_CONFIG)

def aeos_visibility_replay(mask,task_durations,task_priorities,policy):
    """Evaluate complete acquisition on recorded AEOS availability, no re-steering.

    The opportunity tensor is conditional on the source reference trajectory.
    Each satellite handles one task per step; a task receives at most one
    satellite. Interruptions reset required contiguous-acquisition progress.
    This does not reproduce the author's Basilisk closed-loop benchmark.
    """
    visible=np.asarray(mask,dtype=bool)
    durations=np.asarray(task_durations,dtype=int)
    priority=np.asarray(task_priorities,dtype=float)
    if visible.ndim!=3 or visible.shape[2]!=len(durations) or len(priority)!=len(durations) or np.any(durations<=0):raise ValueError('Invalid AEOS replay fields')
    progress=np.zeros(len(durations),dtype=int);done=np.zeros(len(durations),dtype=bool)
    for step in range(len(visible)):
        assigned=set()
        for satellite in range(visible.shape[1]):
            options=np.flatnonzero(visible[step,satellite]&~done)
            options=[int(i) for i in options if int(i) not in assigned]
            if not options:continue
            if policy=='earliest':choice=min(options,key=lambda i:(durations[i]-progress[i],i))
            elif policy=='priority':choice=min(options,key=lambda i:(-priority[i],i))
            elif policy=='margin':choice=max(options,key=lambda i:(int(visible[step:,satellite,i].sum())-durations[i]+progress[i],-i))
            else:raise ValueError('Unknown replay policy')
            assigned.add(choice);progress[choice]+=1
        for i in range(len(durations)):
            if progress[i]>=durations[i]:done[i]=True
            elif i not in assigned:progress[i]=0
    return dict(tasks=len(done),completed=int(done.sum()),completion=float(done.mean()),weighted_completion=float(priority[done].sum()/priority.sum()))

def two_body_positions(orbit,satellite,seconds):
    """Provider AEOS Kepler elements, meters/degrees, central-gravity propagation.

    This is intentionally not a replacement implementation of Basilisk's
    attitude, wheel, solar or orbital perturbation dynamics.
    """
    a=float(orbit['semi_major_axis']);ecc=float(orbit['eccentricity'])
    if a<=6378136.6 or not 0<=ecc<1:raise ValueError('Unsupported AEOS orbit')
    f=math.radians(float(satellite['true_anomaly']))
    e0=2*math.atan2(math.sqrt(1-ecc)*math.sin(f/2),math.sqrt(1+ecc)*math.cos(f/2))
    mean=e0-ecc*math.sin(e0)+math.sqrt(398600436000000./a**3)*np.asarray(seconds)
    eccentric=mean.copy()
    for _ in range(12):eccentric-=(eccentric-ecc*np.sin(eccentric)-mean)/(1-ecc*np.cos(eccentric))
    p=np.stack([a*(np.cos(eccentric)-ecc),a*math.sqrt(1-ecc*ecc)*np.sin(eccentric),np.zeros_like(eccentric)],axis=1)
    inc,node,peri=[math.radians(float(orbit[k])) for k in ['inclination','right_ascension_of_the_ascending_node','argument_of_perigee']]
    def rz(x):return np.array([[math.cos(x),-math.sin(x),0],[math.sin(x),math.cos(x),0],[0,0,1]])
    rx=np.array([[1,0,0],[0,math.cos(inc),-math.sin(inc)],[0,math.sin(inc),math.cos(inc)]])
    return p@(rz(node)@rx@rz(peri)).T

def aeos_ground_vectors(latitude,longitude,gmst_degrees):
    lat=math.radians(float(latitude));angle=np.radians(np.asarray(gmst_degrees)+float(longitude))
    r=6378136.6
    return np.stack([r*math.cos(lat)*np.cos(angle),r*math.cos(lat)*np.sin(angle),np.full_like(angle,r*math.sin(lat))],axis=1)

def adapt_aeos_static(constellation,taskset,*,scenario_id,step_seconds=5,payload_gb=.02,rate_gbps=.05):
    """Adapt real held-out AEOS requests with a declared orbital/delivery model.

    Priorities are uniformly one: AEOS tasksets provide no priority field.
    Payload/rate/storage and four ground sites are explicit constructed choices.
    Battery and attitude transients are not modeled by this geometry adapter.
    """
    from skyfield.api import load
    from parameter_registry import LEGACY_MARGIN_CONFIG
    horizon=max(int(t['due_time']) for t in taskset)
    if horizon<=0 or step_seconds<=0:raise ValueError('Invalid AEOS horizon/step')
    secs=np.arange(0,horizon+step_seconds,step_seconds,dtype=float);secs[-1]=horizon
    ts=load.timescale(builtin=True);times=ts.utc(2019,1,1)+secs/86400
    gmst=times.gmst*15
    orbits={int(o['id']):o for o in constellation['orbits']}
    obs=defaultdict(list);downlinks=defaultdict(list);positions={}
    ground={'hyderabad':(17.385,78.4867),'canberra':(-35.2809,149.1300),'fairbanks':(64.8378,-147.7164),'kiruna':(67.8558,20.2253)}
    targets=[aeos_ground_vectors(t['coordinate'][0],t['coordinate'][1],gmst) for t in taskset]
    sat_sensors={str(s['id']):int(s['sensor']['type']) for s in constellation['satellites']}
    for sat in constellation['satellites']:
        sid=str(sat['id']);pos=two_body_positions(orbits[int(sat['orbit'])],sat,secs);positions[sid]=pos
        for index,task in enumerate(taskset):
            if int(task['sensor_type'])!=sat_sensors[sid]:continue
            target=targets[index];line=target-pos
            cosoff=np.sum(line*(-pos),axis=1)/(np.linalg.norm(line,axis=1)*np.linalg.norm(pos,axis=1))
            coshorizon=np.sum((pos-target)*target,axis=1)/(np.linalg.norm(pos-target,axis=1)*np.linalg.norm(target,axis=1))
            feasible=np.minimum(cosoff-math.cos(math.pi/3),coshorizon)
            for b,e in mask_windows(secs,feasible,0):
                begin,end=math.ceil(b),math.floor(e)
                if end-begin>=int(task['duration']):obs[f'obs::{task["id"]}'].append((sid,begin,end))
        for gs,(lat,lon) in ground.items():
            target=aeos_ground_vectors(lat,lon,gmst);line=pos-target
            sinelevation=np.sum(line*target,axis=1)/(np.linalg.norm(line,axis=1)*np.linalg.norm(target,axis=1))
            for b,e in mask_windows(secs,sinelevation,math.sin(math.radians(10))):
                begin,end=math.ceil(b),math.floor(e)
                if end>begin:downlinks[sid].append((gs,begin,end,rate_gbps))
    tasks=[]
    for task in taskset:
        tasks.append(dict(id=f'req::{task["id"]}',priority=1,arrival=int(task['release_time']),deadline=int(task['due_time']),atoms=[dict(id=f'obs::{task["id"]}',duration=int(task['duration']),volume=payload_gb)]))
    for rows in obs.values():rows.sort(key=lambda x:(x[1],x[0],x[2]))
    for rows in downlinks.values():rows.sort(key=lambda x:(x[1],x[0],x[2]))
    return dict(name=f'AEOS_test_{scenario_id}_step{step_seconds}',stress='adapted_two_body_and_delivery',tasks=tasks,obs=obs,downlinks=downlinks,isl={},raw={},storage={str(s['id']):20. for s in constellation['satellites']},satellites=len(constellation['satellites']),discarded_obs=0,margin_config=LEGACY_MARGIN_CONFIG),dict(observation_windows=sum(map(len,obs.values())),ground_windows=sum(map(len,downlinks.values())),ground_stations=ground,horizon_seconds=horizon)
