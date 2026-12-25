"""Two additional modeled UTC days, same TLE, re-scaled demand and reused episodes."""
from alarm_joint import run,r,prediction_pool,ROOT,pd,mp
import run_orbit_refresh as orbit
import run_space_measured_bridge as bridge

if __name__=='__main__':
    for day in ('2026-12-14','2026-12-15'):
        orbit.START=bridge.START=day+'T00:00:00Z'
        orbit.OUT=ROOT/'results'/('day_'+day)
        orbit.OUT.mkdir(exist_ok=True)
        r.threadpool_limits(1)
        contacts,checks,_=orbit.geometries()
        profiles=bridge.make_orbital_profiles(contacts)
        contacts.to_csv(orbit.OUT/'contacts.csv',index=False)
        checks.to_csv(orbit.OUT/'checks.csv',index=False)
        args=(contacts,prediction_pool(),profiles[['key','assumed_curve']])
        tasks=[(w,7301+(w-7201)%4,300,0) for w in range(7201,7209)]
        with mp.get_context('spawn').Pool(2,initializer=r.init,initargs=args) as pool:
            rows=pd.DataFrame([row for group in pool.map(run,tasks) for row in group])
        rows.to_csv(orbit.OUT/'runs.csv',index=False)
        print(day,rows.groupby('arm').mean(),flush=True)
