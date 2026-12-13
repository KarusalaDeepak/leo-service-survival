"""Isolated host resource measurements, not flight-hardware benchmarks."""
from review_common import ROOT,dump
import argparse,subprocess,sys,json,time,resource
import run_review_geometry as r

def worker(scenario,arm):
    r.init(r.pd.read_csv(r.OUT/'contacts.csv',dtype={'sat':str}),r.prediction_pool())
    cfg=next(c for c in r.CONFIGS if c['name']==scenario)
    start=time.perf_counter()
    rows,_=r.simulate_case((cfg,7299,7299,0.,0.,'ipcw','replay',[arm]))
    print(json.dumps(dict(scenario=scenario,arm=arm,case_seconds=time.perf_counter()-start,
          controller_seconds=rows[0]['runtime_seconds'],process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          rss_unit='bytes on macOS; process includes Python and prediction inputs',milp_solves=rows[0]['milp_solves'])))

def main():
    rows=[]
    for scenario in ['fleet10','anchor','fleet40']:
        for arm in ['link_edf','rolling_isotonic','rolling_milp']:
            result=subprocess.run([sys.executable,__file__,'--worker',scenario,arm],capture_output=True,text=True,check=True)
            row=json.loads(result.stdout.strip().splitlines()[-1]);rows.append(row);print(row,flush=True)
    path=ROOT/'results/reviewer_experiments_2026-12-13/resources';path.mkdir(exist_ok=True)
    r.pd.DataFrame(rows).to_csv(path/'isolated_host_measurements.csv',index=False)
    dump(path/'manifest.json',dict(seed=7299,replicates=1,platform=sys.platform,
         status='EXECUTED',scope='single host process measurement per cell, not uncertainty or onboard latency'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=2);a=p.parse_args()
    worker(*a.worker) if a.worker else main()
