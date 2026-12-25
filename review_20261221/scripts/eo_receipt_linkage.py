"""Ground-side evidence only. Count explicit product DB inserts, not scheduler success."""
from pathlib import Path
import tarfile,re,json,csv,statistics as st
from urllib.request import urlopen
from collections import Counter
root=Path(__file__).resolve().parents[1]
out=root/'results/eo_receipt_audit'
out.mkdir(exist_ok=True)
records=[]
terms=Counter()
for f in sorted((root/'data/external/validation_candidates_20261213/l2d2/SatelliteLinkData').glob('*_metadata.tar.gz')):
    site,sat=f.name.split('_')[:2]
    with tarfile.open(f,'r:gz') as ar:
        for m in ar:
            if not m.isfile() or not m.name.endswith('.log'): continue
            log=ar.extractfile(m).read().decode(errors='replace')
            for term in ['deadline','requested bytes','bytes received','file size','packet count','missing frames','priority','chunk','request id','idRequest','bytes']:
                terms[term]+=int(term.lower() in log.lower())
            sched=set(re.findall(r'Cleaning up ScheduleItem id=(\d+)',log))
            products=set(re.findall(r'New idSwathProduct = (\d+)',log))
            stored=set(re.findall(r'New idStoredFile = (\d+)',log))
            level=len(re.findall(r'Adding file [^\n]*?/level0/[^\n]+ to the database as a StoredFile',log))
            rf=[float(v) for v in re.findall(r'->ebno\(\) = (-?\d+(?:\.\d+)?)',log)]
            records.append(dict(site=site,sat=sat,track=Path(m.name).parent.name,schedule=len(sched),first_db=rf[0] if rf else '',
                tracking=int('Starting to track pass' in log),rf_samples=len(rf),median_db=st.median(rf) if rf else '',
                products=len(products),stored=len(stored),level0_attempts=level,
                linked=int(len(sched)==1 and bool(rf) and bool(products) and bool(stored) and 'Starting to track pass' in log)))
    print(site,sat,len(records),flush=True)
print(terms)
assert records and len(set((r['site'],r['sat'],r['track']) for r in records))==len(records)
summary=[]
eligible=[r for r in records if r['schedule']==1 and r['rf_samples']]
for cut in [8,10,12]:
    for below in [True,False]:
        group=[r for r in eligible if (r['first_db']<cut)==below]
        print('cut',cut,'below',below,len(group),sum(r['linked'] for r in group))
        summary.append([cut,'below' if below else 'at_or_above',len(group),sum(r['linked'] for r in group)])
# SatNOGS Network observation data (CC BY-SA); one page, not a random sample.
url='https://network.satnogs.org/api/observations/?norad_cat_id=33591&end=2025-02-01T00:00:00Z&format=json'
cache=root/'data/external/eo_receipt_audit/noaa19_filtered.json'
if cache.exists():
    data=json.loads(cache.read_text())
else:
    with urlopen(url,timeout=60) as response:
        data=json.load(response)
assert all(r['norad_cat_id']==33591 and r['transmitter_mode']=='APT' for r in data)
print('SatNOGS',len(data),len(set(r['ground_station'] for r in data)),Counter((r['status'],len(r['demoddata'])) for r in data))
print(Counter(a['payload_demod'].split('?')[0].split('.')[-1] for r in data for a in r['demoddata']))
def table(name,header,rows):
    with (out/name).open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)
table('registration_by_signal.csv',['threshold_db','group','eligible','registered'],summary)
table('satnogs_summary.csv',['observations','stations','with_artifacts','png_count'],
      [[len(data),len({r['ground_station'] for r in data}),sum(bool(r['demoddata']) for r in data),
        sum(a['payload_demod'].split('?')[0].endswith('.png') for r in data for a in r['demoddata'])]])
table('registration_by_site.csv',['site','logs','schedule','rf','eligible','registered'],
      [[site,len(rows),sum(bool(r['schedule']) for r in rows),sum(bool(r['rf_samples']) for r in rows),
        sum(r['schedule']==1 and bool(r['rf_samples']) for r in rows),sum(r['linked'] for r in rows)]
       for site in sorted({r['site'] for r in records}) for rows in [[r for r in records if r['site']==site]]])
with (out/'tracks.csv').open('w') as stream:
    w=csv.DictWriter(stream,fieldnames=records[0]);w.writeheader();w.writerows(records)
for site in ['all']+sorted(set(r['site'] for r in records)):
    rows=[r for r in records if site in ('all',r['site'])]
    print(site,len(rows),{k:sum(bool(r[k]) for r in rows) for k in ['schedule','tracking','rf_samples','products','stored','linked']},sum(r['linked'] and r['level0_attempts']>0 for r in rows))
