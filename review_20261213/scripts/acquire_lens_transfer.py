"""Fixed-date, size-bounded external sample; no selection on measured outcomes."""
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, requests
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/external/lens_br_u1_202611_transfer'
MODEL=ROOT/'results/athens_common_input_transfer_20261213/frozen_reduced_model.json'
BASE='https://lens-starlink.jinwei.me/bruhl/irtt/2026/11/'

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','download']);args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode=='prepare':
        if (OUT/'protocol.json').exists():raise FileExistsError('Do not replace frozen selection')
        rows=[]
        for date in ('2026-11-01','2026-11-02'):
            url=BASE+date+'/'
            r=requests.get(url,timeout=(15,60));r.raise_for_status()
            (OUT/(date+'-index.html')).write_text(r.text)
            soup=BeautifulSoup(r.text,'html.parser')
            for a in soup.select('tbody a'):
                name=a.get('href','')
                if name.endswith('.json.gz'):
                    rows.append(dict(date=date,name=Path(name).name,url=urljoin(url,name)))
        if not rows:raise ValueError('No archives')
        protocol=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),files=rows,
            selection='all listed IRTT hours on November 1 and 2, 2026, Bruehl; chosen before outcome inspection',
            maximum_total_bytes=2_000_000_000,maximum_file_bytes=60_000_000,
            model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            endpoint='same-limit 80 ms / 1 percent, two adjacent 5-minute bins; gap censoring, no interpolation',
            coverage='at least 90 percent of configured probes per full five-minute bin; no reconstructed losses',
            horizon_bins=[1,2,3,4,6,12],original_sixteen_feature_validation=False,
            no_refitting=True,no_external_calibration=True,
            estimator='saved training-only seven-input linear hazard and saved training KM; always-survive reference',
            inference='descriptive only, one terminal two dates, no independent-mission inference',
            aggregation='per-probe RTT mean/max and sent-probe loss fraction; differs from burst-summary WetLinks cadence')
        (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        print('Frozen',len(rows),'hourly files')
        return
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==protocol['model_sha256']
    def fetch(row):
        path=OUT/row['name'];meta=OUT/(row['name']+'.retrieval.json')
        if path.exists() and meta.exists():
            old=json.loads(meta.read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==old['sha256']
            return old
        start=datetime.now(timezone.utc).isoformat()
        r=requests.get(row['url'],timeout=(20,120),stream=True);r.raise_for_status()
        content=bytearray()
        for chunk in r.iter_content(1024*1024):
            content.extend(chunk)
            if len(content)>protocol['maximum_file_bytes']:raise ValueError('File size limit')
        etag=r.headers.get('ETag','').strip('"')
        md5=hashlib.md5(content).hexdigest()
        if len(etag)==32 and '-' not in etag and md5!=etag:raise ValueError('ETag mismatch')
        path.write_bytes(content)
        record=dict(**row,start_utc=start,end_utc=datetime.now(timezone.utc).isoformat(),
                    bytes=len(content),sha256=hashlib.sha256(content).hexdigest(),md5=md5,etag=etag,
                    http_date=r.headers.get('Date'),final_url=r.url)
        meta.write_text(json.dumps(record,indent=2)+'\n')
        print('Verified',row['name'],len(content),flush=True)
        return record
    # Worst-case bound checked before transferring the selected set.
    if len(protocol['files'])*protocol['maximum_file_bytes']>3_000_000_000:
        raise ValueError('Selection exceeds bounded study')
    with ThreadPoolExecutor(2) as pool: rows=list(pool.map(fetch,protocol['files']))
    if sum(x['bytes'] for x in rows)>protocol['maximum_total_bytes']:raise ValueError('Total size limit')
    (OUT/'download_manifest.json').write_text(json.dumps(dict(files=rows),indent=2)+'\n')
    print('Complete',len(rows),'files',sum(x['bytes'] for x in rows),'bytes')

if __name__=='__main__':main()
