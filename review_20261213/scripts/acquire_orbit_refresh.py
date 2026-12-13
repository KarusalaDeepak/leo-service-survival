"""Acquire a new timestamped snapshot; never relabel the historical TLE file."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/external/celestrak_refresh_20261213'
URL = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle'

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'active.tle').exists():
        raise FileExistsError('Keep the first acquired snapshot unchanged')
    start = dt.datetime.now(dt.timezone.utc).isoformat()
    r = requests.get(URL, timeout=(20,120), headers={'User-Agent':'Paper4-reproducibility-audit/1.0'})
    record = dict(request_url=URL, request_start_utc=start,
                  retrieval_end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  final_url=r.url, http_status=r.status_code, http_date=r.headers.get('Date'),
                  last_modified=r.headers.get('Last-Modified'), etag=r.headers.get('ETag'),
                  bytes=len(r.content), sha256=hashlib.sha256(r.content).hexdigest(),
                  original_snapshot_replaced=False)
    (OUT/'retrieval.json').write_text(json.dumps(record,indent=2)+'\n')
    r.raise_for_status()
    lines=r.text.splitlines()
    if len(r.content)>10_000_000 or len(lines)<120 or len(lines)%3:
        raise ValueError('Unexpected TLE response')
    if not all(lines[i+1].startswith('1 ') and lines[i+2].startswith('2 ') for i in range(0,len(lines),3)):
        raise ValueError('Not a named TLE catalogue')
    (OUT/'active.tle').write_bytes(r.content)
    print(json.dumps(record,indent=2))

if __name__=='__main__': main()
