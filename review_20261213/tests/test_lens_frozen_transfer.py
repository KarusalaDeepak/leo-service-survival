import sys,json,gzip,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_lens_transfer as lens
import run_athens_transfer as athens

@pytest.mark.skipif(not athens.ARCHIVE.exists() or not (athens.OUT/'predictions.csv.gz').exists(),
                   reason='Raw Athens archive and episode-level check are separate author-side inputs')
def test_saved_json_reproduces_previous_frozen_predictions():
    model=json.loads(lens.MODEL.read_text())
    with zipfile.ZipFile(athens.ARCHIVE) as z:
        name=lambda x:next(n for n in z.namelist() if Path(n).name==x)
        raw=pd.read_csv(z.open(name('latency.csv')))
        meta=json.loads(z.read(name('metadata.json')))
    reg,_,_=athens.athens_regular(raw,meta,'1.1.1.1',1)
    frame=athens.make_episodes(reg,'1.1.1.1')
    output=lens.predict_saved(frame,model)
    saved=pd.read_csv(athens.OUT/'predictions.csv.gz')
    for method,curves in output.items():
        for j,h in enumerate(athens.HORIZONS):
            expected=saved[(saved.target=='1.1.1.1')&(saved.minimum_cycles==1)&
                           (saved.method==method)&(saved.horizon_minutes==5*h)]
            np.testing.assert_allclose(curves[:,j],expected.probability,atol=1e-14,rtol=0)

def fixture(path,seq=(0,1)):
    obj=dict(config=dict(params=dict(interval=10_000_000)),stats=dict(packets_sent=2),
             round_trips=[dict(seqno=seq[0],lost='false',timestamps=dict(client=dict(send=dict(wall=300_000_000_000))),delay=dict(rtt=25_000_000)),
                          dict(seqno=seq[1],lost='true_down',timestamps=dict(client=dict(send=dict(wall=300_010_000_000))))])
    with gzip.open(path,'wt') as f:json.dump(obj,f)

def test_timestamped_losses_are_counted_not_fabricated(tmp_path):
    path=tmp_path/'sample.json.gz';fixture(path)
    bins,info=lens.aggregate(path)
    assert bins[1]['sent']==2 and bins[1]['lost']==1 and bins[1]['received']==1
    assert bins[1]['rtt_sum']==25 and info['invalid_records']==0

def test_unrecorded_sequence_gap_fails_closed(tmp_path):
    path=tmp_path/'sample.json.gz';fixture(path,(0,2))
    with pytest.raises(ValueError,match='sequence'):lens.aggregate(path)
