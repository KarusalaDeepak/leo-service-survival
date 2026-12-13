"""Stream the fixed LENS sample and evaluate saved coefficients without fitting."""
from review_common import ROOT, sha, dump
from run_athens_transfer import FEATURES, HORIZONS, make_episodes, score
from leo_service_survival.lens_adapter import _read_json_prefix_before_array, _iter_json_array_objects, _nested
from leo_service_survival.data import _cause_from_row, _time_features
from scipy.special import expit
from pathlib import Path
from collections import defaultdict
import json, re
import numpy as np
import pandas as pd

SOURCE=ROOT/'data/external/lens_br_u1_202611_transfer'
OUT=ROOT/'results/lens_br_u1_transfer_20261213'
MODEL=ROOT/'results/athens_common_input_transfer_20261213/frozen_reduced_model.json'

def predict_saved(frame, fitted, horizons=HORIZONS):
    values=frame[list(fitted['features'])].to_numpy(float)
    values=np.where(np.isfinite(values),values,np.asarray(fitted['median']))
    base=(values-np.asarray(fitted['mean']))/np.asarray(fitted['scale'])
    coef=np.asarray(fitted['coefficient'])[0];intercept=fitted['intercept'][0]
    hazards=[]
    for step in range(1,max(horizons)+1):
        time=np.column_stack([np.full(len(frame),step/12),np.full(len(frame),np.log1p(step))])
        x=np.column_stack([base,time,time[:,:1]*base[:,:1]])
        raw=expit(x@coef+intercept)
        hazards.append(np.where(raw>0,np.clip(raw,1e-8,.95),0))
    survival=np.cumprod(1-np.asarray(hazards).T,axis=1)
    km=[]
    for h in horizons:
        idx=np.flatnonzero(np.asarray(fitted['km_time'])<=h)
        km.append(fitted['km_survival'][idx[-1]] if len(idx) else 1.)
    return dict(reduced_linear_hazard=survival[:,np.asarray(horizons)-1],
                training_km=np.tile(km,(len(frame),1)),always_survive=np.ones((len(frame),len(horizons))))

def aggregate(path):
    header=_read_json_prefix_before_array(path,'round_trips')
    interval=int(_nested(header,'config','params','interval'))
    if interval!=10_000_000:raise ValueError('Unexpected probe cadence')
    bins=defaultdict(lambda:dict(sent=0,lost=0,received=0,rtt_sum=0.,rtt_max=0.))
    invalid=0;count=0;previous=None
    for row in _iter_json_array_objects(path,'round_trips'):
        count+=1
        seq=int(row['seqno'])
        if previous is not None and seq!=previous+1:raise ValueError('Incomplete or reordered sequence ledger')
        previous=seq
        sent=_nested(row,'timestamps','client','send','wall')
        lost=str(row.get('lost','unknown')).lower()
        if sent is None or lost not in ('false','true','true_up','true_down','true_unknown'):
            invalid+=1;continue
        received=lost=='false'
        rtt=_nested(row,'delay','rtt')
        if received and (rtt is None or not np.isfinite(float(rtt)) or float(rtt)<0):
            invalid+=1;continue
        key=int(sent)//300_000_000_000
        b=bins[key];b['sent']+=1
        if received:
            b['received']+=1;b['rtt_sum']+=float(rtt)/1e6;b['rtt_max']=max(b['rtt_max'],float(rtt)/1e6)
        else:b['lost']+=1
    expected=int(_nested(header,'stats','packets_sent'))
    if count!=expected:raise ValueError(f'Probe count does not match session summary: {count} != {expected}')
    return bins,dict(file=path.name,records=count,invalid_records=invalid,configured_interval_ns=interval)

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'metrics.csv').exists():raise FileExistsError('Retain first evaluation')
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    assert sha(MODEL)==protocol['model_sha256']
    model=json.loads(MODEL.read_text()); totals=defaultdict(lambda:dict(sent=0,lost=0,received=0,rtt_sum=0.,rtt_max=0.))
    audit=[]
    for index,row in enumerate(protocol['files']):
        path=SOURCE/row['name'];metadata_path=SOURCE/(row['name']+'.retrieval.json')
        if not metadata_path.exists():
            print('Awaiting selected download; cached aggregates retained, no partial-set scores produced.',flush=True)
            return
        meta=json.loads(metadata_path.read_text())
        assert sha(path)==meta['sha256']
        if not row['name'].startswith('irtt-frntdeu1-10ms-1h-'):raise ValueError('Endpoint changed')
        cache=OUT/(path.name+'.bins.json')
        if cache.exists():
            saved=json.loads(cache.read_text());assert saved['sha256']==meta['sha256']
            bins={int(k):v for k,v in saved['bins'].items()};info=saved['audit']
        else:
            bins,info=aggregate(path)
            dump(cache,dict(sha256=meta['sha256'],bins=bins,audit=info))
        audit.append(info)
        for key,b in bins.items():
            for col in ('sent','lost','received','rtt_sum'):totals[key][col]+=b[col]
            totals[key]['rtt_max']=max(totals[key]['rtt_max'],b['rtt_max'])
        print('Aggregated',index+1,'/',len(protocol['files']),flush=True)
    rows=[]
    start=int(pd.Timestamp('2026-11-01T00:00:00Z').value)//300_000_000_000
    end=int(pd.Timestamp('2026-11-03T00:00:00Z').value)//300_000_000_000
    for key in range(start,end):
        b=totals[key]
        rows.append(dict(timestamp=pd.to_datetime(key*300,unit='s',utc=True),
                         sent=b['sent'],received=b['received'],lost=b['lost'],
                         latency_mean_ms=b['rtt_sum']/b['received'] if b['received'] else np.nan,
                         latency_max_ms=b['rtt_max'] if b['received'] else np.nan,
                         packet_loss_pct=100*b['lost']/b['sent'] if b['sent'] else np.nan))
    reg=pd.DataFrame(rows)
    reg['observed']=reg.sent.ge(27000)&reg.latency_mean_ms.notna()&reg.packet_loss_pct.notna()
    reg.loc[~reg.observed,['latency_mean_ms','latency_max_ms','packet_loss_pct']]=np.nan
    reg['usable']=reg.observed&reg.latency_mean_ms.le(80)&reg.packet_loss_pct.le(1)
    reg['cause']=reg.apply(_cause_from_row,axis=1,latency_limit_ms=80,loss_limit_pct=1)
    reg['latency_roll3']=reg.latency_mean_ms.rolling(3,min_periods=1).mean()
    reg['loss_roll3']=reg.packet_loss_pct.rolling(3,min_periods=1).mean()
    reg=_time_features(reg,'timestamp')
    reg.to_csv(OUT/'five_minute_coverage.csv',index=False)
    frame=make_episodes(reg,'lens-bruhl')
    # The shared endpoint constructor predates this transfer; keep source labels
    # accurate without changing its episode boundaries, features or outcomes.
    frame['site']=frame['site'].str.replace('athens:lens-bruhl','lens:bruhl',regex=False)
    frame['episode_id']=frame['episode_id'].str.replace('athens:lens-bruhl','lens:bruhl',regex=False)
    curves=predict_saved(frame,model)
    metrics=[];predictions=[]
    for name,curve in curves.items():
        for j,h in enumerate(HORIZONS):
            metrics.append(dict(method=name,horizon_minutes=5*h,**score(frame,curve[:,j],h)))
            for i,row in frame.iterrows():
                predictions.append(dict(method=name,horizon_minutes=5*h,episode_id=row.episode_id,
                     start_time=str(row.start_time),duration_bins=int(row.duration_bins),event=int(row.event),
                     probability=float(curve[i,j])))
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions.csv.gz',index=False)
    dump(OUT/'session_audit.json',audit)
    dump(OUT/'manifest.json',dict(status='EXECUTED',protocol_sha256=sha(SOURCE/'protocol.json'),
         code_sha256=sha(__file__),model_sha256=sha(MODEL),files=len(audit),
         records=sum(x['records'] for x in audit),invalid_records=sum(x['invalid_records'] for x in audit),
         five_minute_bins=len(reg),observed_bins=int(reg.observed.sum()),
         episodes=len(frame),events_within_60min=int(frame.event.sum()),
         no_refitting=True,full_sixteen_feature_validation=False,missions_validated=0,
         censor_reasons=frame.censor_reason.value_counts().to_dict()))
    print(pd.DataFrame(metrics).to_string(index=False))

if __name__=='__main__':main()
