"""Rebuild frozen later forecasts from the already-public licensed derivative.

No new fit or raw network measurements are used. Coefficients and isotonic
knots are frozen development artifacts, not tuned against the later cohort.
"""
from review_common import ROOT,FROZEN,sha,dump
from pathlib import Path
import argparse,shutil,json,gzip,hashlib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from leo_service_survival.metrics import ipcw_survival_targets
from leo_service_survival.stable_isotonic import StableIsotonicMap

EXPECTED='7a21c54e059da3f2376a9b96113fa735a8173b3f09c7167e1dbfb678f0ef2c21'

def rebuild(source,output):
    if sha(source)!=EXPECTED:raise ValueError('Requires the pinned public 821-episode derivative')
    full=pd.read_csv(source,float_precision='round_trip')
    keys=['test_row_index','horizon_bins']
    metadata=['test_row_index','episode_id','site','analysis_block','duration_bins','event','horizon_bins']
    raw=full[full.pipeline.eq('competing_risk_uncalibrated')][metadata+['predicted_survival']].rename(columns={'predicted_survival':'raw'})
    frozen=full[full.pipeline.eq('calibrated_competing_risk')][keys+['predicted_survival']].rename(columns={'predicted_survival':'frozen_logistic'})
    frame=raw.merge(frozen,on=keys,validate='one_to_one')
    maps=json.loads((FROZEN/'results/r52_stable_isotonic/stable_maps.json').read_text())['maps']
    coefficients={name:pd.read_csv(FROZEN/'results/r38_calibration'/file,float_precision='round_trip').set_index(key)
       for name,file,key in [('updated_logistic','fixed_coefficients.csv','horizon_bins'),('forward_logistic','forward_coefficients.csv','minutes')]}
    for h,part in frame.groupby('horizon_bins'):
        dev=part[part.analysis_block.isin(['2024-W07','2024-W08'])]
        _,y,w=ipcw_survival_targets(dev,h)
        frame.loc[part.index,'recent_rate']=float(w@y/w.sum())
        frame.loc[part.index,'continuous_isotonic']=(part.frozen_logistic.to_numpy() if maps[str(h)] is None
            else StableIsotonicMap.from_dict(maps[str(h)]).predict(part.raw.to_numpy()))
        for name,coef in coefficients.items():
            a,b=coef.loc[h if name=='updated_logistic' else h*5,['intercept','slope']]
            frame.loc[part.index,name]=(part.frozen_logistic.to_numpy() if pd.isna(a) and pd.isna(b)
               else expit(a+b*logit(np.clip(part.raw.to_numpy(),1e-6,1-1e-6))))
    methods=['frozen_logistic','recent_rate','updated_logistic','forward_logistic','continuous_isotonic']
    for name in methods:
        wide=frame.pivot(index='test_row_index',columns='horizon_bins',values=name).sort_index(axis=1)
        values=np.minimum.accumulate(wide.to_numpy(),axis=1)
        lookup={(rid,h):values[i,h-1] for i,rid in enumerate(wide.index) for h in range(1,13)}
        frame[name]=[lookup[(rid,h)] for rid,h in zip(frame.test_row_index,frame.horizon_bins)]
    later=frame[frame.analysis_block.isin(['2024-W09','2024-W10'])][metadata+methods]
    assert len(later)==383*12
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    later.to_csv(output,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    if hashlib.sha256(gzip.decompress(output.read_bytes())).hexdigest()!='4d020f3395c3620431e5f60bf59780805a120565a436e9a7ef3141ec32cd66e0':
        raise ValueError('Rebuilt prediction CSV differs from the frozen scientific input')
    expected=FROZEN/'results/r59_calibration/validated/evaluation_predictions.csv.gz'
    maximum=None
    if expected.exists() and expected!=output:
        reference=pd.read_csv(expected,float_precision='round_trip').sort_values(keys)
        actual=later.sort_values(keys)
        np.testing.assert_allclose(actual[methods],reference[methods],atol=1e-12,rtol=0)
        maximum=float(np.max(abs(actual[methods].to_numpy()-reference[methods].to_numpy())))
    print(json.dumps(dict(output_sha256=sha(output),max_probability_difference=maximum,
                         source_commit='10102a66457aaa9e8c6f5d95cba2e6adc497a22f',refitting=False)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--public-predictions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();rebuild(a.public_predictions,a.output)
