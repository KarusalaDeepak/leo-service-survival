"""Audit evaluated raw hazard cap without refitting or changing predictions."""
from review_common import ROOT, FROZEN, dump, sha
import numpy as np
import pandas as pd

def main():
    source=FROZEN/'results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz'
    frame=pd.read_csv(source,float_precision='round_trip')
    part=frame[frame.pipeline.eq('competing_risk_uncalibrated')]
    wide=part.pivot(index='test_row_index',columns='horizon_bins',values='predicted_survival').sort_index()
    assert list(wide.columns)==list(range(1,13))
    survival=wide.to_numpy()
    previous=np.column_stack([np.ones(len(wide)),survival[:,:-1]])
    assert np.all(previous>0) and np.all(survival>0)
    hazard=1-survival/previous
    assert np.all(hazard>=-1e-12)
    assert np.all(hazard < .95-1e-10), 'Cannot infer inactive upper cap if any mass reaches it'
    # A binding upper cap would leave a 0.05 consecutive-survival ratio.
    # All previous survival values are positive, so no hidden zero-product
    # ambiguity exists. These ratios identify the evaluated bounded masses.
    out=ROOT/'results/review_math_audit_20261213';out.mkdir(exist_ok=True)
    rows=[]
    for cap in [.90,.95,.99,1.]:
        alternative=np.cumprod(1-np.minimum(hazard,cap),axis=1)
        rows.append(dict(cap=cap,affected_bin_predictions=int((hazard>cap).sum()),
                         maximum_absolute_survival_change=float(np.max(abs(alternative-survival)))))
    pd.DataFrame(rows).to_csv(out/'hazard_cap_sensitivity.csv',index=False)
    dump(out/'manifest.json',dict(status='EXECUTED',source_sha256=sha(source),
         episodes=len(wide),bin_predictions=hazard.size,maximum_inferred_hazard=float(hazard.max()),
         minimum_previous_survival=float(previous.min()),upper_cap_bindings=0,
         method='positive consecutive raw-survival ratios; upper-cap inactivity proven on evaluated records',
         limits='not an audit of unarchived training or future inputs; lower hazard floor unchanged; no refit'))
    print(rows,flush=True)
    print('Maximum hazard:',hazard.max(),flush=True)

if __name__=='__main__':main()
