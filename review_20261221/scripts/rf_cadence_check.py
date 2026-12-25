"""Ten-second RF persistence check, not a packet-loss or delivery model.

Place the 16 *_metadata.tar.gz archives from github.com/ConnectedSystemsLab/L2D2
under the data directory below. Run with --strict for uninterrupted readings;
otherwise restart after gaps above five seconds. Only aggregate errors are
published. See Vasisht, Shenoy and Chandra, doi:10.1145/3452296.3472932.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run_l2d2_rf_link_quality import aligned_passes

base=Path(__file__).resolve().parents[1]
data=base/'data/external/validation_candidates_20261213/l2d2/SatelliteLinkData'
strict='--strict' in sys.argv
out=base/'results'/('rf_cadence_dec25' if strict else 'rf_cadence_exact_dec25')
out.mkdir(exist_ok=True)
records=[]
for file in sorted(data.glob('*_metadata.tar.gz')):
    frames,_=aligned_passes(file)
    for frame in frames:
        signal=frame.groupby('epoch').ebno_db.mean().dropna()
        times=signal.index.to_numpy()
        series=signal.to_numpy()
        errors=[]
        gap = np.diff(times)!=1 if strict else np.diff(times)>5
        for idx in np.split(np.arange(len(times)),np.flatnonzero(gap)+1):
            if len(idx)<2: continue
            y=series[idx]
            z=times[idx]-times[idx[0]]
            starts=np.flatnonzero(np.isin(z+10,z))
            if not len(starts): continue
            t=z[starts]
            target=y[np.searchsorted(z,t+10)]
            # Refresh from the latest available reading at each clock tick.
            errors.append(np.stack([np.abs(target-y[np.searchsorted(z,t//k*k,side="right")-1])
                                    for k in (1,10,60,300)],axis=1))
        if errors:
            a=np.concatenate(errors)
            records.append(dict(station=frame.station.iloc[0],satellite=frame.satellite.iloc[0],
                seconds=len(a),**dict(zip(['s1','s10','s60','s300'],a.mean(axis=0)))))
    print(file.name,len(records),flush=True)
df=pd.DataFrame(records)
assert len(df)>0
df['scope']='all'
df.groupby('scope').agg(passes=('seconds','size'),targets=('seconds','sum'),
        **{k:(k,'mean') for k in ['s1','s10','s60','s300']}).to_csv(out/'overall.csv')
for key in ['station','satellite']:
    summary=df.groupby(key).agg(passes=('seconds','size'),targets=('seconds','sum'),
        **{k:(k,'mean') for k in ['s1','s10','s60','s300']})
    summary.to_csv(out/(key+'.csv'))
    print(summary)
print(df.mean(numeric_only=True),df.seconds.sum())
