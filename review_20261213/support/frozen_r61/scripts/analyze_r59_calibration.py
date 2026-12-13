#!/usr/bin/env python3
"""Validation-only IPCW calibration estimates; never updates a predictor.

See docs/r59_calibration_protocol.md. Historical artifacts are read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import sys
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT/'src/leo_service_survival/metrics.py'
_spec = importlib.util.spec_from_file_location('r59_frozen_metrics', METRICS)
_metrics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metrics)
HORIZONS = (2, 6, 12)
EDGES = np.array([*np.arange(0, 10)/10, .95, 1.])
METHODS = ('frozen_logistic','recent_rate','updated_logistic','forward_logistic','continuous_isotonic')
CLIP = 1e-6
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 59059
CONSTANT_RANGE = 1e-10
CONDITION_LIMIT = 1e12
SCORE_TOL = 1e-10
DEVELOPMENT = ('2024-W07','2024-W08')
EVALUATION = ('2024-W09','2024-W10')


def validate_arrays(y, p, w):
    y,p,w = [np.asarray(a,dtype=float) for a in (y,p,w)]
    if y.ndim != 1 or p.shape != y.shape or w.shape != y.shape:
        raise ValueError('equal one-dimensional arrays required')
    if not all(np.isfinite(a).all() for a in (y,p,w)):
        raise ValueError('finite targets, probabilities and weights required')
    if not np.isin(y,[0.,1.]).all() or np.any((p<0)|(p>1)) or np.any(w<0):
        raise ValueError('binary targets, bounded probabilities and nonnegative weights required')
    return y,p,w


def support(w):
    w=np.asarray(w,float); positive=w[w>0]
    if not np.isfinite(w).all() or (w<0).any():
        raise ValueError('finite nonnegative weights required')
    if not len(positive):return dict(positive_weight_n=0,sum_weights=0.,sum_squared_weights=0.,ess=0.)
    scaled=positive/positive.max()
    return dict(positive_weight_n=len(positive),sum_weights=float(positive.sum()),
                sum_squared_weights=float(positive@positive),ess=float(scaled.sum()**2/(scaled@scaled)))


def reliability(y,p,w,edges=EDGES):
    y,p,w=validate_arrays(y,p,w);edges=np.asarray(edges,float)
    if edges.ndim!=1 or len(edges)<2 or edges[0]!=0 or edges[-1]!=1 or (np.diff(edges)<=0).any():
        raise ValueError('strictly increasing zero-to-one bin edges required')
    which=np.minimum(np.searchsorted(edges,p,side='right')-1,len(edges)-2)
    rows=[]
    for i,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
        mask=which==i;s=support(w[mask]);total=s['sum_weights']
        rows.append(dict(bin_index=i,left=float(left),right=float(right),n=int(mask.sum()),
                         **s,failures=int(np.sum(mask&(w>0)&(y==0))),survivors=int(np.sum(mask&(w>0)&(y==1))),
                         predicted=float(w[mask]@p[mask]/total) if total else None,
                         observed=float(w[mask]@y[mask]/total) if total else None,
                         status='empty' if not total else 'low_support' if s['positive_weight_n']<20 else 'supported'))
    return pd.DataFrame(rows)


def calibration_fit(y,p,w):
    """Unpenalized weighted logistic diagnostic, with explicit unsupported fits."""
    y,p,w=validate_arrays(y,p,w)
    out=dict(**support(w),offset_intercept=None,joint_intercept=None,slope=None,
             offset_status='no_support',joint_status='no_support',score_max=None,
             information_condition=None,iterations=0,logit_clipped_n=int(np.sum((w>0)&((p<CLIP)|(p>1-CLIP)))))
    keep=w>0
    if not keep.any():return out
    y,p,w=y[keep],p[keep],w[keep];w=w/w.sum();x=logit(np.clip(p,CLIP,1-CLIP))
    rate=float(w@y)
    if len(np.unique(y))<2:
        out.update(offset_status='one_outcome_class',joint_status='one_outcome_class');return out
    offset=brentq(lambda a:float(w@(expit(a+x)-y)),-80.,80.,xtol=1e-13)
    out.update(offset_intercept=float(offset),offset_status='ok')
    if np.ptp(x)<=CONSTANT_RANGE:
        out['joint_status']='constant_logit_design';return out
    x0,x1=x[y==0],x[y==1]
    if x0.max()<x1.min() or x1.max()<x0.min():
        out['joint_status']='complete_separation';return out
    if x0.max()<=x1.min() or x1.max()<=x0.min():
        out['joint_status']='quasi_complete_separation';return out
    raw=np.column_stack([np.ones(len(x)),x])
    if np.linalg.cond(raw.T@(w[:,None]*raw))>CONDITION_LIMIT:
        out['joint_status']='ill_conditioned_design';return out
    mean=float(w@x);scale=float(np.sqrt(w@((x-mean)**2)))
    design=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    theta=np.array([logit(rate),0.])
    def loss(t):
        z=design@t;return float(w@(np.logaddexp(0,z)-y*z))
    for iteration in range(1,201):
        prob=expit(design@theta)
        grad=design.T@(w*(prob-y))
        info=design.T@((w*prob*(1-prob))[:,None]*design)
        if not np.isfinite(info).all() or np.linalg.cond(info)>CONDITION_LIMIT:
            out.update(joint_status='ill_conditioned_information',iterations=iteration);return out
        if abs(grad).max()<SCORE_TOL:break
        try:step=np.linalg.solve(info,grad)
        except np.linalg.LinAlgError:
            out.update(joint_status='singular_information',iterations=iteration);return out
        size=1.;current=loss(theta)
        # At an optimum the requested decrease can be below the precision of
        # the scalar log-likelihood although the score can still be improved.
        # A machine-roundoff allowance avoids rejecting the full Newton step;
        # the separate normalized/raw score checks remain authoritative.
        rounding=8*np.finfo(float).eps*max(1.,abs(current))
        while size>2**-40 and loss(theta-size*step)>current-1e-4*size*float(grad@step)+rounding:size/=2
        if size<=2**-40:
            out.update(joint_status='line_search_failed',iterations=iteration);return out
        theta-=size*step
    else:
        out.update(joint_status='nonconvergence',iterations=200);return out
    beta=float(theta[1]/scale);alpha=float(theta[0]-beta*mean)
    prob=expit(alpha+beta*x);score=raw.T@(w*(prob-y))
    info=raw.T@((w*prob*(1-prob))[:,None]*raw)
    condition=float(np.linalg.cond(info))
    out.update(score_max=float(abs(score).max()),information_condition=condition,iterations=iteration)
    if not np.isfinite([alpha,beta,condition]).all() or condition>CONDITION_LIMIT:
        out['joint_status']='ill_conditioned_information';return out
    if abs(score).max()>1e-8:
        out['joint_status']='score_check_failed';return out
    out.update(joint_intercept=alpha,slope=beta,joint_status='ok')
    return out


def strict_merge(left,right,keys,columns):
    if left.duplicated(keys).any() or right.duplicated(keys).any():raise ValueError('duplicate input key')
    merged=left.merge(right[keys+columns],on=keys,how='outer',indicator=True,validate='one_to_one')
    if not merged['_merge'].eq('both').all():raise ValueError('missing or unmatched input key')
    return merged.drop(columns='_merge')


def load_predictions(root=ROOT):
    """Reconstruct only saved/dev-only curves; no evaluation-dependent fitting."""
    source=root/'results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz'
    full=pd.read_csv(source,float_precision='round_trip')
    selected=full[full.pipeline.isin(['competing_risk_uncalibrated','calibrated_competing_risk'])].copy()
    keys=['test_row_index','horizon_bins']
    raw=selected[selected.pipeline.eq('competing_risk_uncalibrated')].drop(columns='pipeline').rename(columns={'predicted_survival':'raw'})
    frozen=selected[selected.pipeline.eq('calibrated_competing_risk')][keys+['predicted_survival']].rename(columns={'predicted_survival':'frozen_logistic'})
    frame=strict_merge(raw,frozen,keys,['frozen_logistic'])
    if len(frame)!=821*12 or set(frame.analysis_block)!=set(DEVELOPMENT+EVALUATION):raise ValueError('canonical821episodecohortrequired')
    if frame.groupby('test_row_index').horizon_bins.apply(lambda x:set(x)==set(range(1,13))).eq(False).any():raise ValueError('all12horizonsrequired')
    if frame.groupby('test_row_index').episode_id.nunique().max()!=1:raise ValueError('episodeidentitychangesacrosshorizons')
    corrected=pd.read_csv(root/'results/r52_stable_isotonic/forecast_curves.csv',float_precision='round_trip').rename(columns={'stable_native':'continuous_isotonic','frozen':'r52_frozen'})
    frame=strict_merge(frame,corrected,keys,['continuous_isotonic','r52_frozen'])
    np.testing.assert_allclose(frame.r52_frozen,frame.frozen_logistic,rtol=0,atol=1e-12)
    for h,part in frame.groupby('horizon_bins'):
        dev=part[part.analysis_block.isin(DEVELOPMENT)]
        _,y,w=_metrics.ipcw_survival_targets(dev,h)
        frame.loc[part.index,'recent_rate']=float(w@y/w.sum())
    for method,filename,key in [('updated_logistic','fixed_coefficients.csv','horizon_bins'),('forward_logistic','forward_coefficients.csv','minutes')]:
        coefficients=pd.read_csv(root/'results/r38_calibration'/filename,float_precision='round_trip').set_index(key)
        if len(coefficients)!=12 or not coefficients.index.is_unique:raise ValueError('unique12horizoncoefficientsrequired')
        if method=='updated_logistic' and (not coefficients.fit_blocks.eq('W07-W08 only').all() or not coefficients.c.eq(.03).all()):raise ValueError('fixedcoefficientprovenancechanged')
        for h,part in frame.groupby('horizon_bins'):
            a,b=coefficients.loc[h if key=='horizon_bins' else h*5,['intercept','slope']]
            if pd.isna(a) and pd.isna(b):p=part.frozen_logistic.to_numpy(float)
            elif np.isfinite([a,b]).all():p=expit(a+b*logit(np.clip(part.raw.to_numpy(float),CLIP,1-CLIP)))
            else:raise ValueError('incompletecoefficientpair')
            frame.loc[part.index,method]=p
    for method in METHODS:
        wide=frame.pivot(index='test_row_index',columns='horizon_bins',values=method).sort_index(axis=1)
        if not np.isfinite(wide.to_numpy()).all() or np.any((wide.to_numpy()<0)|(wide.to_numpy()>1)):raise ValueError('invalidcurve')
        values=np.minimum.accumulate(wide.to_numpy(),axis=1)
        lookup={(rid,h):values[i,h-1] for i,rid in enumerate(wide.index) for h in range(1,13)}
        frame[method]=[lookup[(rid,h)] for rid,h in zip(frame.test_row_index,frame.horizon_bins)]
    later=frame[frame.analysis_block.isin(EVALUATION)].copy()
    if later.test_row_index.nunique()!=383 or len(later)!=383*12:raise ValueError('canonical383updateevaluationrequired')
    return later


def reconstruct_metadata(source_archive, raw_dir, root=ROOT):
    """Hash-verified source reconstruction for dates, never predictor fitting."""
    sys.path.insert(0,str(root/'src'))
    from leo_service_survival.data import build_wetlinks_episodes, calendar_block_split
    reference=json.loads((root/'results/r50_explainability/manifest.json').read_text())
    expected=reference['source_hashes']
    if hashlib.sha256((root/'src/leo_service_survival/data.py').read_bytes()).hexdigest()!=reference['source_code_hashes']['src/leo_service_survival/data.py']:
        raise ValueError('episodebuilderchangedfromR50')
    raw_dir.mkdir(parents=True,exist_ok=True)
    with ZipFile(source_archive) as archive:
        for filename,digest in expected.items():
            member=archive.getinfo(filename)
            if member.file_size>25000000:raise ValueError('sourcearchiveuncompressedlimit')
            data=archive.read(member)
            if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('noncanonicalrawsource')
            destination=raw_dir/filename
            if destination.exists():
                if destination.is_symlink() or hashlib.sha256(destination.read_bytes()).hexdigest()!=digest:raise ValueError('existingrawsourcemismatch')
            else:
                with destination.open('xb') as handle:handle.write(data)
    data=build_wetlinks_episodes(raw_dir)
    _,_,test=calendar_block_split(data.frame)
    stored=pd.read_csv(root/'results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz',float_precision='round_trip')
    stored=stored[stored.pipeline.eq('competing_risk_uncalibrated')&stored.horizon_bins.eq(12)].sort_values('test_row_index')
    np.testing.assert_array_equal(test.episode_id.to_numpy(),stored.episode_id.to_numpy())
    np.testing.assert_array_equal(test.site.to_numpy(),stored.site.to_numpy())
    np.testing.assert_array_equal(test.calendar_block.to_numpy(),stored.calendar_block.to_numpy())
    np.testing.assert_array_equal(np.minimum(test.duration_bins.to_numpy(),13),stored.duration_bins.to_numpy())
    np.testing.assert_array_equal(np.where(test.duration_bins.to_numpy()>12,0,test.event.to_numpy()),stored.event.to_numpy())
    # Exact source/builder identity and full feature coverage are independently
    # checked; no old serialized per-row feature matrix is available to compare.
    coverage=pd.read_csv(root/'results/reviewer_prediction_release/wetlinks_preimputation_feature_coverage.csv')
    coverage=coverage[coverage.partition.eq('test')].set_index('feature')
    for name in data.feature_columns:
        finite=int(np.isfinite(pd.to_numeric(test[name],errors='coerce').to_numpy(float)).sum())
        if finite!=int(coverage.loc[name,'finite_before_imputation']):raise ValueError('featurecoveragemismatch')
    metadata=test[['episode_id','site','calendar_block','start_time']].copy()
    metadata['test_row_index']=stored.test_row_index.to_numpy()
    metadata['as_recorded_day']=metadata.start_time.dt.strftime('%Y-%m-%d')
    selected=pd.read_csv(root/'results/r50_explainability/selected_episodes.csv')
    compare=metadata.set_index('test_row_index').loc[selected.test_row_index,'start_time']
    np.testing.assert_array_equal(compare.to_numpy(),pd.to_datetime(selected.start_time,utc=True).to_numpy())
    audit=dict(original_episodes=len(test),aligned_episode_ids=True,aligned_site_calendar=True,
               aligned_truncated_duration_event=True,feature_coverage_columns=len(data.feature_columns),
               identical_builder_to_R50=True,old_serialized_feature_matrix_available=False,
               timezone='naivesourcetimestamps;builderutcconversionnotindependentlyverified;asrecordeddaygroups',
               source_member_sha256=expected,archive_sha256=hashlib.sha256(Path(source_archive).read_bytes()).hexdigest(),
               feature_matrix_sha256=hashlib.sha256(test[list(data.feature_columns)].to_csv(index=False,float_format='%.17g').encode()).hexdigest())
    return metadata,audit


def synchronized_day_samples(frame, repetitions=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    days=sorted(frame.as_recorded_day.unique());rng=np.random.Generator(np.random.PCG64(seed))
    groups={day:frame[frame.as_recorded_day.eq(day)] for day in days}
    for draw in range(repetitions):
        chosen=rng.choice(days,len(days),replace=True)
        yield draw,chosen,pd.concat([groups[day] for day in chosen],ignore_index=True)


def bootstrap_diagnostics(frame):
    metrics=[];bins=[];draws=[]
    for draw,chosen,sample in synchronized_day_samples(frame):
        rr,bb=diagnostic_rows(sample,'bootstrap','bootstrap')
        metrics.extend([dict(draw=draw,**row) for row in rr])
        # Bin membership is fixed by saved probabilities, not re-estimated.
        for h,part in sample[sample.horizon_bins.isin(HORIZONS)].groupby('horizon_bins'):
            _,y,w=_metrics.ipcw_survival_targets(part,h)
            for method in METHODS:
                for row in reliability(y,part[method].to_numpy(float),w).to_dict('records'):
                    bins.append(dict(draw=draw,minutes=h*5,method=method,**row))
        draws.append(dict(draw=draw,days=json.dumps(chosen.tolist()),episodes=sample.test_row_index.size//12))
        if (draw+1)%100==0:print(f'completed{draw+1}/{BOOTSTRAP_DRAWS}daydraws',flush=True)
    return pd.DataFrame(metrics),pd.DataFrame(bins),pd.DataFrame(draws)


def conditional_intervals(frame,keys,columns):
    rows=[]
    for key,part in frame.groupby(keys,dropna=False):
        key=(key,) if len(keys)==1 else key
        for column in columns:
            values=pd.to_numeric(part[column],errors='coerce').to_numpy(float)
            finite=values[np.isfinite(values)]
            lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
            rows.append(dict(**dict(zip(keys,key)),metric=column,lo95=float(lo),hi95=float(hi),
                             finite_draws=len(finite),total_draws=len(part),
                             status='no_estimable_draws' if not len(finite) else 'conditional_on_estimable_draws' if len(finite)<len(part) else 'all_draws_estimable'))
    return pd.DataFrame(rows)


def diagnostic_rows(frame,label,scope):
    rows=[];bins=[]
    for h,part in frame[frame.horizon_bins.isin(HORIZONS)].groupby('horizon_bins'):
        known,y,w=_metrics.ipcw_survival_targets(part,h)
        for method in METHODS:
            p=part[method].to_numpy(float);fit=calibration_fit(y,p,w)
            row=dict(scope=scope,cell=label,minutes=h*5,method=method,episodes=len(part),
                     failures=int(np.sum(known&(y==0))),survivors=int(np.sum(known&(y==1))),unknown=int((~known).sum()),weights_at_floor_bound_n=int(np.sum(w>=1000)),
                     mean_prediction_all=float(p.mean()),observed=float(w@y/w.sum()) if w.sum() else None,
                     mean_prediction_weighted=float(w@p/w.sum()) if w.sum() else None,
                     observed_minus_predicted_weighted=float(w@(y-p)/w.sum()) if w.sum() else None,
                     observed_minus_prediction_all=float(w@y/w.sum()-p.mean()) if w.sum() else None,**fit)
            rows.append(row)
            if scope=='pooled':
                bb=reliability(y,p,w);bb['minutes']=5*h;bb['method']=method;bins.append(bb)
    return rows,bins


def run(output, source_archive, raw_dir):
    protocol=ROOT/'docs/r59_calibration_protocol.md'
    if 'Status: FROZEN' not in protocol.read_text():raise RuntimeError('coordinator protocol freeze required')
    if output.exists():raise FileExistsError('new output directory required')
    frame=load_predictions()
    metadata,metadata_audit=reconstruct_metadata(source_archive,raw_dir)
    frame=frame.merge(metadata[['test_row_index','as_recorded_day']],on='test_row_index',how='left',validate='many_to_one')
    if frame.as_recorded_day.isna().any() or frame.as_recorded_day.nunique()!=14:raise ValueError('fourteenverifieddaygroupsrequired')
    rows,bins=diagnostic_rows(frame,'all383','pooled')
    cells=sorted(set(zip(frame.site,frame.analysis_block)))
    if len(cells)!=4:raise ValueError('expectedfourfixedsitebyblockcells')
    for site,block in cells:
        mask=frame.site.eq(site)&frame.analysis_block.eq(block)
        for selected,label,scope in [(frame[mask],f'{site}|{block}','site_block'),(frame[~mask],f'omit:{site}|{block}','leave_one_cell_out')]:
            part,_=diagnostic_rows(selected,label,scope);rows.extend(part)
    for name,column in [('site','site'),('block','analysis_block')]:
        for value in sorted(frame[column].unique()):
            part,_=diagnostic_rows(frame[frame[column].ne(value)],f'omit:{value}',f'leave_one_{name}_out');rows.extend(part)
    summary=pd.DataFrame(rows);reliability_frame=pd.concat(bins,ignore_index=True)
    boot,bootbins,draws=bootstrap_diagnostics(frame)
    ci=conditional_intervals(boot,['minutes','method'],['observed_minus_predicted_weighted','observed_minus_prediction_all','offset_intercept','joint_intercept','slope','ess'])
    binci=conditional_intervals(bootbins,['minutes','method','bin_index'],['observed','predicted'])
    output.mkdir(parents=True,exist_ok=False)
    summary.to_csv(output/'calibration_diagnostics.csv',index=False,float_format='%.17g')
    reliability_frame.to_csv(output/'reliability_bins.csv',index=False,float_format='%.17g')
    frame[['test_row_index','episode_id','site','analysis_block','duration_bins','event','horizon_bins',*METHODS]].to_csv(output/'evaluation_predictions.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    metadata.to_csv(output/'verified_episode_calendar.csv',index=False)
    (output/'metadata_alignment.json').write_text(json.dumps(metadata_audit,indent=2,allow_nan=False)+'\n')
    ci.to_csv(output/'conditional_day_intervals.csv',index=False,float_format='%.17g')
    binci.to_csv(output/'reliability_day_intervals.csv',index=False,float_format='%.17g')
    draws.to_csv(output/'synchronized_day_draws.csv',index=False)
    for filename,table in [('day_bootstrap_diagnostics.csv.gz',boot),('day_bootstrap_reliability.csv.gz',bootbins)]:
        table.to_csv(output/filename,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    _plot(reliability_frame,output,binci)
    inputs=[ROOT/'results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz',ROOT/'results/r52_stable_isotonic/forecast_curves.csv',*[ROOT/'results/r38_calibration'/f for f in ['fixed_coefficients.csv','forward_coefficients.csv']],ROOT/'results/r50_explainability/manifest.json',ROOT/'results/r50_explainability/selected_episodes.csv',ROOT/'results/reviewer_prediction_release/wetlinks_preimputation_feature_coverage.csv',ROOT/'src/leo_service_survival/data.py',ROOT/'src/leo_service_survival/parameters.py']
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(status='EXECUTED_VALIDATION_DIAGNOSTICS_NOT_RECALIBRATION',cohort=383,original_test_cohort=821,
                  horizons_minutes=[10,30,60],methods=METHODS,bin_edges=EDGES.tolist(),scope_rows=len(summary),
                  uncertainty='1000synchronizedasrecordeddaybootstrap;Grefit;finitefitconditionalpercentiles;notindependentcampaignCI',
                  bootstrap_draws=BOOTSTRAP_DRAWS,bootstrap_seed=BOOTSTRAP_SEED,calendar_days=14,
                  fitted_predictor_on_evaluation=False,ipcw_convention='censorfirstpostboundaryG;floor.001',
                  tolerances=dict(logit_clip=CLIP,constant_logit_range=CONSTANT_RANGE,condition_limit=CONDITION_LIMIT,normalized_score_tolerance=SCORE_TOL),
                  source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),protocol,METRICS,*inputs]},
                  output_sha256={p.name:digest(p) for p in sorted(output.iterdir())})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    return summary


def _plot(bins,output,intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=plt.cm.tab10(np.arange(5));markers=['o','s','^','D','P']
    names=['Frozen logistic','Recent rate','Fixed updated logistic','Forward logistic','Continuous isotonic']
    fig,axes=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
    for col,h in enumerate([10,30,60]):
        for row,limits in enumerate([(0,1),(.5,1)]):
            ax=axes[row,col];ax.plot(limits,limits,color='.6',linestyle='--',linewidth=.8)
            for method,color,marker,name in zip(METHODS,colors,markers,names):
                part=bins[(bins.minutes==h)&(bins.method==method)&bins.positive_weight_n.gt(0)]
                ax.scatter(part.predicted,part.observed,s=15+2*np.sqrt(part.ess),color=color,marker=marker,label=name,alpha=.8)
                limits_table=intervals[(intervals.minutes==h)&intervals.method.eq(method)&intervals.metric.eq('observed')]
                joined=part.merge(limits_table,on='bin_index',suffixes=('','_ci'))
                ax.vlines(joined.predicted,joined.lo95,joined.hi95,color=color,alpha=.45,linewidth=.7)
            ax.set(xlim=limits,ylim=limits,xlabel='IPCW-weighted predicted survival',ylabel='IPCW-weighted observed survival',title=f'{h}minutes'+(' (fixed upper-half view)' if row else ''))
            ax.set_aspect('equal');ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncols=3,fontsize=8)
    for ext in ['pdf','png']:fig.savefig(output/f'reliability_diagram.{ext}',dpi=200)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'results/r59_calibration/validated')
    parser.add_argument('--source-archive',type=Path,required=True)
    parser.add_argument('--raw-dir',type=Path,required=True)
    args=parser.parse_args();run(args.output,args.source_archive,args.raw_dir)
