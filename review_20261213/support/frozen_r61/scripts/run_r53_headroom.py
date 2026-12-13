#!/usr/bin/env python3
"""Replay every R49 headroom cell with fixed R52 corrected forecast variants."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import run_r49_oracle_headroom as old
from run_r52_scheduler_validation import load_curves, canonical_trace
from run_r53_scarce_panel import request_outcomes, compare_traces

q = old.q
ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('edf','frozen','isotonic','perfect_stop_edf','stable_native','stable_snapshot')
KEYS = ['panel','seed','law','pattern','policy']


def build_context():
    q.STOP_OFFSET = 0
    pred=ROOT/'results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz'
    forecast=ROOT/'results/r52_stable_isotonic/forecast_curves.csv'
    overlay=q.r30.PAPER3/'data/external/eos_bench/eos_s1_overlay.json'
    frame,_,_=q.r30.calibrate_and_score(q.r30.load_frozen_predictions(pred))
    ev=frame[frame.analysis_block.isin(q.r30.EVALUATION_BLOCKS)&frame.horizon_bins.eq(12)].sort_values('test_row_index')
    known,_,w=q.r30.ipcw_survival_targets(ev,12)
    pool=q.r32.add_frozen_curves(frame,12).reset_index(drop=True)
    assert len(pool)==208 and len(ev)==383
    assert list(pool.test_row_index)==list(ev[known].test_row_index)
    weights=w[known]/w[known].sum()
    extra=np.maximum(weights-1/len(pool),0)
    residual=np.cumsum(extra/extra.sum());residual[-1]=1
    x,tasks,jobs,fixed,contacts,_=q.make_inputs(overlay,frame,0)
    contacts=[replace(c,rate_gb_s=c.rate_gb_s*.0045) for c in contacts]
    masks,_=old.panel.geometry(contacts,jobs)
    masks['offered_load']=masks['ample']
    stress=float(np.quantile([old.capacity(j,contacts)/j['volume'] for j in jobs],.25))
    frozen=np.array(pool.curve_frozen_logistic.tolist(),dtype=float)
    legacy=np.array(pool.curve_temporal_isotonic.tolist(),dtype=float)
    curves=load_curves(forecast,pool.test_row_index.to_numpy(),legacy)
    return dict(tasks=tasks,jobs=jobs,fixed=fixed,contacts=contacts,storage=x['storage'],masks=masks,
                stress=stress,weights=weights,residual=residual,frozen=frozen,curves=curves,
                failed=~pool.observed_survival_target.to_numpy(bool),steps=pool.duration_bins.to_numpy(int),
                ids=pool.test_row_index.tolist(),inputs={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else 'paper3/eos_s1_overlay.json':q.r31.sha256(p) for p in (pred,forecast,overlay)})


def clip_contacts(contacts, hidden):
    return [replace(c,end=min(c.end,hidden[c.key])) for c in contacts if hidden[c.key]>c.start]


def simulate_exact(*args, **kwargs):
    """Observe unrounded selected actions without changing the selector."""
    original = q.select_action
    selected = []
    def observe(job, contacts, now, *rest, **options):
        choice = original(job, contacts, now, *rest, **options)
        if choice is not None:
            contact, duration = choice
            selected.append((now, job['id'], contact.key, duration))
        return choice
    q.select_action = observe
    try:
        result = q.simulate(*args, **kwargs, capture_actions=True)
    finally:
        q.select_action = original
    assert [(t,j,c,round(d,6)) for t,j,c,d in selected] == result['actions']
    result['actions'] = selected
    return result


def trace_record(result):
    actions=json.dumps(result['actions'],sort_keys=True,separators=(',',':'),allow_nan=False)
    acks=json.dumps(result['acknowledgements'],sort_keys=True,separators=(',',':'),allow_nan=False)
    return dict(trace_sha256=hashlib.sha256(canonical_trace(result).encode()).hexdigest(),
                actions_sha256=hashlib.sha256(actions.encode()).hexdigest(),
                acknowledgements_sha256=hashlib.sha256(acks.encode()).hexdigest(),
                actions=len(result['actions']),acknowledgements=len(result['acknowledgements']))


def init(context):
    global SHARED
    SHARED=context;q.STOP_OFFSET=0


def one(seed):
    c=SHARED;rows=[];traces=[];differences=[]
    draws=[old.panel.assignment(seed,v,c['weights'],c['residual']) for v in c['contacts']]
    for z,law in enumerate(('uniform','ipcw')):
        ids=np.array([p[z] for p in draws],int)
        hidden={v.key:v.start+int(c['steps'][i])*300 if c['failed'][i] else float('inf') for v,i in zip(c['contacts'],ids)}
        catalogs={}
        for variant in ('legacy_snapshot','stable_native','stable_snapshot'):
            catalogs[variant]=[replace(v,frozen=tuple(c['frozen'][i]),isotonic=tuple(c['curves'][variant][i])) for v,i in zip(c['contacts'],ids)]
        specifications=[('headroom',pattern,c['stress'] if pattern=='offered_load' else 1.3,keys) for pattern,keys in c['masks'].items()]
        specifications += [('ladder',f'load_{load}',load,c['masks']['ample']) for load in (2.6,5.2,10.4,20.8)]
        for panel,pattern,load,keys in specifications:
            originals={v:[x for x in cs if x.key in keys] for v,cs in catalogs.items()}
            clipped=clip_contacts(originals['legacy_snapshot'],hidden)
            ceiling=old.upper(c['jobs'],clipped,load)
            cell_traces={}
            for policy in POLICIES:
                variant=policy if policy.startswith('stable_') else 'legacy_snapshot'
                oracle=policy=='perfect_stop_edf'
                mode='edf' if oracle else ('isotonic' if policy.startswith('stable_') else policy)
                r=simulate_exact(c['tasks'],c['jobs'],c['fixed'],clipped if oracle else originals[variant],hidden,c['storage'],mode,load,10)
                assert 0<=r['request_count_completed']<=ceiling and 0<=r['goodput']<=1+1e-7
                if oracle:assert abs(r['post_stop_seconds'])<1e-6
                key=dict(panel=panel,seed=seed,law=law,pattern=pattern,policy=policy)
                rows.append(dict(**key,load=load,completed=r['request_count_completed'],volume=r['goodput'],occupied=r['occupied_seconds'],ceiling=ceiling,
                                 chunks=r['chunks'],stalled_acks=r['stalled_acks'],recovery_starts=r['recovery_starts'],**trace_record(r)))
                # Full traces are retained for the three isotonic variants. Baseline hashes cover all six arms.
                if policy in ('isotonic','stable_native','stable_snapshot'):
                    cell_traces[policy]=dict(actions=r['actions'],acknowledgements=r['acknowledgements'],requests=request_outcomes(r,c,load))
                    traces.append(dict(**key,**cell_traces[policy]))
            for label,left,right in (('correction','stable_native','isotonic'),('query_precision','stable_snapshot','stable_native')):
                differences.append(dict(panel=panel,seed=seed,law=law,pattern=pattern,comparison=label,**compare_traces(cell_traces[left],cell_traces[right])))
    return rows,traces,differences


def validate_archives(cells):
    checks=[]
    for panel,folder in (('headroom','r49_oracle_headroom'),('ladder','r49_oracle_intermediate')):
        archived=pd.read_csv(ROOT/'results'/folder/'cells.csv').set_index(['seed','law','pattern','policy']).sort_index()
        actual=cells[(cells.panel==panel)&cells.policy.isin(POLICIES[:4])].set_index(['seed','law','pattern','policy']).sort_index()
        assert actual.index.equals(archived.index)
        columns=['load','completed','volume','occupied','ceiling']
        delta=(actual[columns]-archived[columns]).abs()
        np.testing.assert_allclose(actual[columns],archived[columns],atol=1e-7,rtol=0)
        checks.append(dict(panel=panel,cells=len(actual),max_absolute_difference=delta.max().to_dict()))
    return checks


def compare(cells):
    rows=[]
    for panel,group in cells.groupby('panel'):
        idx=['seed','law','pattern']
        base=group[group.policy=='isotonic'].set_index(idx)
        native=group[group.policy=='stable_native'].set_index(idx)
        snapshot=group[group.policy=='stable_snapshot'].set_index(idx)
        assert base.index.equals(native.index) and native.index.equals(snapshot.index)
        for label,left,right in (('correction',native,base),('query_precision',snapshot,native)):
            for key in left.index:
                a,b=left.loc[key],right.loc[key]
                rows.append(dict(panel=panel,seed=key[0],law=key[1],pattern=key[2],comparison=label,load=a['load'],
                    changed_trace=a.trace_sha256!=b.trace_sha256,changed_actions=a.actions_sha256!=b.actions_sha256,
                    changed_acknowledgements=a.acknowledgements_sha256!=b.acknowledgements_sha256,
                    completed_delta=a.completed-b.completed,volume_pp_delta=100*(a.volume-b.volume),occupied_delta=a.occupied-b.occupied,
                    chunks_delta=a.chunks-b.chunks,stalled_acks_delta=a.stalled_acks-b.stalled_acks,recovery_starts_delta=a.recovery_starts-b.recovery_starts))
    return pd.DataFrame(rows)


def intervals(cells):
    rows=[]
    # Every original engineered all-contact load remains pointwise and paired.
    selected=cells[(cells.panel=='ladder')|cells.pattern.eq('offered_load')]
    for (panel,law,pattern,load),g in selected.groupby(['panel','law','pattern','load']):
        for metric,scale in (('completed',1),('volume',100)):
            p=g.pivot(index='seed',columns='policy',values=metric).sort_index()
            assert len(p)==20 and not p.isna().any().any()
            draws=np.random.default_rng(4901).integers(20,size=(20000,20))
            for left,right in [('stable_native','edf'),('stable_native','frozen'),('stable_native','isotonic'),('perfect_stop_edf','edf')]:
                d=(p[left]-p[right]).to_numpy()*scale
                lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
                rows.append(dict(panel=panel,law=law,pattern=pattern,load=load,metric=metric,left=left,right=right,difference=d.mean(),lo95=lo,hi95=hi))
    return pd.DataFrame(rows)


def run(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    context=build_context(); collected=[]; details=[]
    with (out/'isotonic_traces.jsonl').open('w') as handle:
        with mp.get_context('spawn').Pool(workers,initializer=init,initargs=(context,)) as pool:
            for seed,(rows,traces,changes) in enumerate(pool.imap(one,range(20))):
                collected.extend(rows);details.extend(changes)
                for trace in traces:handle.write(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
                print('headroom verified assignment',seed,flush=True)
    cells=pd.DataFrame(collected).sort_values(KEYS).reset_index(drop=True)
    assert len(cells)==6480 and not cells.duplicated(KEYS).any()
    checks=validate_archives(cells)
    cells.to_csv(out/'cells.csv',index=False)
    comparisons=compare(cells)
    detail=pd.DataFrame(details).drop(columns=['changed_trace'])
    comparisons=comparisons.merge(detail,on=['panel','seed','law','pattern','comparison'],validate='one_to_one')
    comparisons.to_csv(out/'paired_changes.csv',index=False)
    intervals(cells).to_csv(out/'intervals.csv',index=False)
    cells.assign(group=cells.pattern.where(~cells.pattern.str.startswith('new'),'additional_20')).groupby(['panel','law','group','policy'])[['load','completed','volume','occupied','ceiling']].mean().to_csv(out/'means.csv')
    comparisons.groupby(['panel','law','pattern','comparison']).agg(cells=('seed','size'),changed_traces=('changed_trace','sum'),changed_actions=('changed_actions','sum'),changed_acknowledgements=('changed_acknowledgements','sum'),completed_delta=('completed_delta','mean'),volume_pp_delta=('volume_pp_delta','mean'),occupied_delta=('occupied_delta','mean')).to_csv(out/'change_summary.csv')
    summary=dict(archive_checks=checks,cells=len(cells),paired_comparisons=len(comparisons),seeds=20,policies=list(POLICIES),engineered_load=context['stress'],episode_ids=context['ids'],inputs=context['inputs'],max_query_forecast_delta=float(np.abs(context['curves']['stable_native']-context['curves']['stable_snapshot']).max()),source_sha256={p.name:q.r31.sha256(p) for p in (Path(__file__),Path(q.__file__),ROOT/'docs/r53_headroom_protocol.md')})
    (out/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(archive_cells=sum(v['cells'] for v in checks),comparisons=comparisons.groupby('comparison')[['changed_trace','changed_actions','changed_acknowledgements']].sum().to_dict()),indent=2),flush=True)

def plot_results(output: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=pd.read_csv(output/'cells.csv')
    changes=pd.read_csv(output/'paired_changes.csv')
    selected=cells[(cells.panel=='ladder')|cells.pattern.isin(('ample','offered_load'))]
    colors={'edf':'#333333','frozen':'#d68c17','isotonic':'#777777','stable_native':'#167a73','perfect_stop_edf':'#6560a5'}
    labels={'edf':'EDF','frozen':'Frozen','isotonic':'Legacy isotonic','stable_native':'Corrected isotonic','perfect_stop_edf':'Perfect-stop EDF'}
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.5),sharex=True)
    for row,law in enumerate(('uniform','ipcw')):
        means=selected[selected.law==law].groupby(['load','policy'])[['completed','volume']].mean().reset_index()
        for col,(metric,mult,label) in enumerate((('completed',1,'Completions / 100 released'),('volume',100,'Delivered offered bytes (%)'))):
            ax=axes[row,col]
            for policy in ('edf','frozen','isotonic','stable_native','perfect_stop_edf'):
                part=means[means.policy==policy].sort_values('load')
                ax.plot(part.load,part[metric]*mult,color=colors[policy],label=labels[policy],lw=1.3,
                        linestyle='--' if policy=='isotonic' else '-',marker='o' if policy=='stable_native' else None,
                        fillstyle='none',markersize=5)
            ax.set_xscale('log',base=2);ax.grid(alpha=.2);ax.set_ylim(bottom=0)
            ax.set_ylabel(label,fontsize=9);ax.set_title(law.upper()+' assignment',fontsize=10)
            if row==1:ax.set_xlabel('Offered-load multiplier',fontsize=9)
            ticks=sorted(means.load.unique());ax.set_xticks(ticks,[f'{x:g}' if x<25 else f'{x:.2f}*' for x in ticks],fontsize=8,rotation=30,ha='right')
            ax.tick_params(axis='y',labelsize=8)
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=3,fontsize=8,bbox_to_anchor=(.5,.025))
    correction=changes[changes.comparison=='correction']
    note=f"Corrected vs. legacy: {int(correction.changed_trace.sum())}/{len(correction)} changed full trajectories. *Engineered shortage."
    fig.text(.5,.005,note,ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.12,1,1))
    fig.savefig(output/'fig_r53_headroom.pdf',bbox_inches='tight')
    fig.savefig(output/'fig_r53_headroom.png',dpi=200,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);ap.add_argument('--workers',type=int,default=1)
    args=ap.parse_args();run(args.output,args.workers);plot_results(args.output)
