#!/usr/bin/env python3
"""Independent R60 physical, causal calendar, class and paired-inference checks."""
import argparse,csv,gzip,hashlib,json,math
from collections import defaultdict,deque
from pathlib import Path
import numpy as np
from audit_r58_validation import validate_trace as physical_validate
from analyze_r60_reservations import analyze_trace


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_trace(record,public_context,hidden_onsets,overhead=10.,residual_rate=0.):
    """Explicitly separate unchanged physical laws from new calendar semantics."""
    trace=record.get('trace',record)
    physical={k:v for k,v in trace.items() if k not in ('reservation_slots','reservation_events','reservation_releases')}
    metrics=record.get('metrics',{})
    result=physical_validate(dict(trace=physical,metrics=metrics),public_context,hidden_onsets,overhead,residual_rate)
    accounting=analyze_trace(trace,public_context,hidden_onsets,overhead)
    result.update(accounting['metrics'])
    return result


def hidden_assignments(results,cache):
    import run_r53_headroom as reference
    base=reference.build_context()
    with gzip.open(results/'full_traces.jsonl.gz','rt') as f:
        for line in f:
            trace=json.loads(line);seed,law=int(trace['seed']),trace['law'];assert law in ('uniform','ipcw')
            if (seed,law) not in cache:
                z=0 if law=='uniform' else 1
                cache[seed,law]={c.key:c.start+int(base['steps'][i])*300 if base['failed'][i] else math.inf
                    for c in base['contacts'] for i in [reference.old.panel.assignment(seed,c,base['weights'],base['residual'])[z]]}
            yield trace,cache[seed,law]


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def key(row):return row['workload'],int(row['seed']),row['law'],float(row['rho']),row['arm']


def close(a,b,tol=1e-12):
    assert math.isfinite(float(a)) and math.isfinite(float(b))
    assert abs(float(a)-float(b))<=tol,(a,b,tol)


def inference_audit(results):
    import pandas as pd
    frame=pd.read_csv(results/'runs.csv');saved=pd.read_csv(results/'paired_intervals.csv')
    seeds=sorted(frame.seed.unique());workloads=sorted(frame.workload.unique())
    assert len(seeds)==12 and len(workloads)==8
    rng=np.random.default_rng(60060);sd=rng.integers(12,size=(20000,12));wd=rng.integers(4,size=(20000,4))
    # Independent multiplicity-matrix reconstruction, rather than the runner's
    # doubly indexed bootstrap arrays. The RNG and paired draw order are frozen.
    sw=np.array([np.bincount(draw,minlength=12) for draw in sd])
    ww=np.array([np.bincount(draw,minlength=4) for draw in wd])
    def resample(delta):return np.einsum('bi,ij,bj->b',ww,delta,sw,optimize=True)/48.
    assert len(saved)==320,'missing or additional predeclared interval rows'
    assert not saved.duplicated(['load','law','rho','metric','left','right']).any()
    errors=[];cells=0;family_rows=0
    for row in saved.itertuples(index=False):
        group=frame[(frame.load==row.load)&(frame.law==row.law)&(frame.rho==row.rho)]
        scale=100 if row.metric in ('goodput','high_fraction') else 1
        pivot=group.pivot(index=['workload','seed'],columns='arm',values=row.metric)
        delta=((pivot[row.left]-pivot[row.right])*scale).unstack('seed').to_numpy();assert delta.shape==(4,12)
        bootstrap=resample(delta)
        expected=[float(delta.mean()),*np.quantile(bootstrap,[.025,.975])]
        actual=[row.difference,row.lo95,row.hi95]
        for x,y in zip(expected,actual):
            error=abs(x-y);errors.append(error);assert error<=1e-9 if row.metric.endswith('seconds') else error<=1e-12,(row.metric,x,y)
            cells+=1
        size=int(row.family_size) if math.isfinite(row.family_size) else 0
        declared=(4 if row.left=='reclaim' and row.right=='static' and row.metric in ('completed','high_completed','goodput','retained_idle_pair_seconds') else
            3 if (row.left,row.right) in [('reclaim','reclaim_no_forecast'),('static','static_no_forecast')] and row.metric in ('completed','high_completed','goodput') else 0)
        assert size==declared,'interval multiplicity family differs from frozen protocol'
        if size:
            family_rows+=1;bounds=np.quantile(bootstrap,[.05/(2*size),1-.05/(2*size)])
            for x,y in zip(bounds,[row.family_lo95,row.family_hi95]):
                error=abs(float(x)-y);errors.append(error);assert error<=1e-9 if row.metric.endswith('seconds') else error<=1e-12,(row.metric,x,y)
                cells+=1
        else:assert math.isnan(row.family_lo95) and math.isnan(row.family_hi95)
    interactions=pd.read_csv(results/'interaction_intervals.csv');interaction_errors=[];interaction_cells=0
    assert len(interactions)==24
    for row in interactions.itertuples(index=False):
        group=frame[(frame.load==row.load)&(frame.law==row.law)&(frame.rho==row.rho)]
        assert row.metric in ('completed','high_completed','goodput') and row.family_size==3
        scale=100 if row.metric=='goodput' else 1
        p=group.pivot(index=['workload','seed'],columns='arm',values=row.metric)
        delta=((p['reclaim']-p['static']-p['reclaim_no_forecast']+p['static_no_forecast'])*scale).unstack('seed').to_numpy()
        b=resample(delta);expected=[delta.mean(),*np.quantile(b,[.025,.975,.05/6,1-.05/6])]
        actual=[row.difference,row.lo95,row.hi95,row.family_lo95,row.family_hi95]
        for x,y in zip(expected,actual):
            error=abs(float(x)-y);assert error<=1e-12,(row.metric,x,y)
            interaction_errors.append(error);interaction_cells+=1
    assert family_rows==80
    means=pd.read_csv(results/'means.csv');assert len(means)==256
    numeric=frame.select_dtypes(include=[np.number]).columns.tolist()
    numeric=[n for n in numeric if n not in ['load','rho']]
    mean_errors=[];mean_cells=0
    for row in means.to_dict(orient='records'):
        g=frame
        for k in ['workload','load','law','rho','arm']:g=g[g[k]==row[k]]
        assert len(g)==12
        for n in numeric:
            if n not in row:continue
            actual=row[n];expected=float(g[n].mean())
            if math.isnan(expected):assert math.isnan(actual);continue
            error=abs(actual-expected);tol=1e-7 if n.endswith('seconds') else 1e-12
            assert error<=tol,(n,actual,expected,tol);mean_errors.append(error);mean_cells+=1
    return dict(paired_intervals=len(saved),interval_numeric_checks=cells,family_rows=family_rows,
        max_interval_absolute_error=max(errors,default=0.),interaction_rows=len(interactions),interaction_numeric_checks=interaction_cells,
        max_interaction_absolute_error=max(interaction_errors,default=0.),group_means=len(means),mean_numeric_checks=mean_cells,
        max_mean_absolute_error=max(mean_errors,default=0.),resampling='PCG64 60060; seed axis then workload axis; 20000 crossed4x12 draws',
        interval_seconds_absolute_tolerance=1e-9,interval_other_absolute_tolerance=1e-12,
        mean_seconds_absolute_tolerance=1e-7,mean_other_absolute_tolerance=1e-12)


def reporting_correction_audit(results):
    """Verify the precise, separately preserved family-label correction if present."""
    marker=results/'reporting_correction.json'
    if not marker.exists():return dict(status='not_applicable_to_this_fresh_corrected_run')
    initial=results.parent/'r60_reclamation_initial_family_labels'
    assert initial.is_dir(),'initial reporting archive must accompany corrected retained results'
    original=read_csv(initial/'paired_intervals.csv');current=read_csv(results/'paired_intervals.csv')
    assert len(original)==len(current)==320
    changed=0;original_families=corrected_families=0
    for a,b in zip(original,current):
        assert set(a)==set(b)
        original_families+=int(a['family_size'])>0;corrected_families+=int(b['family_size'])>0
        extra=(a['left'],a['right'])==('reclaim','static_no_forecast') and a['metric'] in ('completed','high_completed','goodput')
        for name in a:
            if extra and name in ('family_size','family_lo95','family_hi95'):continue
            assert a[name]==b[name],('non-label cell changed',name,a,b)
        if extra:
            assert a['family_size']=='3' and b['family_size']=='0'
            assert a['family_lo95'] and a['family_hi95']
            assert b['family_lo95']==b['family_hi95']==''
            changed+=1
    assert (changed,original_families,corrected_families)==(24,104,80)
    identical={}
    for name in ['public_inputs.json','nominal_certificates.json','full_traces.jsonl.gz','runs.csv','priority_classes.csv',
                 'identity_transitions.csv','precision.csv','means.csv','interaction_intervals.csv']:
        before=hashlib.sha256((initial/name).read_bytes()).hexdigest();after=hashlib.sha256((results/name).read_bytes()).hexdigest()
        assert before==after,('scientific output changed in reporting correction',name)
        identical[name]=after
    try:inference_audit(initial)
    except AssertionError as error:
        assert 'multiplicity family differs' in str(error),str(error)
        rejection=str(error)
    else:raise AssertionError('initial undeclared family labels were not rejected')
    return dict(status='PASS',changed_secondary_rows=changed,initial_family_rows=original_families,
        corrected_family_rows=corrected_families,all_other_interval_cells_verbatim=True,
        original_strict_inference_rejection=rejection,byte_identical_scientific_files=identical,
        scope='labels/extra adjusted bounds only; all ordinary and declared primary/matched adjusted cells unchanged')


def audit(results,output):
    import tempfile
    from audit_r58_validation import audit_results
    assert not output.exists();output.mkdir(parents=True)
    correction=reporting_correction_audit(results)
    (output/'reporting_correction_audit.json').write_text(json.dumps(correction,indent=2)+'\n')
    rows=read_csv(results/'runs.csv');expected={key(r):r for r in rows};assert len(expected)==len(rows)==3072
    public=json.loads((results/'public_inputs.json').read_text());assert len(public)==8
    arms=['static','reclaim','static_no_forecast','reclaim_no_forecast','reclaim_alarm','unreserved','remaining','reserved_edf']
    declared={(workload,seed,law,rho,arm) for workload in public for seed in range(112,124) for law in ['uniform','ipcw'] for rho in [0.,.5] for arm in arms}
    assert set(expected)==declared,'incomplete or changed frozen evaluation grid'
    # The immutable physical checker remains unchanged and never sees dynamic
    # calendar metadata; the new pass below separately checks every live guard.
    fields=[n for n in rows[0] if n!='completion_delay_seconds']
    projection=output/'physical_runner_input.csv'
    with projection.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    trace_projection=output/'physical_trace_projection.jsonl.gz'
    with gzip.open(results/'full_traces.jsonl.gz','rt') as source,gzip.open(trace_projection,'wt') as dest:
        for line in source:
            trace=json.loads(line)
            for name in ['reservation_slots','reservation_events','reservation_releases']:trace.pop(name,None)
            dest.write(json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    with tempfile.TemporaryDirectory(prefix='r60_physical_') as tmp:
        p=Path(tmp);(p/'runs.csv').symlink_to(projection.resolve());(p/'full_traces.jsonl.gz').symlink_to(trace_projection.resolve())
        for name in ['public_inputs.json','priority_classes.csv','nominal_certificates.json']:(p/name).symlink_to((results/name).resolve())
        audit_results(p,output/'physical')
    contexts=json.loads((results/'public_inputs.json').read_text());seen=set();classes=defaultdict(dict);recordrows=[]
    release_count=slot_count=undefined=0
    for trace,hidden in hidden_assignments(results,{}):
        k=key(trace);assert k in expected and k not in seen;seen.add(k);row=expected[k];spec=contexts[trace['workload']]
        # The full immutable physical pass above already verified every trace;
        # this pass independently reconstructs dynamic calendars/new metrics.
        checked=analyze_trace(trace,spec,hidden)['metrics']
        if 'phase2' in trace:assert trace['phase2']['observed_block_released_slots']==checked['observed_block_released_slots']
        if 'protection' in trace:
            assert trace['protection']['forced_actions']==checked['forced_slots_executed']
            admitted=trace['protection']['admitted_job_ids']
            assert trace['protection']['actual_admitted_jobs_completed']==sum(trace['job_outcomes'][jid]['status']=='done' for jid in admitted)
        for name,value in checked.items():
            if name in row and isinstance(value,(int,float)):close(row[name],value,1e-6 if name.endswith('seconds') else 1e-9)
        jobs={str(j['id']):j for j in spec['jobs']};received=defaultdict(float);queue=defaultdict(deque);times={};occupied=0.
        for start,jid,c,duration in trace['actions']:queue[c].append((str(jid),float(start)))
        for ack in trace['acknowledgements']:
            jid,start=queue[ack['contact']].popleft();received[jid]+=ack['acknowledged_bytes'];occupied+=float(ack['time'])-start
            if received[jid]>=jobs[jid]['volume']*float(trace['load'])-1e-7:times.setdefault(jid,ack['time'])
        close(row['completed'],len(times));close(row['occupied_seconds'],occupied,1e-7)
        close(row['ready_misses'],len(jobs)-len(times));close(row['released_misses'],len(spec['tasks'])-len(times))
        close(row['completion_delay_count'],len(times));horizon=max(j['deadline'] for j in jobs.values())
        close(row['satellite_utilization'],occupied/(len(spec['storage'])*horizon))
        close(row['ground_utilization'],occupied/(len({c['gs'] for c in spec['contacts']})*horizon))
        if times:close(row['completion_delay_seconds'],math.fsum(t-jobs[j]['ready'] for j,t in times.items())/len(times),1e-7)
        else:assert row['completion_delay_seconds']=='';undefined+=1
        release_count+=checked['observed_block_released_slots'];slot_count+=checked['reservation_slots']
        classes[k[:-1]][k[-1]]=trace['requests']
        recordrows.append(dict(workload=k[0],seed=k[1],law=k[2],rho=k[3],arm=k[4],
            completed=len(times),observed_block_releases=checked['observed_block_released_slots'],
            retained_idle_pair_seconds=checked['retained_idle_pair_seconds']))
    assert seen==set(expected)
    transitions=read_csv(results/'identity_transitions.csv');assert len(transitions)==3072
    transitionkeys=set()
    for row in transitions:
        case=row['workload'],int(row['seed']),row['law'],float(row['rho']);tk=(*case,row['left'],row['right']);assert tk not in transitionkeys;transitionkeys.add(tk)
        left,right=classes[case][row['left']],classes[case][row['right']]
        gain={t for t in left if left[t]['completed'] and not right[t]['completed']};loss={t for t in left if right[t]['completed'] and not left[t]['completed']}
        saved_gain=json.loads(row['gained_ids']);saved_loss=json.loads(row['lost_ids'])
        assert len(saved_gain)==len(set(saved_gain)) and set(saved_gain)==gain
        assert len(saved_loss)==len(set(saved_loss)) and set(saved_loss)==loss
        tasks=contexts[row['workload']]['tasks']
        close(row['high_gains'],sum(tasks[t]['priority']>=8 for t in gain));close(row['high_losses'],sum(tasks[t]['priority']>=8 for t in loss))
    precision=read_csv(results/'precision.csv');assert len(precision)==192
    precision_keys={key(row) for row in precision}
    assert precision_keys=={(workload,seed,law,0.,'reclaim') for workload in contexts for seed in range(112,124) for law in ('uniform','ipcw')}
    for row in precision:
        assert row['changed_trace']=='False' and row['changed_requests']=='False'
        close(row['completed_delta'],0.);close(row['delivered_gb_delta'],0.)
    infer=inference_audit(results)
    with (output/'validated_dynamic_calendars.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(recordrows[0]));w.writeheader();w.writerows(recordrows)
    report=dict(status='PASS',validated_traces=len(seen),priority_class_rows=10*len(seen),slots=slot_count,
        observed_block_releases=release_count,identity_contrasts=len(transitions),precision_ledger_rows=len(precision),
        precision_ledger_zero_changes=True,undefined_completion_delay_traces=undefined,
        physical_audit=json.loads((output/'physical/audit.json').read_text()),inference_audit=infer,
        reporting_correction_audit=correction,
        physical_projection='Only dynamic reservation metadata and nullable delay field removed for frozen physical validator; both checked independently in R60 pass',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={n:hashlib.sha256((results/n).read_bytes()).hexdigest() for n in ['runs.csv','full_traces.jsonl.gz','public_inputs.json','priority_classes.csv','identity_transitions.csv','precision.csv','nominal_certificates.json','paired_intervals.csv','interaction_intervals.csv','means.csv']})
    (output/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.results,a.output)
