#!/usr/bin/env python3
"""Independent R58 trace checks; private onsets are retrospective inputs only.

This module does not import a scheduler or choose a policy. Units are seconds
and GB, as in the archived simulator (``acknowledged_bytes`` is named historically).
"""
from collections import defaultdict, deque
from types import SimpleNamespace
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

TOL = 1e-7
BYTE_TOL = 1e-9


def _near(a, b, tolerance=BYTE_TOL):
    assert math.isfinite(float(a)) and math.isfinite(float(b)), 'nonfinite quantity'
    assert abs(a-b) <= tolerance, f'quantity mismatch: {a!r} versus {b!r}'


def _contact(c):
    return SimpleNamespace(**c) if isinstance(c, dict) else c


def nonoverlap(spans):
    end = -math.inf
    for a, b in sorted((float(a),float(b)) for a,b in spans):
        assert math.isfinite(a) and math.isfinite(b) and b >= a
        if b == a:
            continue
        assert a + TOL >= end, 'resource overlap'
        end = b


def effective_seconds(payload_start, end, onset, residual_rate):
    """Integrate a single nominal-to-residual transition over actual payload time."""
    assert 0 <= residual_rate <= 1
    assert math.isfinite(payload_start) and math.isfinite(end)
    pre = max(0., min(end, onset)-payload_start)
    post = max(0., end-max(payload_start, onset))
    return pre + residual_rate*post


def validate_public_context(context):
    tasks = {str(k): v for k, v in context['tasks'].items()}
    jobs = {str(j['id']): j for j in context['jobs']}
    assert len(jobs) == len(context['jobs']), 'duplicate job identifier'
    by_task = defaultdict(list)
    for jid, j in jobs.items():
        assert str(j['task']) in tasks
        assert j['volume'] > 0 and j['deadline'] >= j['ready']
        assert j['priority'] == tasks[str(j['task'])]['priority']
        by_task[str(j['task'])].append(jid)
    for tid, ids in by_task.items():
        _near(sum(jobs[j]['volume'] for j in ids),
              sum(a['volume'] for a in tasks[tid]['atoms']))
    contacts = [_contact(c) for c in context['contacts']]
    assert len({c.key for c in contacts}) == len(contacts)
    for c in contacts:
        assert c.end > c.start and c.rate_gb_s > 0
    return tasks, jobs, by_task, {c.key: c for c in contacts}


def validate_trace(record, public_context, hidden_onsets, overhead=10., residual_rate=0.):
    """Reconstruct bytes, completion, denominators and occupied radio resources.

    Accepts a direct trace or ``{'trace': trace, 'metrics': optional_row}``.
    Context contacts may be public dictionaries or immutable contact objects.
    Returns independently reconstructed scalar metrics. No 59/100-size assumption.
    """
    trace = record.get('trace', record)
    tasks, jobs, by_task, contacts = validate_public_context(public_context)
    ready_count = len(by_task)
    load = float(trace.get('load', 1.))
    assert load > 0 and overhead >= 0 and 0 <= residual_rate <= 1
    assert set(map(str, trace['requests'])) == set(tasks)
    finals = {str(k): v for k, v in trace['job_outcomes'].items()}
    assert set(finals) == set(jobs)
    queues = defaultdict(deque)
    for start, jid, key, duration in trace['actions']:
        jid = str(jid)
        assert jid in jobs and key in contacts
        j, c = jobs[jid], contacts[key]
        assert math.isfinite(start) and math.isfinite(duration) and duration > 0
        assert c.sat == j['sat']
        assert start + TOL >= max(c.start, j['ready']), 'action before readiness/contact'
        assert start+overhead+duration <= min(c.end, j['deadline'])+TOL
        queues[key].append((float(start), jid, float(duration)))
    delivered = defaultdict(float)
    occupied = effective = pre_payload = post_payload = pre_setup = post_stop = all_setup = 0.
    spans = defaultdict(list)
    acknowledgements = []
    blocked_at = {}
    previous_ack = -math.inf
    stalled = 0
    for ack in trace['acknowledgements']:
        key = ack['contact']
        assert queues[key], 'ACK without action'
        start, jid, duration = queues[key].popleft()
        j, c = jobs[jid], contacts[key]
        end, amount = float(ack['time']), float(ack['acknowledged_bytes'])
        assert end+TOL >= previous_ack, 'ACK clock reversal'
        previous_ack = end
        assert start-TOL <= end <= start+overhead+duration+TOL
        onset = hidden_onsets[key]
        assert not math.isnan(onset)
        alarm = onset+300 if onset < c.end else math.inf
        assert start+TOL < min(blocked_at.get(key, math.inf), alarm), 'action after observed block'
        _near(end, min(start+overhead+duration, alarm), TOL)
        remaining = j['volume']*load-delivered[jid]
        assert remaining > TOL, 'action for completed job'
        planned = min(remaining, duration*c.rate_gb_s)
        seconds = effective_seconds(start+overhead, end, onset, residual_rate)
        expected = min(remaining, planned, seconds*c.rate_gb_s)
        assert amount >= -BYTE_TOL
        _near(amount, expected)
        full = amount >= planned-1e-8
        assert bool(ack['full_progress']) == full
        if not full:
            blocked_at[key] = end
            stalled += 1
        delivered[jid] += amount
        acknowledgements.append((end, jid, amount))
        occupied += end-start
        effective += seconds
        pre_payload += max(0., min(end, onset)-(start+overhead))
        post_payload += max(0., end-max(start+overhead, onset))
        pre_setup += max(0., min(end, start+overhead, onset)-start)
        post_stop += max(0., end-max(start, onset))
        all_setup += max(0., min(end, start+overhead)-start)
        for r in ('sat:'+c.sat, 'gs:'+c.gs):
            spans[r].append((start, end))
    assert not any(queues.values()), 'action without ACK'
    for resource in set(spans) | set(public_context.get('fixed', {})):
        nonoverlap(spans[resource]+list(public_context.get('fixed', {}).get(resource, [])))
    _near(occupied, pre_payload+pre_setup+post_stop, 1e-6)
    if 'storage' in public_context:
        # ACK reductions occur before same-time release/deadline processing.
        # Public ready/deadline insertion order is job specification order.
        events = []
        for index, (jid, j) in enumerate(jobs.items()):
            events.extend([(j['ready'], 1, 2*index, 'ready', jid, 0.),
                           (j['deadline'], 1, 2*index+1, 'deadline', jid, 0.)])
        events.extend((end, 0, index, 'ack', jid, amount)
                      for index, (end, jid, amount) in enumerate(acknowledgements))
        used = defaultdict(float)
        pending = {jid: j['volume']*load for jid, j in jobs.items()}
        admitted, rejected, expired = set(), set(), set()
        for _, _, _, kind, jid, amount in sorted(events):
            j = jobs[jid]; sat = j['sat']
            if kind == 'ready':
                if used[sat]+pending[jid] > public_context['storage'][sat]+TOL:
                    rejected.add(jid)
                else:
                    admitted.add(jid); used[sat] += pending[jid]
            elif kind == 'ack':
                assert jid in admitted and jid not in expired, 'ACK for inadmissible/expired job'
                pending[jid] -= amount; used[sat] -= amount
            elif jid in admitted and pending[jid] > TOL:
                used[sat] -= pending[jid]; expired.add(jid)
            assert used[sat] >= -1e-6
            assert used[sat] <= public_context['storage'][sat]+TOL
        assert rejected == {jid for jid, f in finals.items() if f['status']=='rejected'}, 'storage admission mismatch'
    completed = weighted = 0
    total = 0.
    requests = {str(k): v for k, v in trace['requests'].items()}
    for tid, task in tasks.items():
        ids = by_task[tid]
        amount = sum(delivered[j] for j in ids)
        done = bool(ids) and all(jobs[j]['volume']*load-delivered[j] <= TOL for j in ids)
        _near(requests[tid]['delivered_gb'], amount)
        assert bool(requests[tid]['completed']) == done
        for jid in ids:
            j, f = jobs[jid], finals[jid]
            assert str(f['task']) == tid and f['sat'] == j['sat']
            _near(f['volume'], j['volume']*load)
            _near(f['remaining'], j['volume']*load-delivered[jid])
            assert f['remaining'] >= -TOL
            assert (f['status'] == 'done') == (f['remaining'] <= TOL)
            assert f['status'] in ('done', 'expired', 'rejected')
            if f['status'] == 'rejected':
                _near(delivered[jid], 0.)
        completed += done
        weighted += task['priority']*done
        total += amount
    offered = sum(a['volume'] for t in tasks.values() for a in t['atoms'])*load
    assert offered > 0
    summary = dict(completed=completed, weighted_completed=weighted, released=len(tasks),
                   ready=ready_count, offered_gb=offered, delivered_gb=total,
                   goodput=total/offered,
                   priority_fraction=weighted/sum(t['priority'] for t in tasks.values()),
                   chunks=len(trace['actions']), stalled_acks=stalled,
                   occupied_seconds=occupied, payload_seconds=pre_payload,
                   setup_seconds=pre_setup, post_stop_seconds=post_stop,
                   effective_payload_seconds=effective,
                   post_onset_payload_seconds=post_payload, setup_seconds_all=all_setup,
                   storage_rejections=sum(f['status']=='rejected' for f in finals.values()))
    row = record.get('metrics', {})
    for key, value in row.items():
        if key in summary:
            _near(float(value), float(summary[key]), 1e-6 if key.endswith('seconds') else BYTE_TOL)
    if 'reservation_slots' in trace:
        # This checker is independent of plan construction; its nominal resource
        # and causal-release logic does not assume zero residual service.
        from audit_r56_protection import verify_slot_noninterference
        admitted = {s['job'] for s in trace['reservation_slots']}
        summary['reservation_check'] = verify_slot_noninterference(
            trace, list(jobs.values()), list(contacts.values()),
            public_context.get('fixed', {}), admitted, hidden_onsets)
    return summary


def validate_milp_certificate(certificate, public_context):
    """Check a public nominal certificate without invoking its optimizer."""
    _, jobs, _, contacts = validate_public_context(public_context)
    load, overhead = certificate['load'], certificate['overhead']
    service = defaultdict(float); spans = defaultdict(list); buckets = set()
    for slot in certificate['slots']:
        jid, key = str(slot['job']), slot['contact']
        j, c = jobs[jid], contacts[key]
        start, end = slot['start'], slot['end']
        assert c.sat == j['sat']
        assert start+TOL >= max(j['ready'], c.start)
        assert end <= min(j['deadline'], c.end)+TOL
        assert end > start+overhead
        _near(slot['duration'], end-start-overhead, TOL)
        assert 0 < slot['payload_gb'] <= slot['duration']*c.rate_gb_s+BYTE_TOL
        service[jid] += slot['payload_gb']
        for resource in ('sat:'+c.sat, 'gs:'+c.gs):
            assert (resource, slot['bucket']) not in buckets, 'multiple activations in exclusive bucket'
            buckets.add((resource, slot['bucket'])); spans[resource].append((start, end))
    for resource in set(spans) | set(public_context.get('fixed', {})):
        nonoverlap(spans[resource]+list(public_context.get('fixed', {}).get(resource, [])))
    selected = set(map(str, certificate['selected_job_ids']))
    assert selected <= set(jobs)
    for jid, j in jobs.items():
        demand = j['volume']*load
        _near(certificate['demand_by_job'][jid], demand)
        _near(certificate['service_by_job'].get(jid, 0.), service[jid], 1e-7)
        assert service[jid] <= demand+TOL
        if jid in selected:
            assert service[jid] >= demand-TOL
    delivered = sum(service.values())
    assert certificate['objective']['completed_jobs'] == len(selected)
    _near(certificate['objective']['delivered_gb'], delivered, 1e-7)
    _near(certificate['objective']['scalar_minimization'],
          -len(selected)-delivered/(2*sum(j['volume']*load for j in jobs.values())), 1e-7)
    solver = certificate['solver']
    assert solver['has_incumbent']
    if solver['status'] == 0 and solver.get('mip_gap') is not None:
        assert solver['mip_gap'] <= 1e-7
    return dict(selected_jobs=len(selected), delivered_gb=delivered,
                slots=len(certificate['slots']), solver_status=solver['status'])


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def audit_results(results, output):
    """Reread saved results and reconstruct private assignments, never reschedule."""
    import run_r53_headroom as reference
    from audit_r56_protection import verify_public_reservations
    public = json.loads((results/'public_inputs.json').read_text())
    for name, context in public.items():
        assert name == context['workload']
        assert context['public_sha256'] == _digest({k:v for k,v in context.items() if k!='public_sha256'})
        validate_public_context(context)
    fields = ('workload','seed','law','rho','arm')
    def key(row):
        return (row['workload'],int(row['seed']),row['law'],float(row['rho']),row['arm'])
    with (results/'runs.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    expected = {key(row):row for row in rows}
    assert len(expected) == len(rows), 'duplicate metric key'
    class_path = results/'priority_classes.csv'
    classes = {}
    if class_path.exists():
        with class_path.open() as handle:
            for row in csv.DictReader(handle):
                k = (*key(row), int(row['priority']))
                assert k not in classes
                classes[k] = row
    base = reference.build_context()
    hidden_cache = {}; seen = set(); summary_rows = []; reservations = 0
    with gzip.open(results/'full_traces.jsonl.gz', 'rt') as handle:
        for line in handle:
            trace = json.loads(line); k = key(trace)
            assert k in expected and k not in seen
            seen.add(k)
            name, seed, law, rho, arm = k
            assert law in ('uniform','ipcw')
            hk = (seed,law)
            if hk not in hidden_cache:
                z = 0 if law=='uniform' else 1
                hidden_cache[hk] = {
                    c.key: c.start+int(base['steps'][i])*300 if base['failed'][i] else math.inf
                    for c in base['contacts']
                    for i in [reference.old.panel.assignment(seed,c,base['weights'],base['residual'])[z]]}
            row = expected[k]; context = public[name]
            result = validate_trace({'trace':trace,'metrics':{n:float(v) for n,v in row.items()
                                     if n not in fields and n not in ('trace_sha256','requests_sha256')}},
                                    context,hidden_cache[hk],residual_rate=rho)
            assert row['trace_sha256'] == _digest({n:trace[n] for n in ('actions','acknowledgements')})
            assert row['requests_sha256'] == _digest(trace['requests'])
            high = [t for t,v in context['tasks'].items() if v['priority']>=8]
            high_offered = sum(a['volume'] for t in high for a in context['tasks'][t]['atoms'])*trace['load']
            _near(float(row['high_completed']), sum(trace['requests'][t]['completed'] for t in high))
            _near(float(row['high_delivered_gb']), sum(trace['requests'][t]['delivered_gb'] for t in high))
            _near(float(row['high_offered_gb']), high_offered)
            _near(float(row['high_fraction']), float(row['high_delivered_gb'])/high_offered)
            for priority in range(1,11):
                if not classes:
                    break
                pc = classes[(*k,priority)]
                tids = [t for t,v in context['tasks'].items() if v['priority']==priority]
                actual = dict(released=len(tids),ready=sum(j['task'] in tids for j in context['jobs']),
                              completed=sum(trace['requests'][t]['completed'] for t in tids),
                              delivered_gb=sum(trace['requests'][t]['delivered_gb'] for t in tids),
                              offered_gb=sum(a['volume'] for t in tids for a in context['tasks'][t]['atoms'])*trace['load'])
                for n,v in actual.items():
                    _near(float(pc[n]),v)
            reservations += 'reservation_slots' in trace
            summary_rows.append(dict(zip(fields,k),completed=result['completed'],delivered_gb=result['delivered_gb'],
                                     trace_sha256=row['trace_sha256'],requests_sha256=row['requests_sha256']))
    assert seen == set(expected), 'missing trace'
    if classes:
        assert len(classes)==10*len(seen)
    certificates = json.loads((results/'nominal_certificates.json').read_text())
    assert set(certificates)==set(public)
    for name, certificate in certificates.items():
        context = public[name]; plan = certificate['plan']
        contacts = [_contact(c) for c in context['contacts']]
        contactmap = {c.key:c for c in contacts}
        signature_input = dict(tasks=context['tasks'],jobs=context['jobs'],fixed=context['fixed'],
                               contacts=[(c.key,c.sat,c.gs,c.start,c.end,c.rate_gb_s) for c in contacts],
                               storage=context['storage'],load=context['load'],overhead=10,priority_threshold=8)
        assert plan['public_signature']==_digest(signature_input)
        segments = [dict(job=s['job'],contact=s['contact'],start=s['start'],end=s['end'],
                         service_gb=s['duration']*contactmap[s['contact']].rate_gb_s) for s in plan['slots']]
        verify_public_reservations(segments,context['jobs'],contacts,context['fixed'],context['load'],plan['admitted_job_ids'])
        assert all(certificate['job_outcomes'][j]['status']=='done' for j in plan['admitted_job_ids'])
        # Also check the all-request nominal replay independently, not only its
        # claimed completion states or its protected subset's slot geometry.
        queues = defaultdict(deque); nominal_bytes = defaultdict(float)
        for start,jid,key,duration in certificate['actions']:
            queues[key].append(str(jid))
        for ack in certificate['acknowledgements']:
            assert queues[ack['contact']]
            nominal_bytes[queues[ack['contact']].popleft()] += ack['acknowledged_bytes']
        nominal_requests = {}
        for tid in context['tasks']:
            js = [j for j in context['jobs'] if j['task']==tid]
            nominal_requests[tid] = dict(delivered_gb=sum(nominal_bytes[str(j['id'])] for j in js),
                                        completed=bool(js) and all(nominal_bytes[str(j['id'])]>=j['volume']*context['load']-TOL for j in js))
        validate_trace(dict(load=context['load'],actions=certificate['actions'],
                            acknowledgements=certificate['acknowledgements'],requests=nominal_requests,
                            job_outcomes=certificate['job_outcomes']),context,
                       {c.key:math.inf for c in contacts})
    output.mkdir(parents=True,exist_ok=False)
    with (output/'validated_traces.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summary_rows[0]));writer.writeheader();writer.writerows(summary_rows)
    report = dict(validated_traces=len(seen),reservation_traces=reservations,priority_class_rows=len(classes),
                  public_inputs=len(public),nominal_certificates=len(certificates),
                  validated_records_sha256=_digest(summary_rows),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [results/'public_inputs.json',results/'runs.csv',results/'full_traces.jsonl.gz',results/'nominal_certificates.json']})
    (output/'audit.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps(report,sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    audit_results(args.results,args.output)
