"""Causal reservation reclamation checks, independent of workload outcomes."""
import ast
import copy
import inspect
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import r59_phase1_scheduler as frozen
import r60_reservation_scheduler as engine


@pytest.fixture(autouse=True)
def zero_stop_offset(monkeypatch):
    monkeypatch.setattr(engine.q, 'STOP_OFFSET', 0)


def contact(key, sat, gs='g', start=0., end=900.):
    return engine.q.PublicContact(key, sat, gs, start, end, 1., (1.,) * 12, (1.,) * 12)


def scenario(specs, contacts, slots, hidden=None, deadline=900., fixed=None, storage=None):
    tasks = {name: dict(priority=p, atoms=[dict(volume=v)]) for name, sat, ready, v, p in specs}
    jobs = [dict(id=name, task=name, sat=sat, ready=ready, deadline=deadline,
                 volume=v, priority=p) for name, sat, ready, v, p in specs]
    fixed = fixed or {}
    storage = storage or {sat: 10000. for name, sat, ready, v, p in specs}
    args = (tasks, jobs, fixed, contacts, hidden or {c.key: math.inf for c in contacts}, storage)
    plan = engine.build_public_reservation_plan(tasks, jobs, fixed, contacts, storage)
    # Explicit fixture calendars isolate observation/guard behavior; production
    # calendars are always the unchanged public planner's output.
    plan = copy.deepcopy(plan)
    plan['slots'] = [dict(start=start, end=start + 10. + duration,
                          job=job, contact=key, duration=duration)
                     for start, job, key, duration in slots]
    plan['admitted_job_ids'] = sorted({s['job'] for s in plan['slots']})
    plan['reserved_occupied_seconds'] = sum(s['end'] - s['start'] for s in plan['slots'])
    return args, plan


def run(fixture, reclaim='observed', **kwargs):
    args, plan = fixture
    return engine.simulate(*args, 'isotonic', capture_actions=True,
                           reservation_plan=plan, reclaim=reclaim, **kwargs)


def partial_fixture():
    return scenario([('owner', 'a', 0., 200., 10), ('borrower', 'b', 100., 300., 1)],
                    [contact('a', 'a', end=500.), contact('b', 'b', start=100., end=500.)],
                    [(0., 'owner', 'a', 50.), (200., 'owner', 'a', 150.)],
                    {'a': 20., 'b': math.inf}, deadline=500.)


@pytest.mark.parametrize('reclaim', ['none', 'alarm', 'observed'])
@pytest.mark.parametrize('rho', [0., .5])
def test_no_failure_transmission_and_completion_parity(reclaim, rho):
    fixture = scenario([('owner', 'a', 100., 100., 10), ('other', 'b', 0., 500., 1)],
                       [contact('a', 'a'), contact('b', 'b')],
                       [(100., 'owner', 'a', 100.)])
    args, plan = fixture
    old = frozen.simulate(*args, 'isotonic', capture_actions=True,
                          reservation_plan=plan, residual_rate=rho)
    new = run(fixture, reclaim=reclaim, residual_rate=rho)
    for key in ['actions', 'acknowledgements', 'job_outcomes', 'reservation_events', 'protection']:
        assert new[key] == old[key]
    if reclaim == 'none':
        assert new == old
    else:
        assert new['reservation_releases'] == []


@pytest.mark.parametrize('rho', [0., .25, .5])
def test_none_mode_entire_result_matches_frozen_failure_replay(rho):
    args, plan = partial_fixture()
    old = frozen.simulate(*args, 'isotonic', capture_actions=True,
                          reservation_plan=plan, residual_rate=rho, capture_decisions=True)
    new = run(partial_fixture(), reclaim='none', residual_rate=rho, capture_decisions=True)
    assert new == old


def test_partial_ack_releases_at_ack_not_private_onset_or_later_alarm():
    fixture = partial_fixture()
    static = run(fixture, reclaim='none')
    observed = run(fixture)
    assert observed['acknowledgements'][0]['time'] == 60.
    assert not observed['acknowledgements'][0]['full_progress']
    assert observed['reservation_releases'] == [dict(slot_index=1, time=60.,
        reason='partial_ack', evidence_contact='a')]
    assert static['actions'][0] == observed['actions'][0] == (0., 'owner', 'a', 50.)
    assert (100., 'borrower', 'b', 300.) in observed['actions']
    assert observed['job_outcomes']['borrower']['status'] == 'done'
    assert static['job_outcomes']['borrower']['status'] != 'done'
    assert observed['reservation_events'][1]['status'] == 'released_observed_block'


def test_alarm_only_waits_for_alarm_after_earlier_partial_ack():
    result = run(partial_fixture(), reclaim='alarm')
    assert result['reservation_releases'] == [dict(slot_index=1, time=320.,
        reason='observed_alarm', evidence_contact='a')]
    assert result['reservation_events'][1]['status'] == 'contact_blocked'
    assert not any(a[0] < 320. and a[0] >= 200. for a in result['actions'])


@pytest.mark.parametrize('reclaim', ['alarm', 'observed'])
def test_alarm_on_inactive_contact_reclaims_before_future_slot(reclaim):
    fixture = scenario([('owner', 'a', 400., 200., 10), ('borrower', 'b', 0., 600., 1)],
                       [contact('a', 'a', end=700.), contact('b', 'b', end=700.)],
                       [(400., 'owner', 'a', 200.)],
                       {'a': 0., 'b': math.inf}, deadline=700.)
    result = run(fixture, reclaim=reclaim)
    assert result['reservation_releases'] == [dict(slot_index=0, time=300.,
        reason='observed_alarm', evidence_contact='a')]
    assert result['actions'][0] == (0., 'borrower', 'b', 390.)
    assert result['actions'][1][0] == 400.
    assert result['job_outcomes']['borrower']['status'] == 'done'
    assert result['reservation_events'][0]['status'] == 'released_observed_block'


@pytest.mark.parametrize('shared', ['satellite', 'station'])
def test_mid_slot_alarm_releases_live_satellite_and_station_guards(shared):
    borrower_sat = 'a' if shared == 'satellite' else 'b'
    borrower_gs = 'other' if shared == 'satellite' else 'g'
    fixture = scenario([('owner', 'a', 0., 500., 10),
                        ('borrower', borrower_sat, 330., 100., 1)],
                       [contact('a', 'a', end=700.), contact('b', borrower_sat, borrower_gs, end=700.)],
                       [(0., 'owner', 'a', 500.)],
                       {'a': 30., 'b': math.inf}, deadline=700.)
    result = run(fixture)
    assert result['reservation_releases'][0]['time'] == 330.
    assert result['reservation_releases'][0]['reason'] == 'observed_alarm'
    assert result['acknowledgements'][0]['time'] == 330.
    assert (330., 'borrower', 'b', 100.) in result['actions']
    assert result['job_outcomes']['borrower']['status'] == 'done'


def test_other_valid_owner_slot_still_forced_after_reclaimed_slot():
    fixture = scenario([('failed', 'a', 400., 200., 10), ('valid', 'c', 610., 100., 10),
                        ('borrower', 'b', 0., 600., 1)],
                       [contact(s, s) for s in ['a', 'b', 'c']],
                       [(400., 'failed', 'a', 200.), (610., 'valid', 'c', 100.)],
                       {'a': 0., 'b': math.inf, 'c': math.inf})
    result = run(fixture)
    assert result['reservation_releases'] == [dict(slot_index=0, time=300.,
        reason='observed_alarm', evidence_contact='a')]
    assert (610., 'valid', 'c', 100.) in result['actions']
    assert result['reservation_events'][1]['status'] == 'executed'
    assert result['job_outcomes']['valid']['status'] == 'done'
    for start, job, key, duration in result['actions']:
        if job != 'valid':
            assert start + duration + 10. <= 610. + 1e-7 or start >= 720. - 1e-7


def test_complete_owner_is_not_counted_as_observed_block_release():
    fixture = scenario([('owner', 'a', 0., 20., 10)], [contact('a', 'a')],
                       [(0., 'owner', 'a', 20.), (400., 'owner', 'a', 20.)],
                       {'a': 100.})
    result = run(fixture)
    assert result['job_outcomes']['owner']['status'] == 'done'
    assert result['reservation_releases'] == []
    assert result['reservation_events'][1]['status'] == 'released_complete'


def test_no_release_after_original_slot_end_and_no_duplicate_release():
    fixture = partial_fixture()
    result = run(fixture)
    assert [r['slot_index'] for r in result['reservation_releases']] == [1]
    assert all(r['time'] < result['reservation_slots'][r['slot_index']]['end']
               for r in result['reservation_releases'])


def test_simultaneous_alarm_and_partial_ack_uses_alarm_reason():
    fixture = scenario([('owner', 'a', 0., 500., 10)], [contact('a', 'a')],
                       [(0., 'owner', 'a', 290.), (400., 'owner', 'a', 210.)], {'a': 0.})
    result = run(fixture)
    # Both end-of-chunk ACK and delayed alarm occur at 300 s.
    assert result['acknowledgements'][0]['time'] == 300.
    assert result['reservation_releases'] == [dict(slot_index=1, time=300.,
        reason='observed_alarm', evidence_contact='a')]


def test_private_future_changes_leave_first_dispatch_unchanged(monkeypatch):
    chooser = engine.choose_job_action
    calls = []
    def spy(queued, contacts, now, busy, blocked, fixed, info, *args, **kwargs):
        calls.append(copy.deepcopy((queued, now, busy, blocked, fixed, info)))
        return chooser(queued, contacts, now, busy, blocked, fixed, info, *args, **kwargs)
    monkeypatch.setattr(engine, 'choose_job_action', spy)
    fixture = scenario([('owner', 'a', 400., 200., 10), ('borrower', 'b', 0., 600., 1)],
                       [contact('a', 'a'), contact('b', 'b')], [(400., 'owner', 'a', 200.)],
                       {'a': 0., 'b': math.inf})
    first = run(fixture); public = calls[0]; calls.clear()
    args, plan = fixture
    args = (*args[:4], {'a': 50., 'b': math.inf}, args[5])
    second = run((args, plan))
    assert calls[0] == public
    assert first['actions'][0] == second['actions'][0]
    assert first['reservation_releases'][0]['time'] == 300.
    assert second['reservation_releases'][0]['time'] == 350.


def test_storage_rejection_still_retains_released_demand_denominator():
    fixture = scenario([('low', 'a', 0., 8., 1), ('high', 'a', 0., 8., 10)],
                       [contact('a', 'a')], [], storage={'a': 10.})
    result = run(fixture)
    assert result['storage_rejections'] == 1
    assert result['released_requests'] == 2
    assert result['job_outcomes']['high']['status'] == 'rejected'
    assert result['goodput'] == .5
    assert result['reservation_releases'] == []


def test_active_design_is_not_silently_accepted_as_static_accounting():
    result = run(partial_fixture())
    assert result['phase1']['reservation_design'] == 'causal_observed_block_release'
    assert result['phase2']['reclaim'] == 'observed'
    assert result['phase2']['observed_block_released_slots'] == 1


def test_execution_finish_physics_ast_unchanged():
    def finish_ast(module):
        sim = next(n for n in ast.parse(inspect.getsource(module)).body
                   if isinstance(n, ast.FunctionDef) and n.name == 'simulate')
        return next(n for n in sim.body if isinstance(n, ast.FunctionDef) and n.name == 'finish')
    assert ast.dump(finish_ast(engine), include_attributes=False) == ast.dump(
        finish_ast(frozen), include_attributes=False)


@pytest.mark.parametrize('value', ['', 'future', None, True, 1])
def test_invalid_reclamation_mode_rejected(value):
    with pytest.raises(ValueError, match='reclaim'):
        engine.simulate({}, [], {}, [], {}, {}, 'isotonic', reclaim=value)


def test_valid_reclamation_can_reduce_completions_while_increasing_partial_bytes():
    """Freeing a guard can induce a long greedy action that blocks a later job.

    This outcome-free counterexample prevents a monotonicity claim: the public
    necessary-capacity screen relaxes setup, and the candidate-duration cap can
    change when a guard is removed. It is not an evaluation workload or tuning
    case. Both policies obey the remaining guards and execution constraints.
    """
    fixture = scenario(
        [('owner', 'owner', 0., 10., 10), ('a', 'a', 0., 120., 1),
         ('b', 'b', 20., 10., 1)],
        [contact('owner', 'owner', end=20.), contact('a', 'a', end=120.),
         contact('b', 'b', start=20., end=60.)],
        [(0., 'owner', 'owner', 10.)],
        {'owner': -300., 'a': math.inf, 'b': math.inf}, deadline=120.)
    args, plan = fixture
    tasks, jobs, fixed, contacts, hidden, storage = args
    for job in jobs:
        job['deadline'] = {'owner': 20., 'a': 120., 'b': 60.}[job['id']]
    plan['public_signature'] = engine.public_plan_signature(
        tasks, jobs, fixed, contacts, storage, 1.0, 10, 8)
    static = run(fixture, reclaim='none')
    adaptive = run(fixture, reclaim='observed')

    assert adaptive['reservation_releases'] == [dict(slot_index=0, time=0.,
        reason='observed_alarm', evidence_contact='owner')]
    assert static['actions'] == [(20., 'b', 'b', 10.), (40., 'a', 'a', 70.)]
    assert adaptive['actions'] == [(0., 'a', 'a', 110.)]
    assert static['request_count_completed'] == 1
    assert adaptive['request_count_completed'] == 0
    assert adaptive['job_outcomes']['a']['remaining'] == 10.
    assert adaptive['goodput'] > static['goodput']
