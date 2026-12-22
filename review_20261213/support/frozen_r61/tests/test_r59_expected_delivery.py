"""Exact finite-onset enumeration, public-information and dispatch fixtures."""
from dataclasses import replace
from pathlib import Path
import math
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import r59_expected_delivery as p
from run_r38_queue import PublicContact


def contact(**kwargs):
    return replace(PublicContact('c','s','g',0.,1800.,1.,(.8,.5,.2),(.8,.5,.2)),**kwargs)


def job(**kwargs):
    return dict(dict(id='a',sat='s',ready=0.,deadline=1800.,priority=5,remaining=1000.),**kwargs)


def enumerated(c,now,duration,overhead,rho,usable=None):
    # Explicit discrete distribution underlying survival(.8,.5,.2).
    atoms=[(300.,.2),(600.,.3),(900.,.3),(math.inf,.2)]
    atoms=[(t,w) for t,w in atoms if t>now-300 and (usable is None or t>=usable)]
    denominator=sum(w for _,w in atoms); expected=complete=0.
    left=now+overhead; end=left+duration
    for t,w in atoms:
        stopped=min(end,t+300)
        before=max(0.,min(stopped,t)-left)
        after=max(0.,stopped-max(left,t))
        expected+=w/denominator*(before+rho*after)
        complete+=w/denominator*(t>=end)
    return expected,complete,denominator


@pytest.mark.parametrize('rho',[0.,.25,.5])
@pytest.mark.parametrize('now',[0.,290.,300.,310.,590.,600.,610.,900.])
@pytest.mark.parametrize('duration',[100.,300.,600.])
def test_expected_service_exact_discrete_atom_enumeration(rho,now,duration):
    c=contact(); actual=p.action_statistics(job(),c,now,duration,rho=rho)
    expected,_,denom=enumerated(c,now,duration,10.,rho)
    assert actual['expected_bytes']==pytest.approx(expected)
    assert actual['conditioning_probability']==pytest.approx(denom)
    assert 0<=actual['expected_bytes']<=duration


@pytest.mark.parametrize('now,duration,overhead',[(0.,300.,0.),(0.,290.,10.),(300.,300.,0.),(590.,300.,10.)])
@pytest.mark.parametrize('rho',[0.,.25,.5])
def test_completion_probability_uses_left_limit(now,duration,overhead,rho):
    actual=p.action_statistics(job(remaining=duration),contact(),now,duration,overhead,rho)
    _,expected,_=enumerated(contact(),now,duration,overhead,rho)
    assert actual['immediate_completion_probability']==pytest.approx(expected)
    shorter=p.action_statistics(job(remaining=duration+1),contact(),now,duration,overhead,rho)
    assert shorter['immediate_completion_probability']==0


@pytest.mark.parametrize('usable',[300.,600.,900.])
def test_no_alarm_and_full_ack_nested_evidence(usable):
    actual=p.action_statistics(job(),contact(),900.,600.,rho=.25,info={'c':{'usable_through':usable}})
    expected,_,denom=enumerated(contact(),900.,600.,10.,.25,usable)
    assert actual['expected_bytes']==pytest.approx(expected)
    assert actual['conditioning_probability']==pytest.approx(denom)


def test_full_ack_exactly_at_forecast_boundary_uses_left_limit():
    actual=p.action_statistics(
        job(), contact(), 600., 100., rho=0.,
        info={'c': {'usable_through': 600.}},
    )
    # S(600-) is the first-bin value, 0.8; the post-boundary value 0.5
    # must not be used for an ACK timestamped exactly at 600 s.
    assert actual['conditioning_probability']==pytest.approx(.8)


def test_whole_curve_floor_keeps_conditional_survival_coherent():
    c=contact(isotonic=np.zeros(3))
    actual=p.action_statistics(job(),c,900.,300.,rho=.5)
    # After no alarm by900, the regularized model's residual1e-6 tail is the
    # only possible atom. Its conditional survival is1, not a numerator0.
    assert actual['survival_floor_used']
    assert actual['conditioning_probability']==1e-6
    assert actual['expected_bytes']==pytest.approx(300.)


@pytest.mark.parametrize('curve',[(.5,.8),(-.1,), (1.1,), (math.nan,), (), [[.5]]])
def test_invalid_survival_rejected(curve):
    with pytest.raises(ValueError): p.action_statistics(job(),contact(isotonic=curve),0.,300.)


def choose(queued=None,contacts=None,**kwargs):
    return p.choose_job_action([job()] if queued is None else queued,[contact()] if contacts is None else contacts,
        kwargs.pop('now',0.),kwargs.pop('busy',{}),kwargs.pop('blocked',set()),
        kwargs.pop('fixed',{}),kwargs.pop('info',{}),**kwargs)


def test_empty_and_infeasible_candidates_return_none():
    assert choose(queued=[]) is None
    assert choose(contacts=[]) is None
    assert choose(busy={'sat:s':1}) is None
    assert choose(blocked={'c'}) is None
    assert choose(fixed={'gs:g':[(0.,1800.)]}) is None


def test_future_contact_curve_not_read_and_does_not_change_current_decision():
    class Future:
        key='future';sat='s';gs='g';start=2000.;end=3000.;rate_gb_s=100.
        @property
        def isotonic(self): raise AssertionError('future episode-start forecast leak')
    assert choose(contacts=[contact(),Future()])==choose()


def test_forecast_free_never_reads_any_curve():
    c=contact(isotonic=None)
    diagnostic={}
    selected=choose(contacts=[c],forecast=False,diagnostic=diagnostic)
    assert selected is not None
    stats=diagnostic['selected']
    assert stats['expected_bytes']==pytest.approx(selected[2])
    assert stats['forecast'] is False


def test_capacity_condition_relaxes_busy_and_conditional_reservations():
    diagnostic={}
    # Guard truncates current candidates at100; it must not reduce the valid
    # future nominal capacity upper bound when not irrevocable hard fixed.
    choose(queued=[job(remaining=1000.)],fixed={'gs:g':[(100.,1800.)]},hard_fixed={},diagnostic=diagnostic)
    assert diagnostic['selected']['nominal_capacity_upper_bound_gb']==1800.
    assert diagnostic['selected']['passes_necessary_nominal_capacity_condition']


def test_capacity_overlap_uses_max_rate_not_sum():
    d={}
    choose(queued=[job(remaining=1900.)],contacts=[contact(),contact(key='other',gs='h')],diagnostic=d)
    assert d['selected']['nominal_capacity_upper_bound_gb']==1800.
    assert not d['selected']['passes_necessary_nominal_capacity_condition']


def test_variants_zero_only_the_requested_score_terms():
    d={};choose(completion_term=False,deadline_screen=False,diagnostic=d)
    assert all(c['score'][0:2]==[0,0.] for c in d['candidates'])
    assert d['completion_term'] is False and d['deadline_screen'] is False


def test_deterministic_priority_ordinal_tie_and_public_log():
    d={};selected=choose(queued=[job(id='low',priority=1),job(id='high',priority=10)],diagnostic=d)
    assert selected[0]=='high'
    assert d['selected']['job_id']=='high'
    assert 'hidden_onset' not in str(d)


def test_duration_limit_and_invalid_residual():
    with pytest.raises(ValueError):p.action_statistics(job(remaining=100.),contact(),0.,300.)
    for rho in [-.1,1.,math.nan]:
        with pytest.raises(ValueError):p.action_statistics(job(),contact(),0.,300.,rho=rho)


def test_strict_probability_does_not_inherit_engine_completion_tolerance():
    stats=p.action_statistics(job(remaining=300.+5e-8),contact(),0.,300.)
    assert stats['immediate_completion_probability']==0.
