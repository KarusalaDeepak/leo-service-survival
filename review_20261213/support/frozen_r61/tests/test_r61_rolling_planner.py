"""Outcome-free analytic contracts for nominal rolling-horizon plan comparison."""
import copy
import math
from pathlib import Path
import sys
import time
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from r60_reservation_scheduler import q
import r61_rolling_planner as planner

def contact(key,sat='s',gs='g',start=0.,end=500.,rate=1.,curve=None):
    curve=tuple(curve or [1.]*12)
    return q.PublicContact(key,sat,gs,start,end,rate,curve,curve)

def job(jid,sat='s',ready=0.,remaining=10.,deadline=500.,priority=1):
    return dict(id=jid,sat=sat,ready=ready,available=ready,remaining=remaining,deadline=deadline,priority=priority,status='queued' if ready<=0 else 'unready')

def choose(jobs,contacts,now=0.,**kw):
    return planner.choose_rolling_action(jobs,contacts,now,kw.pop('busy',{}),kw.pop('blocked',set()),kw.pop('guarded',{}),kw.pop('info',{}),
        hard_fixed=kw.pop('hard_fixed',{}),live_slots=kw.pop('live_slots',[]),active_actions=kw.pop('active_actions',[]),**kw)

def positive():
    # The earlier greedy long action leaves the future short job behind; a
    # later A contact supplies actual joint completion/byte headroom.
    return [job('A',remaining=120,deadline=200,priority=8),job('B',ready=20,remaining=10,deadline=60)], [contact('A0',end=120),contact('A1',start=130,end=200),contact('B',start=20,end=60)]

def test_real_multi_action_lookahead_wait_has_joint_headroom():
    jobs,contacts=positive();out=choose(jobs,contacts)
    assert out['action'] is None and out['wait_until']==20
    cert=out['diagnostic']['certificate'];ref=cert['reference'];selected=cert['selected']
    assert ref['terminal']['completed']==1 and ref['terminal']['expected_bytes']==pytest.approx(120)
    assert selected['terminal']['completed']==2 and selected['terminal']['expected_bytes']==pytest.approx(130)
    assert [(a['job'],a['start'],a['end']) for a in selected['actions']]==[('B',20,40),('A',40,120),('A',130,190)]
    assert selected['terminal']['per_job']['A']['nominal_completed']
    assert selected['terminal']['per_job']['A']['expected_bytes']>=ref['terminal']['per_job']['A']['expected_bytes']

def test_negative_headroom_rejects_completion_for_fewer_bytes():
    jobs=[job('A',remaining=120,deadline=120),job('B',ready=20,remaining=10,deadline=60)]
    contacts=[contact('A0',end=120),contact('B',start=20,end=60)]
    out=choose(jobs,contacts)
    assert out['action'][0]=='A' and out['wait_until'] is None
    assert out['diagnostic']['guard_rejections']['bytes']>0
    other=choose(jobs,contacts,protect_bytes=False)
    assert other['action'] is None and other['wait_until']==20
    assert other['diagnostic']['certificate']['selected']['terminal']['completed']==1

def test_independent_high_identity_is_preserved_nonvacuously():
    jobs,contacts=positive();jobs.append(job('H',sat='h',remaining=50,deadline=100,priority=10));contacts.append(contact('H',sat='h',gs='gh',end=100))
    out=choose(jobs,contacts)
    # Other radio can work immediately while the conflicting pair is held.
    assert out['action'][0]=='H'
    # First action is the same H action, so no deviation certificate is
    # emitted yet; directly inspect both deterministic model continuations.
    prepared=[planner._prepare(c,0,{},True) for c in contacts]
    for name in ['baseline','hold']:
        plan=planner._rollout(name,jobs,prepared,0,1800,{}, {},[],[],set(),10,0,('H','H',50),None,{})
        h=plan['terminal']['per_job']['H'];assert h['nominal_completed'] and h['nominal_progress']==50 and h['expected_bytes']==50

def test_frozen_root_conditioning_does_not_assume_future_no_alarm():
    c=contact('x',end=2000,curve=[.8,.6,.4,.2]+[.1]*8)
    p=planner._prepare(c,400,{},True)
    assert p.denominator==1
    assert planner.expected_bytes(p,700,100,0,0)==pytest.approx(60)
    # A known past full ACK legitimately changes the ROOT denominator.
    p=planner._prepare(c,400,{'x':{'usable_through':350}},True)
    assert p.denominator==.8
    assert planner.expected_bytes(p,700,100,0,0)==pytest.approx(75)

class PoisonFuture:
    def __init__(self,c):
        for k in ['key','sat','gs','start','end','rate_gb_s']:setattr(self,k,getattr(c,k))
    @property
    def isotonic(self):raise AssertionError('unopened assigned forecast read')

def test_unopened_assigned_forecast_is_never_read_after_virtual_open():
    jobs,contacts=positive();contacts=[PoisonFuture(c) if c.start>0 else c for c in contacts]
    out=choose(jobs,contacts)
    assert out['wait_until']==20
    for c in out['diagnostic']['certificate']['public_state']['contacts']:
        if c['start']>0:assert c['curve'] is None

def test_unopened_forecast_mutations_leave_complete_decision_identical():
    jobs,contacts=positive();other=[contact(c.key,c.sat,c.gs,c.start,c.end,c.rate_gb_s,[0.]*12) if c.start>0 else c for c in contacts]
    a=choose(jobs,contacts);b=choose(jobs,other)
    assert a['wait_until']==b['wait_until'] and a['diagnostic']==b['diagnostic']

def test_expected_track_does_not_create_zennolike_nominal_residual():
    c=contact('x',end=2000,curve=[.8]*12)
    p=planner._prepare(c,400,{},True)
    j=job('A',remaining=100,deadline=1000);j['available']=400
    plan=planner._rollout('baseline',[j],[p],400,1000,{}, {},[],[],set(),10,0,('A','x',100),None,{})
    a=plan['terminal']['per_job']['A'];assert a['nominal_completed'] and a['remaining']==0
    assert a['expected_bytes']==pytest.approx(80)

def test_short_horizon_extends_to_real_baseline_commitment():
    out=choose([job('A',remaining=1000,deadline=1000)],[contact('x',end=1000)],horizon=300)
    assert out['action'][2]==900
    # Root first commitment remains900payload+10setup, not290payload.
    assert out['diagnostic']['selected_plan']=='baseline'

@pytest.mark.parametrize('rho',[0.,.25,.5])
def test_constant_healthy_expected_bytes_equal_nominal(rho):
    c=planner._prepare(contact('x'),0,{},True)
    assert planner.expected_bytes(c,0,100,10,rho)==pytest.approx(100)

@pytest.mark.parametrize('rho',[0.,.25,.5])
def test_shifted_alarm_formula_matches_direct_step_atoms(rho):
    c=planner._prepare(contact('x',end=2000,curve=[.8,.5,.2]+[.1]*9),0,{},True)
    # Payload[300,900): S=.8 then.5; shiftedS=1 then.8.
    assert planner.expected_bytes(c,290,600,10,rho)==pytest.approx(300*((1-rho)*.8+rho)+300*((1-rho)*.5+rho*.8))

@pytest.mark.parametrize('horizon',[0,-1,math.inf,math.nan])
def test_invalid_horizons_rejected(horizon):
    with pytest.raises(ValueError):choose([job('A')],[contact('x')],horizon=horizon)

@pytest.mark.parametrize('rho',[-.1,1,math.inf,math.nan])
def test_invalid_residual_fraction_rejected(rho):
    with pytest.raises(ValueError):choose([job('A')],[contact('x')],rho=rho)

def test_future_ack_evidence_rejected():
    with pytest.raises(ValueError):choose([job('A')],[contact('x')],info={'x':{'usable_through':10}})

def test_busy_resource_requires_public_planned_end():
    with pytest.raises(ValueError):choose([job('A')],[contact('x')],busy={'sat:s':1,'gs:g':1})

def test_actual_busy_job_releases_only_at_public_planned_end():
    jobs=[job('A',remaining=50,deadline=500),job('B',sat='b',remaining=10,deadline=150)]
    jobs[0]['status']='active';contacts=[contact('A'),contact('B',sat='b')]
    active=[dict(job='A',contact='A',start=0,payload_start=10,amount=50,planned_end=100)]
    out=choose(jobs,contacts,now=20,busy={'sat:s':1,'gs:g':1},active_actions=active)
    assert out['action'] is None and out['wait_until'] is None
    assert out['diagnostic']['plans_evaluated']==0
    # No actual decision exists while busy. Inspect the independent nominal
    # model contract directly, without inventing a wake the engine already has.
    prepared=[planner._prepare(c,20,{},True) for c in contacts]
    plan=planner._rollout('baseline',jobs,prepared,20,1820,{}, {},[],active,set(),10,0,None,None,{})
    assert all(a['start']>=100 for a in plan['actions'])
    assert plan['terminal']['per_job']['A']['expected_bytes']==0
    assert plan['terminal']['per_job']['A']['nominal_progress']==50

def test_current_permanent_block_removes_contact_in_all_plans():
    out=choose([job('A')],[contact('x')],blocked={'x'})
    assert out['action'] is None and out['wait_until'] is None

def test_original_forced_slot_executes_owner_but_stays_guarded_after_completion():
    jobs=[job('H',remaining=10,deadline=500,priority=10),job('A',sat='a',remaining=100,deadline=500)]
    contacts=[contact('H'),contact('A',sat='a')]
    slot=dict(slot_index=0,job='H',contact='H',start=100.,end=210.,duration=100.)
    guarded={'sat:s':[(100.,210.)],'gs:g':[(100.,210.)]}
    out=choose(jobs,contacts,guarded=guarded,live_slots=[slot])
    # H can finish opportunistically before100; guard remains conservative.
    if 'certificate' in out['diagnostic']:
        for plan in [out['diagnostic']['certificate']['reference'],out['diagnostic']['certificate']['selected']]:
            assert all(a['forced'] or a['end']<=100 or a['start']>=210 for a in plan['actions'])

def test_storage_admission_occurs_at_public_future_ready_time():
    jobs=[job('A',remaining=100,deadline=500),job('B',ready=20,remaining=100,deadline=500)]
    out=choose(jobs,[contact('x')],storage={'s':100})
    if 'certificate' in out['diagnostic']:
        for plan in [out['diagnostic']['certificate']['reference'],out['diagnostic']['certificate']['selected']]:
            b=plan['terminal']['per_job']['B'];assert b['nominal_progress']==0

def test_inputs_are_not_mutated():
    jobs,contacts=positive();before=copy.deepcopy(jobs);choose(jobs,contacts);assert jobs==before

def test_original_plan_and_tie_order_are_deterministic():
    jobs,contacts=positive();a=choose(jobs,contacts);b=choose(jobs,contacts);assert a['diagnostic']==b['diagnostic']


def test_no_available_action_never_evaluates_portfolio(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('no-action state must not run future portfolios')
    monkeypatch.setattr(planner,'_rollout',forbidden)
    out=choose([job('A',ready=100)],[contact('later',start=100)])
    assert out['action'] is None and out['wait_until'] is None
    assert out['diagnostic']['plans_evaluated']==0
    assert out['diagnostic']['reference_plan'] is None


@pytest.mark.parametrize('blocked',[set(),{'a'},{'b'},{'a','b','c'}])
def test_prepared_capacity_integral_matches_frozen_reference(blocked):
    contacts=[contact('a',start=0,end=700,rate=1),contact('b',start=200,end=900,rate=2),contact('c',start=800,end=1300,rate=.5)]
    fixed=[(400.,450.),(1000.,1100.)]
    envelope=planner._capacity_envelope(contacts,fixed,blocked)
    for left in [-10.,0.,200.,399.,400.,425.,450.,700.,850.,1000.,1100.,1300.]:
        for right in [0.,200.,400.,450.,700.,900.,1000.,1100.,1300.,1500.]:
            assert envelope(left,right)==pytest.approx(planner.public_capacity_gb(contacts,left,right,fixed,blocked),abs=1e-10)
