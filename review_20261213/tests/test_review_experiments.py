from pathlib import Path
import sys
import math
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import review_common
import review_scheduler as new
import r61_rolling_scheduler as old
import run_r38_queue as q
from run_review_geometry import validate,ConventionalPlanner

def fixture(deadline=1000):
    tasks={'a':dict(priority=1,atoms=[dict(volume=.4)]),'b':dict(priority=2,atoms=[dict(volume=.3)])}
    jobs=[dict(id=k,task=k,sat='s',ready=0.,deadline=deadline,priority=i+1,volume=v) for i,(k,v) in enumerate([('a',.4),('b',.3)])]
    contacts=[q.PublicContact('c','s','g',0,1000,.001,(.9,)*12,(.9,)*12)]
    return tasks,jobs,{},contacts,{'c':math.inf},{'s':5.}

def test_zero_delay_preserves_frozen_execution():
    args=fixture()
    a=old.simulate(*args,'isotonic',capture_actions=True,reclaim='observed',planner='rolling')
    b=new.simulate(*args,'isotonic',capture_actions=True,reclaim='observed',planner='rolling')
    assert a['actions']==b['actions']
    for key in ['request_count_completed','goodput','occupied_seconds','priority']:
        assert a[key]==b[key]
    for x,y in zip(a['acknowledgements'],b['acknowledgements']):
        assert x=={k:y[k] for k in x}

def test_ack_delay_separates_radio_release_and_observation():
    args=fixture()
    r=new.simulate(*args,'isotonic',capture_actions=True,reclaim='observed',ack_delay=20.,external_planner=ConventionalPlanner('edf'))
    spec=dict(tasks=args[0],jobs=args[1])
    validate(r,spec,args[3],args[4],0.,20.)
    assert all(a['time']==a['received_at']+20 for a in r['acknowledgements'])
    first=r['acknowledgements'][0]
    # A different job can use the released radio before the earlier ACK.
    assert any(first['received_at']<=a[0]<first['time'] and a[1]!=first['job'] for a in r['actions'])

def test_receipt_before_deadline_can_be_acknowledged_later():
    tasks,jobs,fixed,contacts,hidden,storage=fixture(410.)
    tasks={'a':tasks['a']};jobs=jobs[:1]
    r=new.simulate(tasks,jobs,fixed,contacts,hidden,storage,'isotonic',capture_actions=True,ack_delay=20.,external_planner=ConventionalPlanner('edf'))
    assert r['request_count_completed']==1
    assert r['acknowledgements'][0]['received_at']==410
    assert r['acknowledgements'][0]['time']==430

def test_partial_ack_has_no_premature_retransmission():
    args=list(fixture());args[4]={'c':100.}
    r=new.simulate(*args,'isotonic',capture_actions=True,ack_delay=20.)
    validate(r,dict(tasks=args[0],jobs=args[1]),args[3],args[4],0.,20.)
    assert r['goodput']<1

def test_invalid_ack_delay_rejected():
    with pytest.raises(ValueError):new.simulate(*fixture(),'isotonic',ack_delay=-1)

def test_numerical_milp_proposal_cannot_book_busy_radio(monkeypatch):
    import run_review_geometry as r
    tasks,jobs,fixed,contacts,hidden,storage=fixture()
    jobs=[dict(j,status='queued',remaining=j['volume'],available=0.) for j in jobs]
    monkeypatch.setattr(r,'solve_nominal',lambda *args,**kwargs:dict(solver={},slots=[dict(start=0.,job='a',contact='c',duration=100.)]))
    planner=ConventionalPlanner('milp')
    action,wake=planner(jobs,contacts,0.,{'gs:g':1},set(),{},None,10.,0.,{},[],{},storage)
    assert action is None and wake is None
    assert planner.rejected_dispatches==1

def test_unobserved_future_failure_cannot_change_initial_dispatch():
    args=list(fixture())
    a=new.simulate(*args,'isotonic',capture_actions=True,planner='rolling',reclaim='observed',ack_delay=1.)
    args[4]={'c':100.}
    b=new.simulate(*args,'isotonic',capture_actions=True,planner='rolling',reclaim='observed',ack_delay=1.)
    assert a['actions'][0]==b['actions'][0]

def test_milp_guard_rejects_protected_interval(monkeypatch):
    import run_review_geometry as r
    tasks,jobs,fixed,contacts,hidden,storage=fixture()
    jobs=[dict(j,status='queued',remaining=j['volume'],available=0.) for j in jobs]
    monkeypatch.setattr(r,'solve_nominal',lambda *args,**kwargs:dict(solver={},slots=[dict(start=0.,job='a',contact='c',duration=100.)]))
    planner=ConventionalPlanner('milp')
    action,wake=planner(jobs,contacts,0.,{},set(),{'gs:g':[(50.,100.)]},None,10.,0.,{},[],{},storage)
    assert action is None and planner.rejected_dispatches==1
