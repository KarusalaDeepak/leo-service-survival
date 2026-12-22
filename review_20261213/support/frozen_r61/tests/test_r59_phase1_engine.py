"""Independent end-to-end R59 checks against saved-trace physical laws."""
import ast
from collections import defaultdict,deque
import copy
import inspect
import math
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import r58_service_scheduler as old
import r59_phase1_scheduler as engine
from audit_r58_validation import validate_trace
from analyze_r59_reservation_overhead import analyze_trace


@pytest.fixture(autouse=True)
def zero_stop_offset(monkeypatch):
    monkeypatch.setattr(engine.q,'STOP_OFFSET',0)


def fixture(specs=None,deadline=900.,contacts=None,hidden=None,fixed=None,storage=None):
    specs=specs or [('j','s',0.,500.,8)]
    tasks={name:dict(priority=p,atoms=[dict(volume=volume)]) for name,sat,ready,volume,p in specs}
    jobs=[dict(id=name,task=name,sat=sat,ready=ready,deadline=deadline,volume=volume,priority=p)
          for name,sat,ready,volume,p in specs]
    cs=contacts or [engine.q.PublicContact('early','s','g',0.,500.,1.,(1.,)*12,(1.,)*12),
                    engine.q.PublicContact('later','s','g',400.,900.,1.,(1.,)*12,(1.,)*12)]
    return tasks,jobs,fixed or {},cs,hidden or {c.key:math.inf for c in cs},storage or {sat:1000. for _,sat,*_ in specs}


def run_and_validate(args,rho=0.,reserve=False,**kwargs):
    result=engine.simulate(*args,'isotonic',capture_actions=True,residual_rate=rho,reserve=reserve,**kwargs)
    tasks,jobs,fixed,contacts,hidden,storage=args
    queues=defaultdict(deque);delivered=defaultdict(float)
    for start,jid,key,duration in result['actions']:
        queues[key].append(jid)
    for ack in result['acknowledgements']:
        delivered[queues[ack['contact']].popleft()]+=ack['acknowledged_bytes']
    requests={}
    for tid in tasks:
        js=[j for j in jobs if j['task']==tid]
        requests[tid]=dict(delivered_gb=sum(delivered[j['id']] for j in js),
                           completed=bool(js) and all(j['volume']-delivered[j['id']]<=1e-7 for j in js))
    trace=dict(load=1.,actions=result['actions'],acknowledgements=result['acknowledgements'],
               requests=requests,job_outcomes=result['job_outcomes'],
               **{k:result[k] for k in ('reservation_slots','reservation_events','protection','phase1')})
    context=dict(tasks=tasks,jobs=jobs,fixed=fixed,contacts=contacts,storage=storage)
    metrics=dict(completed=result['request_count_completed'],goodput=result['goodput'],
                 chunks=result['chunks'],storage_rejections=result['storage_rejections'],
                 occupied_seconds=result['occupied_seconds'],priority_fraction=result['priority'])
    audited=validate_trace(dict(trace=trace,metrics=metrics),context,hidden,residual_rate=rho)
    overhead=analyze_trace(trace,context,hidden)
    assert audited['completed']==sum(v['completed'] for v in requests.values())
    return result,trace,overhead


@pytest.mark.parametrize('rho',[0.,.25,.5])
@pytest.mark.parametrize('onset',[0.,5.,85.,300.,math.inf])
@pytest.mark.parametrize('reserve',[False,True])
def test_partial_alarm_setup_and_reservation_paths_pass_independent_physics(rho,onset,reserve):
    result,trace,accounting=run_and_validate(fixture(hidden={'early':onset,'later':math.inf}),rho,reserve)
    assert result['phase1']['reserve']==reserve
    if math.isfinite(onset):
        first=result['acknowledgements'][0]
        assert first['time']<=onset+300.+1e-7
    if not reserve:
        assert trace['reservation_slots']==[]
        assert accounting['metrics']['nominal_reserved_pair_seconds']==0.


def test_alarm_aborts_nominal_chunk_and_switches_only_after_observation():
    result,_,_=run_and_validate(fixture(hidden={'early':85.,'later':math.inf}),rho=.5)
    first=result['acknowledgements'][0]
    assert first['time']==385.
    assert first['acknowledged_bytes']==225.
    assert not first['full_progress']
    assert result['actions'][1][0]>=max(first['time']+10.,400.)
    assert result['job_outcomes']['j']['status']=='done'


def test_future_ready_priority_owner_and_shared_ground_station():
    cs=[engine.q.PublicContact(sat,sat,'shared',0.,220.,1.,(1.,)*12,(1.,)*12) for sat in ('a','b')]
    args=fixture([('low','a',0.,200.,1),('high','b',100.,100.,10)],220.,cs)
    result,_,_=run_and_validate(args,reserve=True)
    assert result['reservation_slots']==[dict(start=100.,end=210.,job='high',contact='b',duration=100.)]
    assert result['actions'][0]==(0.,'low','a',90.)
    assert (100.,'high','b',100.) in result['actions']
    assert result['job_outcomes']['high']['status']=='done'


def test_hard_fixed_interval_splits_occupancy():
    cs=[engine.q.PublicContact('c','s','g',0.,300.,1.,(1.,)*12,(1.,)*12)]
    result,_,_=run_and_validate(fixture([('j','s',0.,200.,8)],300.,cs,fixed={'gs:g':[(120.,150.)]}))
    assert result['actions']==[(0.,'j','c',110.),(150.,'j','c',90.)]
    assert result['request_count_completed']==1


def test_storage_rejection_keeps_released_demand_and_identity():
    cs=[engine.q.PublicContact('c','s','g',0.,100.,1.,(1.,)*12,(1.,)*12)]
    result,trace,_=run_and_validate(fixture([('a','s',0.,8.,8),('b','s',0.,8.,10)],100.,cs,storage={'s':10.}))
    assert result['storage_rejections']==1 and result['job_outcomes']['b']['status']=='rejected'
    assert not trace['requests']['b']['completed']
    assert result['goodput']==.5


def test_nominal_static_admission_does_not_override_actual_storage_rejection():
    cs=[engine.q.PublicContact('c','s','g',0.,100.,1.,(1.,)*12,(1.,)*12)]
    args=fixture([('low','s',0.,8.,1),('high','s',10.,8.,10)],100.,cs,storage={'s':10.})
    result,trace,accounting=run_and_validate(args,reserve=True)
    assert result['protection']['admitted_job_ids']==['high']
    assert result['job_outcomes']['high']['status']=='rejected'
    assert not trace['requests']['high']['completed']
    assert accounting['metrics']['retained_idle_pair_seconds']>0.


def nested_function(module,name):
    simulate=next(n for n in ast.parse(inspect.getsource(module)).body if isinstance(n,ast.FunctionDef) and n.name=='simulate')
    return next(n for n in simulate.body if isinstance(n,ast.FunctionDef) and n.name==name)


def test_actual_execution_finish_physics_ast_identical_to_frozen_r58():
    assert ast.dump(nested_function(engine,'finish'),include_attributes=False)==ast.dump(nested_function(old,'finish'),include_attributes=False)


def test_private_future_changes_cannot_change_initial_public_dispatch(monkeypatch):
    original=engine.choose_job_action;calls=[]
    def spy(queued,contacts,now,busy,blocked,fixed,info,*args,**kwargs):
        calls.append(copy.deepcopy((queued,now,busy,blocked,fixed,info)))
        return original(queued,contacts,now,busy,blocked,fixed,info,*args,**kwargs)
    monkeypatch.setattr(engine,'choose_job_action',spy)
    first,_,_=run_and_validate(fixture(hidden={'early':30.,'later':math.inf}),rho=.5)
    public_first=calls[0];calls.clear()
    second,_,_=run_and_validate(fixture(hidden={'early':80.,'later':math.inf}),rho=.5)
    assert calls[0]==public_first
    assert first['actions'][0]==second['actions'][0]
    assert 'hidden_onsets' not in inspect.signature(original).parameters


@pytest.mark.parametrize('rho',[-.1,1.,1.1,float('nan'),float('inf')])
def test_unsupported_residual_assumptions_rejected_upfront(rho):
    with pytest.raises(ValueError):
        engine.simulate({},[],{},[],{},{} ,'isotonic',residual_rate=rho,reserve=False)
