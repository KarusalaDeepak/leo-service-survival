"""Public rolling dispatch retaining R60 execution and causal guards."""
import ast,copy,inspect,math,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import r60_reservation_scheduler as old
import r61_rolling_scheduler as engine
from test_r60_reservation_scheduler import scenario,contact,partial_fixture

@pytest.fixture(autouse=True)
def zero_offset(monkeypatch):monkeypatch.setattr(engine.q,'STOP_OFFSET',0)

@pytest.mark.parametrize('rho',[0.,.5])
@pytest.mark.parametrize('reclaim',['none','alarm','observed'])
def test_disabled_planner_entire_result_equals_r60(rho,reclaim):
 args,plan=partial_fixture();common=dict(reservation_plan=plan,capture_actions=True,reclaim=reclaim,residual_rate=rho)
 assert engine.simulate(*args,'isotonic',planner='off',**common)==old.simulate(*args,'isotonic',**common)

def test_execution_finish_ast_unchanged():
 def body(module):
  tree=ast.parse(inspect.getsource(module.simulate));return ast.dump(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='finish'),include_attributes=False)
 assert body(engine)==body(old)

def joint_fixture(extra_contact=True):
 contacts=[contact('A0','a',end=120.),contact('B','b',start=20.,end=60.),contact('H','h',gs='hgs',end=200.)]
 if extra_contact:contacts.append(contact('A1','a',start=130.,end=200.))
 args,plan=scenario([('A','a',0.,120.,1),('B','b',20.,10.,1),('H','h',0.,50.,9)],contacts,[(0.,'H','H',50.)],deadline=200.)
 tasks,jobs,fixed,cs,hidden,storage=args
 for j in jobs:
  j['deadline']=60. if j['id']=='B' else 200. if extra_contact or j['id']=='H' else 120.
  tasks[j['task']]['deadline']=j['deadline']
 plan['public_signature']=engine.public_plan_signature(tasks,jobs,fixed,cs,storage,1.,10,8)
 return args,plan

def run(fixture,planner='rolling',**kwargs):
 args,plan=fixture
 return engine.simulate(*args,'isotonic',reservation_plan=plan,capture_actions=True,reclaim='observed',planner=planner,**kwargs)

def test_joint_headroom_completes_both_and_retains_forced_high_job():
 f=joint_fixture();baseline=run(f,'off');rolling=run(f)
 assert baseline['request_count_completed']==2 and rolling['request_count_completed']==3
 assert sum(j['volume']-j['remaining'] for j in rolling['job_outcomes'].values())==pytest.approx(180.)
 assert baseline['job_outcomes']['H']==rolling['job_outcomes']['H']
 assert baseline['actions'][0]==rolling['actions'][0]==(0.,'H','H',50.)
 assert rolling['planning_certificates'] and rolling['phase3']['changed_first_actions']>0

def test_strict_byte_guard_rejects_original_completion_byte_tradeoff():
 f=joint_fixture(False);a=run(f,'off');b=run(f)
 assert b['request_count_completed']==a['request_count_completed']==1
 assert sum(j['volume']-j['remaining'] for j in b['job_outcomes'].values())>=sum(j['volume']-j['remaining'] for j in a['job_outcomes'].values())-1e-7

def test_private_future_mutation_preserves_first_public_dispatch():
 args,plan=joint_fixture();other=copy.deepcopy(args);other[4]['A0']=40.
 common=dict(reservation_plan=plan,capture_actions=True,reclaim='observed',planner='rolling')
 x=engine.simulate(*args,'isotonic',**common);y=engine.simulate(*other,'isotonic',**common)
 assert x['actions'][:1]==y['actions'][:1]
 assert x['planning_certificates'][0]['certificate']['selected']==y['planning_certificates'][0]['certificate']['selected']

@pytest.mark.parametrize('bad',[0.,-1.,math.inf,math.nan])
def test_invalid_horizon_rejected(bad):
 with pytest.raises(ValueError):run(joint_fixture(),planning_horizon=bad)

def test_unknown_planner_rejected():
 with pytest.raises(ValueError):run(joint_fixture(),planner='unknown')


def test_rolling_rejects_unimplemented_prediction_policy():
 args,plan=joint_fixture()
 with pytest.raises(ValueError):engine.simulate(*args,'frozen',reservation_plan=plan,reclaim='observed',planner='rolling')
