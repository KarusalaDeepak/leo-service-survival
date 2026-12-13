from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_common import ROOT
from r58_service_scheduler import service_seconds
from run_review_robustness import fixed_workload
from run_review_geometry import CONFIGS
from r59_expected_delivery import action_statistics
import run_r38_queue as q

@pytest.mark.parametrize('rho',[0.,.25,.5,.75])
def test_fixed_duration_full_payload_equivalence(rho):
    start=10.;end=610.;duration=end-start
    # Includes events during setup, within payload, at end and after end.
    for event in [0.,10.,20.,300.,609.,610.,800.,math.inf]:
        stop=min(end,event+300.)
        received=service_seconds(start,stop,event,rho)
        assert (received>=duration)==(event>=end)
        if event<end: assert duration-received > 1e-8/.001

def test_numerical_byte_tolerance_is_not_a_probability_claim():
    rho=.75;rate=.001;end=610.;event=end-1e-6
    deficit=rate*((end-10.)-service_seconds(10.,end,event,rho))
    assert 0<deficit<1e-8  # explicit boundary sliver handled by ACK tolerance

def test_fixed_demand_keeps_requests_and_rates():
    contacts=pd.read_csv(ROOT/'results/orbit_refresh_20261213/contacts.csv',dtype={'sat':str})
    specs=[fixed_workload({**CONFIGS[0],'stations':n},7201,contacts) for n in [2,4,8]]
    for spec in specs[1:]:
        for key in ['tasks','jobs','storage','fixed']:assert spec[key]==specs[0][key]
    maps=[{c['key']:c['rate_gb_s'] for c in s['contacts']} for s in specs]
    assert maps[0].keys() <= maps[1].keys() <= maps[2].keys()
    assert all(maps[0][k]==maps[2][k] for k in maps[0])

@pytest.mark.parametrize('rho',[0.,.25,.5,.75])
@pytest.mark.parametrize('duration',[290.,600.,900.])
def test_score_matches_enumerated_fixed_duration_event_model(rho,duration):
    curve=tuple(np.linspace(.9,.35,12));rate=.001
    contact=q.PublicContact('c','s','g',0.,4000.,rate,curve,curve)
    job={'remaining':duration*rate}
    stats=action_statistics(job,contact,0.,duration,rho=rho)
    masses=np.r_[1-curve[0],np.asarray(curve[:-1])-np.asarray(curve[1:]),curve[-1]]
    times=list(range(300,3601,300))+[math.inf];end=10.+duration
    amounts=[rate*service_seconds(10.,min(end,t+300.),t,rho) for t in times]
    expected=sum(p*b for p,b in zip(masses,amounts))
    full=sum(p for p,t in zip(masses,times) if t>=end)
    assert stats['expected_bytes']==pytest.approx(expected,abs=1e-14)
    assert stats['immediate_completion_probability']==pytest.approx(full,abs=1e-14)

def test_unit_residual_not_in_execution_contract():
    curve=(.9,)*12
    contact=q.PublicContact('c','s','g',0.,4000.,.001,curve,curve)
    with pytest.raises(ValueError):
        action_statistics({'remaining':.3},contact,0.,300.,rho=1.)
