"""Analytic regressions for continuous curves and independent alarm latency."""
from pathlib import Path
import sys
import os
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import review_common
sys.path.append(str(Path(__file__).resolve().parents[2]/'review_20261213/support/frozen_r61/scripts'))
legacy=Path(__file__).resolve().parents[2]/'review_20261213/support/frozen_r61'
os.environ['PAPER3_CODE_ROOT']=str(legacy/'support/paper3_reference')
sys.path.append(str(legacy/'src'))
import expected_service_controls as score
import review_rolling_planner as rolling

def contact(curve=(.8,.4,.2)):
    return SimpleNamespace(key='c',sat='s',gs='g',start=0.,end=5000.,rate_gb_s=.01,isotonic=curve)

def test_linear_is_continuous_at_first_boundary():
    assert score._survival((.8,.4,.2),150,interpolation='linear') == pytest.approx(.9)
    assert score._survival((.8,.4,.2),300-1e-6,interpolation='linear') == pytest.approx(.8,abs=1e-8)
    assert score._survival((.8,.4,.2),-1,interpolation='linear') == 1.

def test_linear_integral_matches_analytic_fixture():
    c=contact()
    s=score.action_statistics({'remaining':10.},c,300.,100.,0.,interpolation='linear')
    assert s['expected_bytes'] == pytest.approx(11/15)
    p=rolling._prepare(c,300.,{},True,interpolation='linear')
    assert rolling.expected_bytes(p,300.,100.,0.,0.) == pytest.approx(11/15)

def test_grid_does_not_set_alarm_delay():
    c=contact()
    _,d=score._conditional(c,900.,{},True,'isotonic',step_s=600.,first_boundary_s=600.,alarm_lag_s=300.)
    p=rolling._prepare(c,900.,{},True,step_s=600.,first_boundary_s=600.,alarm_lag_s=300.)
    assert d['conditioning_probability'] == p.denominator == .8

@pytest.mark.parametrize('grid',[150.,300.,600.])
@pytest.mark.parametrize('lag',[0.,150.,300.,600.])
@pytest.mark.parametrize('mode',['step','linear'])
def test_credit_matches_independent_dense_quadrature(grid,lag,mode):
    c=contact();now=725.;duration=420.;rho=.4
    fn,d=score._conditional(c,now,{},True,'isotonic',step_s=grid,first_boundary_s=grid,interpolation=mode,alarm_lag_s=lag)
    s=score.action_statistics({'remaining':10.},c,now,duration,10.,rho,step_s=grid,first_boundary_s=grid,interpolation=mode,alarm_lag_s=lag)
    # Independent midpoint quadrature, including clipped conditional segments.
    t=np.linspace(now+10,now+10+duration,100001);m=(t[:-1]+t[1:])/2
    expected=.01*np.mean([(1-rho)*fn(x)+rho*fn(x-lag) for x in m])*duration
    assert s['expected_bytes'] == pytest.approx(expected,abs=3e-5)
    p=rolling._prepare(c,now,{},True,step_s=grid,first_boundary_s=grid,interpolation=mode,alarm_lag_s=lag)
    assert rolling.expected_bytes(p,now,duration,10.,rho) == pytest.approx(s['expected_bytes'],abs=1e-12)

def test_invalid_alarm_delay_rejected():
    with pytest.raises(ValueError):
        score._conditional(contact(),100.,{},True,'isotonic',alarm_lag_s=-1.)
