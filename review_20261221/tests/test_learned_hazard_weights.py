import json
import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/leo_service_survival'))
from learned_hazard_weights import LearnedServiceHazard


def training_fixture():
    # Failure category and association are known only in this software fixture.
    x = np.tile(np.arange(12, dtype=float), 8)
    event = (x >= 6).astype(int)
    cause = np.where(event, np.where(x >= 9, "loss", "latency"), "censored")
    return pd.DataFrame(dict(latency_mean_ms=x, event=event, cause=cause,
                             duration_bins=np.where(event, 2, 3)))


def test_censor_boundary_excluded_event_boundary_included():
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(training_fixture())
    f = pd.DataFrame(dict(latency_mean_ms=[1., 1., 1., 1.], duration_bins=[2, 2, 3, 1],
                         event=[0, 1, 0, 0], cause=["censored", "loss", "censored", "censored"]))
    _, labels, owners = model.observed_rows(f)
    assert owners.tolist() == [0, 1, 1, 2, 2]
    assert labels.tolist() == [0, 0, model.causes.index("loss")+1, 0, 0]


def test_fitted_weights_and_probability_contract():
    f = training_fixture()
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(f)
    s = model.predict_survival(f)
    cif = model.predict_cumulative_incidence(f)
    np.testing.assert_allclose(s + cif.sum(axis=2), 1, atol=1e-12)
    assert (np.diff(s, axis=1) <= 0).all()
    assert s[f.latency_mean_ms.lt(3), -1].mean() > s[f.latency_mean_ms.gt(9), -1].mean()
    np.testing.assert_allclose(model.predict_probabilities(f).sum(axis=2), 1, atol=1e-12)


def test_json_roundtrip_preserves_forecasts_and_preprocessing():
    f = training_fixture()
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(f)
    restored = LearnedServiceHazard.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(restored.predict_survival(f), model.predict_survival(f))
    before = restored.to_dict()
    restored.predict_survival(pd.DataFrame({"latency_mean_ms": [np.nan, 1e8]}))
    assert before == restored.to_dict()


def test_binary_event_export_matches_fitted_softmax():
    f = training_fixture()
    f.loc[f.event.eq(1), "cause"] = "loss"
    # fit() checks numeric export against sklearn on every observed interval.
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(f)
    assert model.weights.shape == (1, 4)
    np.testing.assert_allclose(model.predict_survival(f) + model.predict_cumulative_incidence(f)[:, :, 0], 1)


def test_heldout_partition_cannot_fit():
    f = training_fixture()
    with pytest.raises(ValueError, match="training/development"):
        LearnedServiceHazard(["latency_mean_ms"]).fit(f, partition_role="test")
    f.attrs["split_name"] = "test"
    with pytest.raises(ValueError, match="held-out"):
        LearnedServiceHazard(["latency_mean_ms"]).fit(f)


def test_missing_input_and_out_of_horizon_fail():
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(training_fixture())
    with pytest.raises(ValueError, match="missing measured inputs"):
        model.predict_survival(pd.DataFrame({"geo_basis": [1.]}))
    with pytest.raises(ValueError, match="within fitted support"):
        model.predict_survival(training_fixture(), [3])
    with pytest.raises(ValueError, match="outside the fitted horizon"):
        model.expected_usable_seconds(training_fixture(), 601)


def test_restricted_duration_follows_discrete_event_timing():
    f = training_fixture()
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(f)
    model.weights[:] = 0
    model.intercepts[:] = -np.log(2.)  # two causes each with probability 1/4
    np.testing.assert_allclose(model.predict_survival(f)[0], [0.5, 0.25])
    np.testing.assert_allclose(model.expected_usable_seconds(f), 450.)
    np.testing.assert_allclose(model.expected_usable_seconds(f, 450), 375.)


def test_invalid_frozen_coefficients_rejected():
    model = LearnedServiceHazard(["latency_mean_ms"], horizon=2).fit(training_fixture())
    artifact = model.to_dict()
    artifact["scales"] = [0.]
    with pytest.raises(ValueError, match="dimensions/scales"):
        LearnedServiceHazard.from_dict(artifact)
