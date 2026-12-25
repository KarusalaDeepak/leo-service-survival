"""Inspectable measured-service hazard weights, fitted with censored follow-up.

These coefficients concern observed QoS event categories. They do not estimate
the original SPACE geometric/beam/rain coefficients. Inference uses a frozen
numeric JSON artifact, without a pickle or a training-library dependency.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


class LearnedServiceHazard:
    name = "learned_measured_service_weights"

    def __init__(self, feature_columns, *, horizon=12, bin_seconds=300, c=1.0):
        self.features = tuple(feature_columns)
        self.horizon = int(horizon)
        self.bin_seconds = int(bin_seconds)
        self.c = float(c)
        if self.horizon < 1 or self.bin_seconds < 1 or self.c <= 0:
            raise ValueError("positive horizon, bin width and regularization C required")

    def _values(self, frame):
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"missing measured inputs: {sorted(missing)}")
        return frame.loc[:, self.features].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    def _encoded(self, frame):
        x = self._values(frame)
        return (np.where(np.isfinite(x), x, self.medians) - self.means) / self.scales

    @property
    def coefficient_names(self):
        names = [*self.features, "horizon_fraction", "log1p_horizon"]
        if "latency_mean_ms" in self.features:
            names.append("horizon_fraction_x_standardized_mean_rtt")
        return names

    def _design(self, x, steps):
        fraction = np.asarray(steps, float) / self.horizon
        pieces = [x, fraction[:, None], np.log1p(steps)[:, None]]
        if "latency_mean_ms" in self.features:
            pieces.append((fraction * x[:, self.features.index("latency_mean_ms")])[:, None])
        return np.column_stack(pieces)

    def observed_rows(self, frame):
        """At censor d, bin d is unknown; observed events include bin d."""
        x = self._encoded(frame)
        durations = frame.duration_bins.to_numpy(float)
        events = frame.event.to_numpy(float)
        if (not np.isfinite(durations).all() or (durations < 1).any()
                or (durations != np.floor(durations)).any()
                or not np.isin(events, [0, 1]).all()):
            raise ValueError("positive integer boundaries and binary event flags required")
        mapping = {name: i + 1 for i, name in enumerate(self.causes)}
        indices, steps, labels = [], [], []
        for i, (duration, event) in enumerate(zip(durations.astype(int), events.astype(int))):
            last = min(self.horizon, duration if event else duration - 1)
            for step in range(1, last + 1):
                indices.append(i)
                steps.append(step)
                labels.append(mapping[str(frame.iloc[i]["cause"])]
                              if event and step == duration else 0)
        if not indices:
            raise ValueError("no observed hazard intervals")
        return self._design(x[indices], np.asarray(steps)), np.asarray(labels), np.asarray(indices)

    def fit(self, frame, *, partition_role="training"):
        if partition_role not in {"training", "development"}:
            raise ValueError("weights must be fitted on training/development only")
        if frame.attrs.get("split_name") in {"test", "calibration", "evaluation"}:
            raise ValueError("frame is labelled as a held-out partition")
        values = self._values(frame)
        self.medians = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any()
                                 else 0.0 for v in values.T])
        filled = np.where(np.isfinite(values), values, self.medians)
        self.means = filled.mean(axis=0)
        scale = filled.std(axis=0)
        self.scales = np.where(scale > 1e-8, scale, 1.0)
        eligible = frame.event.eq(1) & frame.duration_bins.le(self.horizon)
        self.causes = sorted(frame.loc[eligible, "cause"].astype(str).unique().tolist())
        if not self.causes or any(c in {"censored", "unknown", "nan"} for c in self.causes):
            raise ValueError("observed service-event categories required")
        x, y, owners = self.observed_rows(frame)
        if len(np.unique(y)) < 2:
            raise ValueError("both survived intervals and events required")
        estimator = LogisticRegression(C=self.c, max_iter=3000, tol=1e-8,
                                       multi_class="multinomial", solver="lbfgs")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(x, y)
        if not np.array_equal(estimator.classes_, np.arange(len(self.causes) + 1)):
            raise ValueError("event category encoding is incomplete")
        if len(estimator.classes_) == 2:
            self.weights = 2 * estimator.coef_.copy()
            self.intercepts = 2 * estimator.intercept_.copy()
        else:
            self.weights = estimator.coef_[1:] - estimator.coef_[0]
            self.intercepts = estimator.intercept_[1:] - estimator.intercept_[0]
        self.fit_summary = dict(
            partition_role=partition_role, episodes=len(frame), observed_intervals=len(y),
            event_counts={name: int((y == i + 1).sum()) for i, name in enumerate(self.causes)},
            censored_episodes=int(frame.event.eq(0).sum()), optimizer_iterations=int(estimator.n_iter_.max()),
            zero_observed_interval_episodes=int(len(frame) - len(np.unique(owners))),
        )
        # The serialized reference-category softmax must reproduce sklearn.
        numeric = softmax(np.column_stack([np.zeros(len(x)), x @ self.weights.T + self.intercepts]), axis=1)
        np.testing.assert_allclose(numeric, estimator.predict_proba(x), rtol=1e-11, atol=1e-13)
        return self

    def predict_probabilities(self, frame):
        x = self._encoded(frame)
        result = []
        for step in range(1, self.horizon + 1):
            z = self._design(x, np.full(len(frame), step))
            logits = z @ self.weights.T + self.intercepts
            result.append(softmax(np.column_stack([np.zeros(len(frame)), logits]), axis=1))
        return np.stack(result, axis=1)

    def predict_survival(self, frame, horizons=None):
        horizons = np.arange(1, self.horizon + 1) if horizons is None else np.asarray(list(horizons))
        if ((horizons < 1).any() or (horizons > self.horizon).any()
                or (horizons != np.floor(horizons)).any()):
            raise ValueError("prediction horizons must be integer bins within fitted support")
        return np.cumprod(self.predict_probabilities(frame)[:, :, 0], axis=1)[:, horizons.astype(int)-1]

    def predict_cumulative_incidence(self, frame):
        probs = self.predict_probabilities(frame)
        before = np.column_stack([np.ones(len(frame)), np.cumprod(probs[:, :-1, 0], axis=1)])
        return np.cumsum(before[:, :, None] * probs[:, :, 1:], axis=1)

    def expected_usable_seconds(self, frame, maximum_seconds=None):
        """Restricted mean on the observed five-minute event-boundary grid.

        No sub-bin hazard shape or orbital-to-telemetry association is inferred.
        """
        maximum_seconds = self.horizon * self.bin_seconds if maximum_seconds is None else float(maximum_seconds)
        if not np.isfinite(maximum_seconds) or not 0 < maximum_seconds <= self.horizon * self.bin_seconds:
            raise ValueError("requested duration is outside the fitted horizon")
        s = self.predict_survival(frame)
        widths = np.clip(maximum_seconds - np.arange(self.horizon) * self.bin_seconds, 0, self.bin_seconds)
        return np.column_stack([np.ones(len(frame)), s[:, :-1]]) @ widths

    def to_dict(self):
        return dict(schema_version=1, model="multinomial_discrete_service_hazard",
                    feature_columns=list(self.features), coefficient_names=self.coefficient_names,
                    horizon_bins=self.horizon, bin_seconds=self.bin_seconds, selected_C=self.c,
                    medians=self.medians.tolist(), means=self.means.tolist(), scales=self.scales.tolist(),
                    event_categories=self.causes, reference_category="no_event",
                    weights=self.weights.tolist(), intercepts=self.intercepts.tolist(),
                    fit_summary=self.fit_summary,
                    endpoint="80 ms RTT / 1 percent loss; same limit violated in two adjacent five-minute bins",
                    interpretation="measured QoS associations; physical geometry/beam/rain weights are unidentified",
                    censoring="event at d includes d; censor at d excludes d; horizon survivor encoded H+1")

    @classmethod
    def from_dict(cls, artifact):
        if artifact.get("schema_version") != 1 or artifact.get("model") != "multinomial_discrete_service_hazard":
            raise ValueError("unsupported weight artifact")
        obj = cls(artifact["feature_columns"], horizon=artifact["horizon_bins"],
                  bin_seconds=artifact["bin_seconds"], c=artifact["selected_C"])
        obj.causes = artifact["event_categories"]
        for attribute in ("medians", "means", "scales", "weights", "intercepts"):
            value = np.asarray(artifact[attribute], float)
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite {attribute}")
            setattr(obj, attribute, value)
        if (obj.weights.shape != (len(obj.causes), len(obj.coefficient_names))
                or obj.intercepts.shape != (len(obj.causes),)
                or any(getattr(obj, k).shape != (len(obj.features),) for k in ("medians", "means", "scales"))
                or (obj.scales <= 0).any()
                or artifact["coefficient_names"] != obj.coefficient_names):
            raise ValueError("inconsistent coefficient dimensions/scales")
        obj.fit_summary = artifact["fit_summary"]
        return obj
