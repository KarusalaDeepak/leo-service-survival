"""Continuous weighted isotonic calibration with an explicit numerical contract.

The calibrated values solve weighted isotonic least squares on development
scores. Between support points the map is linearly interpolated, not stepped.
Near-indistinguishable input scores are pooled before PAV, keeping the fitted
function continuous with a finite, auditable Lipschitz constant. This is a
specified calibration-rule revision, not an exact reproduction of old steps.
"""
from __future__ import annotations

from typing import Mapping
import numpy as np


class StableIsotonicMap:
    """One-dimensional bounded monotone calibrator; no serialization at inference."""

    def __init__(self, score_tolerance: float = 1e-12):
        if not np.isfinite(score_tolerance) or not 0 < score_tolerance < 1:
            raise ValueError("score_tolerance must be finite and between zero and one")
        self.score_tolerance = float(score_tolerance)

    def fit(self, x, y, sample_weight=None) -> "StableIsotonicMap":
        x, y = np.asarray(x, float), np.asarray(y, float)
        weight = np.ones_like(x) if sample_weight is None else np.asarray(sample_weight, float)
        if x.ndim != 1 or not len(x) or y.shape != x.shape or weight.shape != x.shape:
            raise ValueError("nonempty one-dimensional x, y and weight arrays must match")
        if not np.isfinite(np.concatenate((x, y, weight))).all():
            raise ValueError("fit inputs must be finite")
        if np.any((x < 0) | (x > 1) | (y < 0) | (y > 1)) or np.any(weight < 0) or not np.any(weight > 0):
            raise ValueError("scores/targets must be probabilities with nonnegative nonzero weights")
        self.input_rows_ = len(x)
        positive = weight > 0
        self.positive_weight_rows_ = int(positive.sum())
        order = np.argsort(x[positive], kind="stable")
        xs, ys, ws = x[positive][order], y[positive][order], weight[positive][order]
        # Adjacent-gap connected components give >tolerance separation between
        # clusters. Weighted representatives remain inside their cluster ranges.
        groups = np.cumsum(np.r_[True, np.diff(xs) > self.score_tolerance]) - 1
        total_w = np.bincount(groups, weights=ws)
        knots = np.bincount(groups, weights=xs * ws) / total_w
        target_sum = np.bincount(groups, weights=ys * ws)
        self.coalesced_groups_ = len(knots)
        blocks: list[list[float | int]] = []
        for i in range(len(knots)):
            blocks.append([i, i, float(total_w[i]), float(target_sum[i])])
            while len(blocks) > 1:
                left, right = blocks[-2:]
                if left[3] / left[2] <= right[3] / right[2]:
                    break
                blocks[-2:] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
        values = np.empty(len(knots))
        for left, right, mass, target in blocks:
            values[int(left):int(right)+1] = target / mass
        self.knots_ = np.asarray(knots, float)
        self.values_ = np.clip(values, 0., 1.)
        self._validate_fitted()
        return self

    def _validate_fitted(self) -> None:
        if not hasattr(self, "knots_"):
            raise RuntimeError("isotonic map is not fitted")
        if (self.knots_.ndim != 1 or not len(self.knots_) or self.values_.shape != self.knots_.shape
                or not np.isfinite(np.r_[self.knots_, self.values_]).all()
                or np.any(np.diff(self.knots_) <= 0) or np.any(np.diff(self.values_) < 0)
                or np.any((self.knots_ < 0) | (self.knots_ > 1))
                or np.any((self.values_ < 0) | (self.values_ > 1))):
            raise ValueError("invalid fitted isotonic knots or values")

    @property
    def max_slope_(self) -> float:
        self._validate_fitted()
        return float(np.max(np.diff(self.values_) / np.diff(self.knots_))) if len(self.knots_) > 1 else 0.

    def predict(self, x) -> np.ndarray:
        self._validate_fitted()
        x = np.asarray(x, float)
        if x.ndim != 1 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("prediction scores must be one-dimensional finite probabilities")
        return np.interp(x, self.knots_, self.values_)

    def to_dict(self) -> dict:
        self._validate_fitted()
        return dict(schema_version=1, score_tolerance=self.score_tolerance,
                    knots=self.knots_.tolist(), values=self.values_.tolist(),
                    input_rows=self.input_rows_, positive_weight_rows=self.positive_weight_rows_,
                    coalesced_groups=self.coalesced_groups_)

    @classmethod
    def from_dict(cls, data: Mapping) -> "StableIsotonicMap":
        if data.get("schema_version") != 1:
            raise ValueError("unsupported isotonic map schema")
        result = cls(data["score_tolerance"])
        result.knots_ = np.asarray(data["knots"], float)
        result.values_ = np.asarray(data["values"], float)
        result.input_rows_ = int(data["input_rows"])
        result.positive_weight_rows_ = int(data["positive_weight_rows"])
        result.coalesced_groups_ = int(data["coalesced_groups"])
        result._validate_fitted()
        if (result.coalesced_groups_ != len(result.knots_) or result.positive_weight_rows_ < result.coalesced_groups_
                or result.input_rows_ < result.positive_weight_rows_):
            raise ValueError("invalid isotonic support counts")
        return result
