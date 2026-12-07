"""Lightweight probability calibrators imported by training, API, and dashboard."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


class PlattLogitCalibrator:
    """1D logistic calibration fitted on clipped log-odds."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(C=10.0, max_iter=200)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> PlattLogitCalibrator:
        z = _logit(probs).reshape(-1, 1)
        self.lr.fit(z, np.asarray(y, dtype=np.int32))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        z = _logit(probs).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1].astype(np.float64)


class IsotonicCalibrator:
    """Isotonic regression calibrator with probability clipping."""

    def __init__(self) -> None:
        self.iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")

    def fit(self, probs: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        self.iso.fit(
            np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6),
            np.asarray(y, dtype=np.float64),
        )
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(np.asarray(probs, dtype=np.float64)), 1e-6, 1.0 - 1e-6)


class IdentityCalibrator:
    """Pass-through calibrator."""

    def fit(self, probs: np.ndarray, y: np.ndarray) -> IdentityCalibrator:  # noqa: ARG002
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
