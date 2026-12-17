"""CV+ refuses splits that leak the tested row into training (December 2026 review)."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.reliability.conformal import cv_plus_intervals


def _mean(Xtr, ytr, Xte):
    return np.full(len(Xte), float(np.mean(ytr))), None


def test_cv_plus_refuses_leaking_splits_and_meaningless_alpha():
    X = np.arange(12.0).reshape(-1, 1)
    y = np.arange(12.0)
    folds = [np.arange(0, 6), np.arange(6, 12)]
    good = [(folds[1], folds[0]), (folds[0], folds[1])]
    assert cv_plus_intervals(_mean, X, y, X[:1], good, alpha=0.2).available
    leaking = [(np.arange(12), folds[0]), (np.arange(12), folds[1])]
    with pytest.raises(ValueError, match="both the training and the test"):
        cv_plus_intervals(_mean, X, y, X[:1], leaking, alpha=0.2)
    with pytest.raises(ValueError, match=r"alpha < 0\.5"):
        cv_plus_intervals(_mean, X, y, X[:1], good, alpha=0.6)
