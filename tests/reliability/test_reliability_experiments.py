"""The experiment module stays torch-free at import and its workers run."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest


def test_package_import_is_torch_free():
    code = ("import sys; import kalos.reliability, kalos.reliability.experiments, kalos.reliability.conformal, "
            "kalos.reliability.diagnostics, kalos.reliability.risk_coverage; "
            "print('torch' in sys.modules or 'botorch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_campaign_worker_is_deterministic_and_separates_easy_from_broken():
    from kalos.reliability.experiments import _run_campaign

    a, b = _run_campaign(("well_behaved", 0)), _run_campaign(("well_behaved", 0))
    assert a == b and a["state"] in {"reliable", "exploratory"}
    tiny = _run_campaign(("tiny_n", 0))
    assert tiny["state"] == "insufficient_evidence"
    shifted = _run_campaign(("shifted_test", 0))
    assert shifted["state"] != "reliable" and "extrapolation" in shifted["failed_checks"]


def test_observation_models_are_seeded():
    from kalos.reliability.experiments import FUNCTIONS, NOISES, observe

    for name, (_, box) in FUNCTIONS.items():
        X = box[0] + np.random.default_rng(0).random((30, box.shape[1])) * (box[1] - box[0])
        for noise in NOISES:
            y1 = observe(name, noise, X, np.random.default_rng(1))
            y2 = observe(name, noise, X, np.random.default_rng(1))
            assert np.array_equal(y1, y2) and np.isfinite(y1).all()


@pytest.mark.slow
def test_gp_workers_run_end_to_end():
    from kalos.reliability.experiments import _run_adaptive, _run_iid

    r = _run_iid(("branin", "homoscedastic", 0))
    assert "failed" not in r and set(r["methods"]) >= {"gp_train60", "split_conformal", "normalized_conformal"}
    a = _run_adaptive(("branin", 0))
    assert "failed" not in a and len(a["iterations"]) == 8
    assert all(it["guarantee"] == "none_adaptive_sampling" for it in a["iterations"])
