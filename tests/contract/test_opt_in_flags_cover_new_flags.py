"""Every flag-like setting in `kalos/config/settings.py` is covered here, and the opt-in
ML flags added on this branch resolve to their off/default behaviour with nothing set.

`tests/contract/test_agent_rules_enforced.py::test_opt_in_ml_flags_default_off` lists two
flags by hand, so a flag added later is silently uncovered. This file closes that gap two
ways:

1. the behaviour of each flag added on this branch is asserted through the public accessor
   in `kalos.config.settings`, with the environment variable unset;
2. every `*_VAR = "KALOS_..."` name in `kalos/config/settings.py` must appear in the
   allow-list below, so a new flag-like variable fails this test until someone classifies
   it and (for an ML behaviour flag) states its default here.

Nothing here reads or writes anything outside the process environment.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from kalos.config import settings

ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "kalos/config/settings.py"

#: ML behaviour flags: unset must mean the documented off/default behaviour, and promoting
#: one needs an opt-in flag plus a before/after scoreboard (AGENTS.md, scripts/trust_golden.py).
ML_BEHAVIOUR_FLAGS = {
    "STRICT_CV_CANDIDATES_VAR",
    "FEAS_ONEHOT_CAT_VAR",
    "SPACE_FILLING_SMALL_N_VAR",
    "GP_KERNEL_VAR",
    "CONFORMAL_STRICT_SMALL_N_VAR",
    "CALIBRATION_MODE_VAR",
    "VALIDATION_MODE_VAR",
}

#: Not an ML behaviour flag: deployment, storage, retention or provider wiring. Changing one
#: changes where the engine runs or stores things, not what a number means.
OPERATIONAL_VARS = {
    "_ALLOW_OPEN_VAR",
    "_ENV_VAR",
    "AUDIT_RETENTION_VAR",
    "CV_WORKERS_VAR",
    "BLOB_STORE_VAR",
    "S3_BUCKET_VAR",
    "S3_PREFIX_VAR",
    "S3_REGION_VAR",
    "S3_ENDPOINT_URL_VAR",
    "TENANT_QUOTAS_JSON_VAR",
}

#: name -> (accessor, value with the variable unset). Each entry is the OFF/default behaviour.
DEFAULTS = {
    "STRICT_CV_CANDIDATES_VAR": (settings.strict_cv_candidates_setting, True),
    "FEAS_ONEHOT_CAT_VAR": (settings.feas_onehot_cat_setting, True),
    "SPACE_FILLING_SMALL_N_VAR": (settings.space_filling_small_n_setting, False),
    "GP_KERNEL_VAR": (settings.gp_kernel_setting, "default"),
    "CONFORMAL_STRICT_SMALL_N_VAR": (settings.conformal_strict_small_n_setting, False),
    "CALIBRATION_MODE_VAR": (settings.calibration_mode_setting, "selection_aware"),
    "VALIDATION_MODE_VAR": (settings.validation_mode_setting, "warn"),
}


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ML_BEHAVIOUR_FLAGS:
        monkeypatch.delenv(getattr(settings, name), raising=False)


def test_gp_kernel_and_conformal_strict_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two flags added on this branch and missing from the older contract test."""
    _clear(monkeypatch)
    # KALOS_GP_KERNEL unset must keep BoTorch's RBF kernel: the behaviour before the flag.
    assert settings.GP_KERNEL_VAR == "KALOS_GP_KERNEL"
    assert settings.gp_kernel_setting() == "default"
    assert settings.gp_kernel_setting() != "matern_dimscaled"
    # KALOS_CONFORMAL_STRICT_SMALL_N unset must keep the previous output (flag off).
    assert settings.CONFORMAL_STRICT_SMALL_N_VAR == "KALOS_CONFORMAL_STRICT_SMALL_N"
    assert settings.conformal_strict_small_n_setting() is False
    # ... and each is reachable: setting it on does change the resolved value.
    monkeypatch.setenv(settings.GP_KERNEL_VAR, "matern_dimscaled")
    monkeypatch.setenv(settings.CONFORMAL_STRICT_SMALL_N_VAR, "1")
    assert settings.gp_kernel_setting() == "matern_dimscaled"
    assert settings.conformal_strict_small_n_setting() is True


@pytest.mark.parametrize("name", sorted(DEFAULTS))
def test_every_ml_behaviour_flag_resolves_to_its_default(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing set, each ML behaviour flag resolves to the value pinned in DEFAULTS.

    Flipping a default in `kalos/config/settings.py` fails here, naming the flag.
    """
    _clear(monkeypatch)
    accessor, expected = DEFAULTS[name]
    actual = accessor()
    assert actual == expected and type(actual) is type(expected), (
        f"{getattr(settings, name)} resolves to {actual!r} with the variable unset; this contract "
        f"pins {expected!r}. An ML behaviour change needs an opt-in flag that is OFF by default plus "
        "a before/after scoreboard (scripts/trust_golden.py), not a flipped default."
    )


def test_ml_behaviour_flags_are_declared_with_their_default() -> None:
    assert set(DEFAULTS) == ML_BEHAVIOUR_FLAGS


def test_every_flag_like_setting_is_classified() -> None:
    """Scan `settings.py` for `*_VAR = "KALOS_..."` and fail on anything not classified above."""
    source = SETTINGS_PATH.read_text(encoding="utf-8")
    found = set(re.findall(r'^(\w*_VAR)\s*=\s*"KALOS_[A-Z0-9_]+"', source, flags=re.MULTILINE))
    assert found, f"no `*_VAR = \"KALOS_...\"` names found in {SETTINGS_PATH}; has the file moved?"

    classified = ML_BEHAVIOUR_FLAGS | OPERATIONAL_VARS
    unclassified = sorted(found - classified)
    assert not unclassified, (
        "new flag-like setting(s) in kalos/config/settings.py are not covered by this contract: "
        f"{unclassified}. Add each to ML_BEHAVIOUR_FLAGS with its accessor and OFF/default value in "
        "DEFAULTS (an ML behaviour flag must default to off), or to OPERATIONAL_VARS when it only "
        "wires deployment, storage or retention."
    )
    stale = sorted(classified - found - {"_ALLOW_OPEN_VAR", "_ENV_VAR"})
    assert not stale, f"classified here but no longer defined in settings.py: {stale}"


def test_every_classified_flag_name_exists_and_is_a_kalos_variable() -> None:
    for name in sorted(ML_BEHAVIOUR_FLAGS | OPERATIONAL_VARS):
        value = getattr(settings, name)
        assert isinstance(value, str) and value.startswith("KALOS_"), f"{name} = {value!r}"
