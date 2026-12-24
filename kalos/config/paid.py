"""Opt-in guard for calls that can spend API credits."""
from __future__ import annotations

import os
from collections.abc import Mapping

_TRUTHY = {"1", "true", "yes", "on"}
_PAID_OFF_VARS = ("KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED")
_HOSTED_API_KEYS = ("ANTHROPIC_API_KEY", "KALOS_OPENAI_API_KEY", "OPENAI_API_KEY")


class PaidCallsOff(RuntimeError):
    """A billable call was refused by the operator's switch."""


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY


def refuse_paid(what: str) -> None:
    """Refuse a paid step when any paid-off switch env var is truthy; unset stays allowed."""
    for var in _PAID_OFF_VARS:
        if _is_truthy(os.environ.get(var)):
            raise PaidCallsOff(f"{what}: refused. Paid calls are off ({var}).")


def no_paid_calls() -> bool:
    """Whether hosted model calls are disabled by operator configuration."""
    try:
        refuse_paid("hosted model")
    except PaidCallsOff:
        return True
    return False


def child_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `base` (default `os.environ`) propagating paid-call safety flags."""
    env = dict(os.environ if base is None else base)
    if no_paid_calls() or any(_is_truthy(env.get(var)) for var in _PAID_OFF_VARS):
        env["KALOS_NO_PAID_CALLS"] = "1"
        env["NO_PAID_CALLS"] = "1"
        env["PAID_SWITCH_LOCKED"] = "1"
        for secret in _HOSTED_API_KEYS:
            env.pop(secret, None)
        return env
    for var in ("NO_PAID_CALLS", "PAID_SWITCH_LOCKED"):
        if var in os.environ and (var not in env or _is_truthy(os.environ[var])):
            env[var] = os.environ[var]
    return env
