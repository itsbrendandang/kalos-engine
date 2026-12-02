"""Runtime configuration for the LLM tier of `kalos.normalize`.

Import-light by design (stdlib only) - this module never imports `anthropic`
or `pydantic`, so `kalos.normalize` stays usable without the `normalize`
extra installed. The only thing read from the environment for the Anthropic
provider is whether an API key is *present* - the key's value is never read
into a variable that outlives `credentials_available`, never logged, and
never persisted anywhere in this package.

`KALOS_LLM_PROVIDER` selects which live provider `propose_plan` may call:
  - `"anthropic"` (default, unchanged behavior): live path gated on
    `ANTHROPIC_API_KEY` being present, exactly as before this env var existed.
  - `"ollama"`: a self-hosted, open-source model reached over HTTP (see
    `llm.py`'s `_live_plan_ollama`). No credential is required or read; the
    live path is always attempted (reachability is checked at CALL time via
    a health-check, never here), and any failure falls back to the offline
    plan exactly like an Anthropic API failure does.
  - `"none"`: forces `enabled_live = False` unconditionally, regardless of
    `ANTHROPIC_API_KEY` - a hard "never call any LLM, deterministic only"
    switch.
An unrecognized value falls back to `"anthropic"` rather than raising, same
as a malformed `max_sample` falls back to its default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from kalos.config.env import env_enum
from kalos.config.paid import no_paid_calls
from kalos.providers.anthropic_provider import (
    credentials_available as _provider_credentials_available,
)
from kalos.providers.ollama_provider import DEFAULT_MODEL as _DEFAULT_OLLAMA_MODEL
from kalos.providers.openai_compatible_provider import (
    DEFAULT_URL as _DEFAULT_OPENAI_URL,
)
from kalos.providers.openai_compatible_provider import (
    _remote_allowed as _openai_remote_allowed,
)
from kalos.providers.openai_compatible_provider import (
    openai_model as _openai_model,
)
from kalos.providers.openai_compatible_provider import (
    openai_url as _openai_url,
)

_MODEL_ENV_VAR = "KALOS_NORMALIZE_MODEL"
_MAX_SAMPLE_ENV_VAR = "KALOS_NORMALIZE_MAX_SAMPLE"
_API_KEY_ENV_VAR = "ANTHROPIC_API_KEY"
_PROVIDER_ENV_VAR = "KALOS_LLM_PROVIDER"
_OLLAMA_URL_ENV_VAR = "KALOS_OLLAMA_URL"
_OLLAMA_MODEL_ENV_VAR = "KALOS_OLLAMA_MODEL"

_DEFAULT_MODEL = "claude-sonnet-5"
_DEFAULT_MAX_SAMPLE = 5
_MIN_MAX_SAMPLE = 1
_MAX_MAX_SAMPLE = 20

Provider = Literal["anthropic", "ollama", "openai", "none"]
_PROVIDERS: tuple[Provider, ...] = ("anthropic", "ollama", "openai", "none")
_DEFAULT_PROVIDER: Provider = "anthropic"
_DEFAULT_OLLAMA_URL = "http://localhost:11434"


@dataclass(frozen=True)
class NormalizeConfig:
    """Resolved configuration for one `propose_plan` call.

    `enabled_live` gates whether ANY live provider is attempted:
      - `provider == "none"`: always `False`.
      - `provider == "ollama"`: always `True` (no credential concept; a
        misconfigured/unreachable server is caught by the live call's own
        health-check + try/except, not here).
      - `provider == "openai"`: `True` for local loopback URLs or when
        remote OpenAI-compatible access is permitted (`KALOS_OPENAI_ALLOW_REMOTE`
        and `KALOS_NO_PAID_CALLS` off).
      - `provider == "anthropic"`: `credentials_available()` at load time,
        unless `KALOS_NO_PAID_CALLS` disables hosted calls.
    The Anthropic API key itself is never stored on this object - only the
    boolean presence check.
    """

    model: str
    max_sample: int
    enabled_live: bool
    provider: Provider = _DEFAULT_PROVIDER
    ollama_url: str = _DEFAULT_OLLAMA_URL
    ollama_model: str = _DEFAULT_OLLAMA_MODEL
    openai_url: str = _DEFAULT_OPENAI_URL
    openai_model: str = ""


def credentials_available() -> bool:
    """Return `True` iff `ANTHROPIC_API_KEY` is set to a non-empty string.

    Delegates to `kalos.providers.anthropic_provider.credentials_available` so
    the env var check lives in one place without creating a providers -> normalize
    cycle.
    """
    return _provider_credentials_available()


def provider_setting() -> Provider:
    """`KALOS_LLM_PROVIDER` as a `Provider`; unknown values raise `ConfigError`."""
    return env_enum(_PROVIDER_ENV_VAR, _PROVIDERS, _DEFAULT_PROVIDER)  # type: ignore[return-value]


def load_config() -> NormalizeConfig:
    """Build a `NormalizeConfig` from the `KALOS_NORMALIZE_*`/`KALOS_LLM_*`/
    `KALOS_OLLAMA_*`/`KALOS_OPENAI_*` environment.

    - `model`: `KALOS_NORMALIZE_MODEL`, default `"claude-sonnet-5"` (the
      Anthropic model id; unused by the `"ollama"`/`"openai"`/`"none"` providers).
    - `max_sample`: `KALOS_NORMALIZE_MAX_SAMPLE`, default `5`, clamped to
      `[1, 20]`. A non-integer value falls back to the default rather than
      raising, since a malformed env var should degrade gracefully to the
      offline-safe default, not crash plan proposal.
    - `provider`: `KALOS_LLM_PROVIDER`, default `"anthropic"`. An
      unrecognized value RAISES `ConfigError` (fail closed: a typo of `none`
      must not reach a live API). The startup check refuses it first.
    - `ollama_url` / `ollama_model`: `KALOS_OLLAMA_URL` (default
      `"http://localhost:11434"`) / the cascade's quality model
      (`KALOS_LLM_QUALITY_MODEL`, else `KALOS_OLLAMA_MODEL`, else
      `"qwen2.5:7b-instruct"`) - only consulted when `provider == "ollama"`. The fast
      model is `KALOS_LLM_FAST_MODEL` (`kalos.providers.cascade`).
    - `openai_url` / `openai_model`: `KALOS_OPENAI_BASE_URL` / `KALOS_OPENAI_MODEL`.
    - `enabled_live`: see `NormalizeConfig`'s docstring for the per-provider
      rule. The Anthropic key value itself is never read into this object.
    """
    model = os.environ.get(_MODEL_ENV_VAR, _DEFAULT_MODEL) or _DEFAULT_MODEL

    raw_max_sample = os.environ.get(_MAX_SAMPLE_ENV_VAR)
    try:
        max_sample = int(raw_max_sample) if raw_max_sample is not None else _DEFAULT_MAX_SAMPLE
    except ValueError:
        max_sample = _DEFAULT_MAX_SAMPLE
    max_sample = max(_MIN_MAX_SAMPLE, min(_MAX_MAX_SAMPLE, max_sample))

    provider = provider_setting()

    ollama_url = os.environ.get(_OLLAMA_URL_ENV_VAR, _DEFAULT_OLLAMA_URL) or _DEFAULT_OLLAMA_URL
    from kalos.providers.cascade import quality_model

    ollama_model = quality_model()
    openai_url_val = _openai_url()
    openai_model_val = _openai_model()

    if provider == "none":
        enabled_live = False
    elif provider == "ollama":
        enabled_live = True
    elif provider == "openai":
        enabled_live = _openai_remote_allowed(openai_url_val)
    else:
        enabled_live = credentials_available() and not no_paid_calls()

    return NormalizeConfig(
        model=model,
        max_sample=max_sample,
        enabled_live=enabled_live,
        provider=provider,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
        openai_url=openai_url_val,
        openai_model=openai_model_val,
    )


__all__ = ["NormalizeConfig", "Provider", "credentials_available", "load_config"]
