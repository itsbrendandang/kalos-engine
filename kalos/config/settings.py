"""Kalos portal - deployment security configuration (docs/HARDENING.md, Phase 1c).

Centralizes the security-relevant configuration read from the environment so the
running posture is explicit, testable, and logged once at startup rather than
scattered across the app. Today that is the CORS origin policy; secrets (auth
tokens) are read in `kalos.portal.auth`.

Backward compatible: with nothing configured the portal keeps its permissive
localhost CORS (dev/pilot). Setting `KALOS_CORS_ORIGINS` switches to an explicit
allowlist - the production posture - so a browser page on some other origin can
no longer make credentialed calls to the engine.
"""
from __future__ import annotations

import ipaddress
import logging
import os

from kalos.config.env import ConfigError, env_enum, env_int
from kalos.data.anonymizer import salt_configured

log = logging.getLogger("kalos.portal")

# Dev/pilot default: any loopback origin on any port (matches the pre-1c behavior).
_DEV_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"


def cors_origins() -> list[str]:
    """The explicit CORS allowlist from `KALOS_CORS_ORIGINS` (comma-separated
    absolute origins, e.g. `https://app.acme.com`), or an empty list when unset."""
    raw = os.environ.get("KALOS_CORS_ORIGINS", "")
    return [o.strip() for o in raw.split(",") if o.strip()]


_CORS_ALLOW_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS")
_CORS_ALLOW_HEADERS = ("Authorization", "Content-Type", "X-Request-Id")


def cors_config() -> dict:
    """The CORS middleware kwargs for `app.add_middleware(CORSMiddleware, ...)`.

    With `KALOS_CORS_ORIGINS` set, restrict to that explicit allowlist (the
    production posture). Otherwise fall back to the permissive localhost regex
    (dev/pilot), preserving today's behavior. Methods and headers are restricted
    to the explicit safe set needed by the web client (`Authorization`,
    `Content-Type`, `X-Request-Id`).
    """
    common = {
        "allow_methods": list(_CORS_ALLOW_METHODS),
        "allow_headers": list(_CORS_ALLOW_HEADERS),
    }
    origins = cors_origins()
    if origins:
        return {"allow_origins": origins, **common}
    return {"allow_origin_regex": _DEV_ORIGIN_REGEX, **common}


_ALLOW_OPEN_VAR = "KALOS_ALLOW_OPEN_ACCESS"
_ENV_VAR = "KALOS_ENV"
_KNOWN_ENVS = ("development", "production")
VALIDATION_MODE_VAR = "KALOS_VALIDATION_MODE"
VALIDATION_MODES = ("warn", "strict")
AUDIT_RETENTION_VAR = "KALOS_AUDIT_RETENTION_DAYS"
# Unset means keep every audit row (no archive run). The engine never deletes an
# audit row, whatever this is set to (kalos/portal/migrate.py, schema v4).
# 36500 days is a century: a retention "forever" is spelled as the largest value.
AUDIT_RETENTION_MAX_DAYS = 36_500


class ProductionConfigError(ConfigError):
    """`KALOS_ENV=production` was requested with a posture it does not allow, or
    `KALOS_ENV` holds a value the engine does not recognise."""


def deployment_env() -> str:
    """The deployment environment from `KALOS_ENV`: `production` or
    `development` (the default when unset/empty).

    An unrecognised value RAISES instead of falling back to development: a typo
    such as `KALOS_ENV=prod` would otherwise silently drop every production
    guard, which is exactly the kind of silent failure startup checks exist for.
    """
    return env_enum(_ENV_VAR, _KNOWN_ENVS, "development", error=ProductionConfigError)


def validation_mode_setting() -> str:
    """`KALOS_VALIDATION_MODE`: `warn` (default) or `strict`. Unknown values raise
    `ConfigError` (fail closed; see kalos.envconfig)."""
    return env_enum(VALIDATION_MODE_VAR, VALIDATION_MODES, "warn")


STRICT_CV_CANDIDATES_VAR = "KALOS_CV_STRICT_CANDIDATES"
FEAS_ONEHOT_CAT_VAR = "KALOS_FEAS_ONEHOT_CAT"
SPACE_FILLING_SMALL_N_VAR = "KALOS_SPACE_FILLING_SMALL_N"
FRONTIER_ENGINE_VAR = "KALOS_FRONTIER_ENGINE"
HIERARCHICAL_BATCH_GP_VAR = "KALOS_HIERARCHICAL_BATCH_GP"
TOBIT_CENSORED_VAR = "KALOS_TOBIT_CENSORED"
CV_WORKERS_VAR = "KALOS_CV_WORKERS"
_STRICT_ON = ("1", "true", "yes", "on")
_STRICT_OFF = ("0", "false", "no", "off")


def strict_cv_candidates_setting() -> bool:
    """`KALOS_CV_STRICT_CANDIDATES`: on (default) or off (`0`/`false`/`no`/`off`).
    Off restores the old rule where any cross-validated candidate grouping could
    set the reliability score. Unknown values raise `ConfigError`."""
    return env_enum(STRICT_CV_CANDIDATES_VAR, _STRICT_ON + _STRICT_OFF, "1") in _STRICT_ON


def feas_onehot_cat_setting() -> bool:
    """`KALOS_FEAS_ONEHOT_CAT`: on (default) or off (`0`/`false`/`no`/`off`).
    On makes `FeasibilityClassifier` one-hot encode categorical columns instead
    of treating integer level codes as ordinal. Unknown values raise `ConfigError`."""
    return env_enum(FEAS_ONEHOT_CAT_VAR, _STRICT_ON + _STRICT_OFF, "1") in _STRICT_ON


def space_filling_small_n_setting() -> bool:
    """`KALOS_SPACE_FILLING_SMALL_N`: off (default) or on (`1`/`true`/`yes`/`on`).
    On replaces multi-start qLogNEI with deterministic Sobol+maximin DoE when
    the model is not yet reliable and distinct recipes < 2*d."""
    return env_enum(SPACE_FILLING_SMALL_N_VAR, _STRICT_ON + _STRICT_OFF, "0") in _STRICT_ON


def frontier_engine_setting() -> bool:
    """`KALOS_FRONTIER_ENGINE`: off (default) or on (`1`/`true`/`yes`/`on`).
    On uses the torch-free `WarpedSparseGP` + `JointQLogNEI` / `AdaptiveTuRBO`
    frontier stack on eligible continuous single-objective analyses."""
    return env_enum(FRONTIER_ENGINE_VAR, _STRICT_ON + _STRICT_OFF, "0") in _STRICT_ON


def hierarchical_batch_gp_setting() -> bool:
    """`KALOS_HIERARCHICAL_BATCH_GP`: off (default) or on (`1`/`true`/`yes`/`on`).
    On enables `HierarchicalBatchGP` probing and replacement when batch metadata exists."""
    return env_enum(HIERARCHICAL_BATCH_GP_VAR, _STRICT_ON + _STRICT_OFF, "0") in _STRICT_ON


def tobit_censored_setting() -> bool:
    """`KALOS_TOBIT_CENSORED`: off (default) or on (`1`/`true`/`yes`/`on`).
    On enables `WarpedSparseGP` Tobit likelihood modeling for left-censored rows."""
    return env_enum(TOBIT_CENSORED_VAR, _STRICT_ON + _STRICT_OFF, "0") in _STRICT_ON


def cv_workers_setting() -> int:
    """`KALOS_CV_WORKERS`: worker count for grouped CV (1..8, default 1)."""
    return env_int(CV_WORKERS_VAR, 1, minimum=1, maximum=8)


def audit_retention_days() -> int | None:
    """`KALOS_AUDIT_RETENTION_DAYS`: the opt-in archive window for audit rows.

    None (unset or empty, the default) means keep every row and archive nothing.
    A number N means: at startup and daily, copy rows older than N days to the
    archive file under the state directory (`CampaignStore.archive_audit_log`).
    Rows are never deleted, with or without this setting. A non-integer or a value
    outside 1..36500 raises `ConfigError`, so a typo cannot silently change the
    window."""
    if not os.environ.get(AUDIT_RETENTION_VAR, "").strip():
        return None
    return env_int(AUDIT_RETENTION_VAR, 1, minimum=1, maximum=AUDIT_RETENTION_MAX_DAYS)


def llm_provider_setting() -> str:
    """`KALOS_LLM_PROVIDER` for `kalos.normalize`; unknown values raise `ConfigError`."""
    return env_enum("KALOS_LLM_PROVIDER", ("anthropic", "ollama", "openai", "none"), "anthropic")


CALIBRATION_MODE_VAR = "KALOS_CALIBRATION_MODE"
CALIBRATION_MODES = ("selection_aware", "shift_weighted", "shift_conformal")


def calibration_mode_setting() -> str:
    """`KALOS_CALIBRATION_MODE`: `selection_aware` (default) or `shift_weighted`
    (`shift_conformal` is accepted as an alias for `shift_weighted`).
    Unknown values raise `ConfigError`."""
    value = env_enum(CALIBRATION_MODE_VAR, CALIBRATION_MODES, "selection_aware")
    return "shift_weighted" if value == "shift_conformal" else value


BLOB_STORE_VAR = "KALOS_BLOB_STORE"
S3_BUCKET_VAR = "KALOS_S3_BUCKET"
S3_PREFIX_VAR = "KALOS_S3_PREFIX"
S3_REGION_VAR = "KALOS_S3_REGION"
S3_ENDPOINT_URL_VAR = "KALOS_S3_ENDPOINT_URL"
TENANT_QUOTAS_JSON_VAR = "KALOS_TENANT_QUOTAS_JSON"
JOB_BACKEND_VAR = "KALOS_JOB_BACKEND"
JOB_QUEUE_BACKEND_VAR = "KALOS_JOB_QUEUE_BACKEND"
JOB_BACKENDS = ("sqlite", "postgres")


def job_backend_setting() -> str:
    """`KALOS_JOB_BACKEND` (or `KALOS_JOB_QUEUE_BACKEND` fallback): background job
    queue backend (`sqlite` default, or `postgres`). Unknown values raise `ConfigError`."""
    if os.environ.get(JOB_BACKEND_VAR, "").strip():
        return env_enum(JOB_BACKEND_VAR, JOB_BACKENDS, "sqlite")
    if os.environ.get(JOB_QUEUE_BACKEND_VAR, "").strip():
        return env_enum(JOB_QUEUE_BACKEND_VAR, JOB_BACKENDS, "sqlite")
    return "sqlite"


def blob_store_setting() -> str:
    """`KALOS_BLOB_STORE`: storage backend selector (`local` default, `memory`, `s3`)."""
    return os.environ.get(BLOB_STORE_VAR, "local").strip().lower() or "local"


def s3_bucket_setting() -> str:
    """`KALOS_S3_BUCKET`: S3 bucket name when `KALOS_BLOB_STORE=s3`."""
    return os.environ.get(S3_BUCKET_VAR, "").strip()


def s3_prefix_setting() -> str:
    """`KALOS_S3_PREFIX`: optional key prefix inside `KALOS_S3_BUCKET`."""
    return os.environ.get(S3_PREFIX_VAR, "").strip()


def s3_region_setting() -> str | None:
    """`KALOS_S3_REGION`: optional AWS region for `S3BlobStore`."""
    return os.environ.get(S3_REGION_VAR, "").strip() or None


def s3_endpoint_url_setting() -> str | None:
    """`KALOS_S3_ENDPOINT_URL`: optional S3-compatible endpoint URL."""
    return os.environ.get(S3_ENDPOINT_URL_VAR, "").strip() or None


def tenant_quotas_json_setting() -> str:
    """`KALOS_TENANT_QUOTAS_JSON`: raw JSON policy string for per-tenant quotas."""
    return os.environ.get(TENANT_QUOTAS_JSON_VAR, "").strip()


def check_env_settings() -> None:
    """Validate every enum-valued and bounded `KALOS_*` setting read at startup.

    Called by `python -m kalos.portal` before it binds a socket; the message of a
    `ConfigError` is one line and names the variable. Each read here is the same
    one the running engine performs, so a value accepted here is accepted there.
    """
    deployment_env()
    validation_mode_setting()
    strict_cv_candidates_setting()
    feas_onehot_cat_setting()
    space_filling_small_n_setting()
    frontier_engine_setting()
    hierarchical_batch_gp_setting()
    tobit_censored_setting()
    cv_workers_setting()
    audit_retention_days()
    llm_provider_setting()
    calibration_mode_setting()
    job_backend_setting()


def is_production() -> bool:
    """Whether `KALOS_ENV=production` (see `deployment_env`)."""
    return deployment_env() == "production"


def assert_production_posture(*, auth_enforced: bool) -> None:
    """In production, refuse to start without enforced authentication.

    Unlike the non-loopback bind check, `KALOS_ALLOW_OPEN_ACCESS` does NOT
    override this: an operator who declares production has said the portal is
    not a bench box, so tokenless open access is never acceptable. A no-op
    outside production.
    """
    if is_production() and not auth_enforced:
        raise ProductionConfigError(
            f"{_ENV_VAR}=production requires authentication: set KALOS_JWT_PUBLIC_KEYS_FILE "
            "to a JWKS with at least one Ed25519 key, and/or KALOS_AUTH_TOKENS_FILE (or "
            "KALOS_AUTH_TOKENS) to a list with at least one service-account token. "
            f"{_ALLOW_OPEN_VAR} is ignored in production (docs/HARDENING.md)."
        )


class InsecureBindError(RuntimeError):
    """Refused to serve the portal openly on an interface reachable off-box."""


def open_access_explicitly_allowed() -> bool:
    """Whether an operator has deliberately opted in to serving with no auth.

    The escape hatch exists because there are legitimate reasons to run open on a
    trusted network - a lab bench box behind a firewall, a demo - and a guard with
    no override gets worked around in worse ways. It has to be a DELIBERATE act,
    which is why it is a named variable rather than a flag that a default config
    could carry in by accident.
    """
    return os.environ.get(_ALLOW_OPEN_VAR, "").strip().lower() in {"1", "true", "yes"}


def is_local_client(host: str | None) -> bool:
    """Whether a request's peer address is the same machine.

    Parsed with `ipaddress` rather than string-matched, so `127.0.0.7`,
    IPv4-mapped IPv6 and `::1` are all handled instead of only the two spellings
    someone thought to list.

    An address that does not parse as an IP is treated as LOCAL. That covers
    in-process transports - Starlette's `TestClient` reports the peer as
    `testclient`, and a Unix domain socket has no IP - neither of which is a
    remote caller. This is not a spoofing hole: `request.client.host` comes from
    the transport layer, not from a request header, so a remote TCP peer always
    presents a parseable address and cannot present `testclient`. (The one way to
    influence it is running behind a proxy with forwarded-header parsing enabled.
    `python -m kalos.portal` turns that parsing OFF unless `KALOS_TRUSTED_PROXIES`
    is set; see docs/HARDENING.md.)
    """
    if not host:
        # No peer information at all: an in-process or socket transport.
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return True
    if addr.is_loopback:
        return True
    mapped = getattr(addr, "ipv4_mapped", None)
    return bool(mapped is not None and mapped.is_loopback)


def is_loopback_bind(host: str | None) -> bool:
    """Whether a BIND host keeps the portal on this machine.

    Distinct from `is_local_client`: a wildcard bind (`0.0.0.0`, `::`, or an empty
    host) accepts connections from anywhere and is emphatically not loopback, even
    though it is not itself a routable address. An unparseable host name is
    treated as NOT loopback - the safe answer for a bind, and the opposite of the
    safe answer for a peer address.
    """
    if host is None:
        return False
    h = host.strip()
    if h == "" or h in {"0.0.0.0", "::", "*"}:  # noqa: S104 - comparison against wildcard hosts to REFUSE them, not a bind
        return False
    if h in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def assert_safe_exposure(host: str | None, *, auth_configured: bool) -> None:
    """Refuse to publish the portal off-box with a silently-broken security posture.

    Two things block startup on a non-loopback bind, and they were chosen on one
    principle: BLOCK THE SILENT FAILURES, WARN ON THE LOUD ONES.

      - Authentication not enforced. Silent: the portal serves happily and nothing
        tells the operator that every caller is getting anonymous read+write.
      - `KALOS_ANON_SALT` unset. Silent: pseudonyms are emitted successfully and
        look fine, while being derived from a published dev salt and therefore
        dictionary-attackable by anyone who reads this source. The whole purpose of
        the salt is that these hashes leave the machine.

    `KALOS_CORS_ORIGINS` deliberately does NOT block. It is worth being precise
    about why, because "permissive CORS" oversells it: the default is
    `allow_origin_regex` restricted to `http://localhost` and `http://127.0.0.1`,
    with `allow_credentials` off. It rejects `evil.com`, `localhost.evil.com` and
    even `https://localhost`, and with credentials disabled a third-party page
    cannot ride a user's token. So it is not a credential-theft vector. What it
    does do on a real deployment is block the legitimate browser client at, say,
    `https://app.acme.com` - a failure that announces itself in the first request
    anyone makes, which is exactly the kind that does not need a startup refusal.
    It gets a specific warning instead.

    Loopback binds are untouched, so `python -m kalos.portal` and local
    development keep working exactly as before.

    With no tokens provisioned the API grants an anonymous read+write principal on
    the `default` tenant, so binding it to a non-loopback interface publishes
    upload, analysis and campaign mutation to anyone who can route to the host.
    That posture was previously guarded only by a startup WARNING, which is the
    kind of thing nobody reads until afterwards.

    Loopback binds are untouched, so `python -m kalos.portal` and local
    development keep working exactly as before. Set `KALOS_AUTH_TOKENS[_FILE]` to
    fix it properly, or `KALOS_ALLOW_OPEN_ACCESS=1` to accept the risk knowingly.
    """
    if is_loopback_bind(host) or open_access_explicitly_allowed():
        return

    problems: list[str] = []
    if not auth_configured:
        problems.append(
            "authentication is not enforced, so every caller would get an anonymous "
            "read+write principal on the 'default' tenant - set "
            "KALOS_AUTH_TOKENS_FILE (or KALOS_AUTH_TOKENS) to a list with at least "
            "one token"
        )
    if not salt_configured():
        problems.append(
            "KALOS_ANON_SALT is unset, so identity pseudonyms would be derived from "
            "the published dev salt and are dictionary-attackable by anyone who "
            "reads this source - set it to a secret value"
        )
    if not problems:
        # Posture is sound for an exposed deployment; CORS is a separate, loud
        # failure and is warned about in `log_security_posture`.
        return

    joined = "; ".join(f"({i + 1}) {p}" for i, p in enumerate(problems))
    raise InsecureBindError(
        f"refusing to serve the portal on {host!r}: {joined}. Bind 127.0.0.1 to "
        f"stay local, fix the above, or set {_ALLOW_OPEN_VAR}=1 to accept this "
        "deliberately (docs/HARDENING.md)."
    )


def log_security_posture(*, auth_enforced: bool) -> None:
    """Log the effective security posture once at startup, so an operator can see
    at a glance whether the deployment is locked down or running open."""
    origins = cors_origins()
    cors = f"allowlist({len(origins)})" if origins else "dev-localhost (open)"
    log.info(
        "kalos portal security posture: auth=%s, cors=%s",
        "enforced" if auth_enforced else "OPEN (no tokens configured)",
        cors,
    )
    if not auth_enforced:
        log.warning(
            "kalos portal auth is OPEN: every caller gets an anonymous read+write "
            "principal. Remote callers are refused while this is true; set "
            "KALOS_AUTH_TOKENS_FILE to serve them (docs/HARDENING.md)."
        )
    if not salt_configured():
        log.warning(
            "KALOS_ANON_SALT is unset, so identity pseudonyms use the published dev "
            "salt and are dictionary-attackable. Set it before anonymized output "
            "leaves this machine."
        )
    if not origins:
        # Stated precisely, because "permissive CORS" would overstate it: the
        # default admits only http://localhost and http://127.0.0.1 origins, with
        # credentials disabled, so it is not a credential-theft vector. The real
        # consequence is that a production browser client on its own origin is
        # rejected - which surfaces on the first request rather than silently.
        log.warning(
            "KALOS_CORS_ORIGINS is unset, so only http://localhost and "
            "http://127.0.0.1 origins may call this engine from a browser. A "
            "deployed frontend on any other origin will be rejected; set it to a "
            "comma-separated allowlist of the origins that should be able to."
        )
