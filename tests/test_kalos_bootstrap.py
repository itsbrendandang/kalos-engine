from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HELPER = ROOT / "scripts" / "kalos-bootstrap.cjs"


def bootstrap(directory, effective="", *, success=True):
    if shutil.which("node") is None:
        pytest.skip("Node is required to exercise the bootstrap helper")
    result = subprocess.run(
        ["node", str(HELPER), str(directory)], input=effective,
        capture_output=True, text=True, timeout=15,
    )
    assert (result.returncode == 0) == success, result.stderr
    return result


def read_env(directory):
    return dict(line.split("=", 1) for line in (directory / ".env").read_text().splitlines() if "=" in line)


def unquote(values, name):
    return values[name].strip("'")


def test_fresh_bootstrap_and_second_run_are_idempotent(tmp_path):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path)
    values = read_env(tmp_path)
    token = unquote(values, "KALOS_ENGINE_TOKEN")
    records = json.loads(unquote(values, "KALOS_AUTH_TOKENS"))
    assert records[0]["token_sha256"] == hashlib.sha256(token.encode()).hexdigest()
    assert records[0]["service_account"] is True
    assert unquote(values, "KALOS_TORCH_THREADS") == "0"
    assert unquote(values, "AUTH_TRUSTED_PROXIES") == "none"
    assert unquote(values, "AUTH_ACCEPT_NO_PROXY") == "1"
    for key in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"):
        assert unquote(values, key) == "google-sign-in-not-configured"
        assert not re.search(r"change[-_ ]?me|replace[-_ ]?me|placeholder|^<.*>$|^x+$|your[-_]", unquote(values, key), re.I)
    assert len(unquote(values, "BETTER_AUTH_SECRET")) >= 32
    assert json.loads((tmp_path / "web-config/tenants.json").read_text()) == {}
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    bootstrap(tmp_path)
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}


def test_legacy_env_appends_missing_keys_without_changing_existing_bytes(tmp_path):
    original = "# old environment\nBETTER_AUTH_SECRET=existing-secret\nGOOGLE_CLIENT_ID=existing-client\nKALOS_ENGINE_TOKEN=existing-token"
    (tmp_path / ".env").write_text(original)
    bootstrap(tmp_path, "BETTER_AUTH_SECRET=existing-secret\nKALOS_ENGINE_TOKEN=existing-token\n")
    assert (tmp_path / ".env").read_text().startswith(original + "\n")
    values = read_env(tmp_path)
    assert values["BETTER_AUTH_SECRET"] == "existing-secret"
    assert values["GOOGLE_CLIENT_ID"] == "existing-client"
    records = json.loads(unquote(values, "KALOS_AUTH_TOKENS"))
    assert records[0]["token_sha256"] == hashlib.sha256(b"existing-token").hexdigest()
    assert (tmp_path / "secrets/engine-jwt-ed25519.pem").is_file()
    assert unquote(values, "KALOS_ENGINE_JWT_KID")


@pytest.mark.parametrize("blank", ["", "''", '\"\"', "   ", "'  '", '\"\" # optional', " # not configured", '\"\"\r'])
def test_blank_google_credentials_get_labelled_inert_values(tmp_path, blank):
    (tmp_path / ".env").write_text(f"GOOGLE_CLIENT_ID={blank}\nGOOGLE_CLIENT_SECRET={blank}\n")
    bootstrap(tmp_path)
    values = read_env(tmp_path)
    for key in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"):
        assert unquote(values, key) == "google-sign-in-not-configured"
    assert "# Inert local value: Google sign-in is not configured." in (tmp_path / ".env").read_text()
    before = (tmp_path / ".env").read_bytes()
    bootstrap(tmp_path)
    assert (tmp_path / ".env").read_bytes() == before


def test_real_google_credentials_are_preserved_when_other_entries_are_missing(tmp_path):
    original = "GOOGLE_CLIENT_ID='integration-client.apps.googleusercontent.com'\nGOOGLE_CLIENT_SECRET='integration-client-secret'\n"
    (tmp_path / ".env").write_text(original)
    bootstrap(tmp_path)
    assert (tmp_path / ".env").read_text().startswith(original)
    assert "google-sign-in-not-configured" not in (tmp_path / ".env").read_text()


def test_deleted_env_preserves_signing_identity_and_tenant_map(tmp_path):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path)
    tenant_map = tmp_path / "web-config/tenants.json"
    tenant_map.write_text('{"org-123":"acme"}\n')
    paths = [p for p in tmp_path.rglob("*") if p.is_file() and p.name != ".env"]
    before = {p: p.read_bytes() for p in paths}
    (tmp_path / ".env").write_text("")
    bootstrap(tmp_path)
    assert before == {p: p.read_bytes() for p in paths}
    assert unquote(read_env(tmp_path), "KALOS_ENGINE_JWT_KID") == (tmp_path / "secrets/engine-kid").read_text().strip()


@pytest.mark.parametrize("port", ["", "3001"])
def test_generated_local_origins_follow_configured_web_port(tmp_path, port):
    (tmp_path / ".env").write_text(f"KALOS_WEB_PORT={port}\n")
    bootstrap(tmp_path, f"KALOS_WEB_PORT={port}\n")
    values = read_env(tmp_path)
    for key in ("BETTER_AUTH_URL", "KALOS_PUBLIC_URL", "KALOS_CORS_ORIGINS"):
        assert unquote(values, key) == f"http://localhost:{port or '3000'}"


def test_configured_origins_are_not_replaced_by_web_port_default(tmp_path):
    original = "BETTER_AUTH_URL='https://signin.example.com'\nKALOS_PUBLIC_URL='https://app.example.com'\nKALOS_CORS_ORIGINS='https://app.example.com'\n"
    (tmp_path / ".env").write_text(original)
    bootstrap(tmp_path, "KALOS_WEB_PORT=3001\n")
    assert (tmp_path / ".env").read_text().startswith(original)


@pytest.mark.parametrize("port", ["", "3000"])
def test_generated_origins_follow_port_changes_on_subsequent_runs(tmp_path, port):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path, "KALOS_WEB_PORT=3001\n")
    bootstrap(tmp_path, f"KALOS_WEB_PORT={port}\n")
    values = read_env(tmp_path)
    for key in ("BETTER_AUTH_URL", "KALOS_PUBLIC_URL", "KALOS_CORS_ORIGINS"):
        assert unquote(values, key) == "http://localhost:3000"
    before = (tmp_path / ".env").read_bytes()
    bootstrap(tmp_path, f"KALOS_WEB_PORT={port}\n")
    assert (tmp_path / ".env").read_bytes() == before


@pytest.mark.parametrize("origin", ["https://localhost:3001", "http://localhost:3001/custom", "http://127.0.0.1:3001", "http://app.example.com:3001"])
def test_custom_origin_shapes_are_not_rewritten(tmp_path, origin):
    original = f"BETTER_AUTH_URL='{origin}'\nKALOS_PUBLIC_URL='{origin}'\nKALOS_CORS_ORIGINS='{origin}'\n"
    (tmp_path / ".env").write_text(original)
    bootstrap(tmp_path, "KALOS_WEB_PORT=3000\n")
    assert (tmp_path / ".env").read_text().startswith(original)


@pytest.mark.parametrize("damage", ["foreign-key", "wrong-kid", "invalid-json"])
def test_repairs_jwks_from_private_key_and_kid(tmp_path, damage):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path)
    jwks = tmp_path / "engine-config/engine-jwks.json"
    expected = jwks.read_bytes()
    if damage == "invalid-json":
        jwks.write_text("not json")
    else:
        foreign = json.loads(expected)
        foreign["keys"][0]["x" if damage == "foreign-key" else "kid"] = "foreign"
        jwks.write_text(json.dumps(foreign))
    bootstrap(tmp_path)
    assert jwks.read_bytes() == expected
    assert "d" not in json.loads(expected)["keys"][0]


def test_refuses_lost_private_key_without_silently_replacing_identity(tmp_path):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path)
    (tmp_path / "secrets/engine-jwt-ed25519.pem").unlink()
    result = bootstrap(tmp_path, success=False)
    assert "Private key missing but JWKS exists" in result.stderr
    assert not (tmp_path / "secrets/engine-jwt-ed25519.pem").exists()


def test_matching_jwks_preserved_regardless_of_property_order_and_formatting(tmp_path):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path)
    jwks = tmp_path / "engine-config/engine-jwks.json"
    formatted = json.dumps(json.loads(jwks.read_text()), sort_keys=True, indent=2)
    jwks.write_text(formatted)
    bootstrap(tmp_path)
    assert jwks.read_text() == formatted


def test_refuses_conflicting_configured_kid(tmp_path):
    (tmp_path / ".env").touch()
    bootstrap(tmp_path)
    result = bootstrap(tmp_path, "KALOS_ENGINE_JWT_KID=another\n", success=False)
    assert "Configured KID differs" in result.stderr


def test_existing_static_credentials_are_not_given_an_unrelated_plaintext_token(tmp_path):
    (tmp_path / ".env").write_text("KALOS_AUTH_TOKENS=[]\n")
    bootstrap(tmp_path)
    values = read_env(tmp_path)
    assert values["KALOS_AUTH_TOKENS"] == "[]"
    assert "KALOS_ENGINE_TOKEN" not in values


@pytest.mark.parametrize("version,expected", [("2.27.1", 1), ("1.29.2", 1), ("unknown", 1), ("v2.27.2", 79), ("5.6.1", 79)])
def test_script_compose_minimum_version(tmp_path, version, expected):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nif [ "$1 $2" = "compose version" ]; then echo "$TEST_VERSION"; exit 0; fi\nexit 79\n')
    docker.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/kalos-up.sh")], capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "TEST_VERSION": version}, timeout=10,
    )
    assert result.returncode == expected, result.stderr
    if expected == 1:
        assert "Docker Compose 2.27.2 or newer is required" in result.stderr
