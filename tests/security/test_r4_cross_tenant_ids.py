"""Can tenant B read or change tenant A's objects by sending A's REAL ids?

Tenant A (`acme`) builds one of every stored object through the real routes: a
campaign, its setup, stages, a gate decision, a clone and a titer row, two runs
(one measured), an SOP draft, a CMC package bundle, a queued analysis job, and
the analysis snapshot the seeded analysis published. (The analysis itself is
seeded with `store.seed`, as the sibling tenant tests do: an upload would run a
model fit, which proves nothing more about tenancy and costs seconds.)

Tenant B (`globex`) holds a valid static-token principal with every scope and
its own campaign. With A's real ids, B then tries every id-taking route: read,
list, update, archive (there is no DELETE route), export and start work.

Each attempt must answer exactly what the same request with a made-up id of the
same shape answers (same status, same content type, same body once the id is
masked), carry nothing of A's, and leave A's stored rows and files
byte-identical. A second matrix puts A's child ids (run, snapshot, CMC bundle)
under B's OWN campaign, so the campaign check passes and only the child lookup
stands between B and A's data. B's list routes are checked for A's ids and names.

What this adds to tests/test_cross_tenant_isolation*.py and the per-feature
tenant tests: real (not zero or made-up) child ids for snapshots, run history,
CMC bundles and jobs; child ids under the attacker's own campaign; the
harmonize, search, setup-suggestions, review and audit-verify routes; and a
whole-tenant byte-identity check (every tenant table row and every stored file)
after every attempt, where the older tests compare selected views.

In-process only (FastAPI TestClient); no network, no model fit, no paid call.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from kalos_assist.llm import get_chat_model

from kalos.api import app as portal_module
from kalos.api.app import app
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign import CampaignStore, get_campaign_store
from kalos.storage.migrate import TENANT_TABLES

A_TENANT, B_TENANT = "acme", "globex"
A_MARK = "acme-private-marker"
B_MARK = "globex-own-marker"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


TOKENS = [
    {"token_sha256": _sha("r4-a-admin"), "subject": "alice@acme", "tenant": A_TENANT,
     "scopes": ["read", "write", "admin"]},
    {"token_sha256": _sha("r4-b-admin"), "subject": "gina@globex", "tenant": B_TENANT,
     "scopes": ["read", "write", "admin"]},
]
A_AUTH = {"Authorization": "Bearer r4-a-admin"}
B_AUTH = {"Authorization": "Bearer r4-b-admin"}


def _sheet(seed: int, n: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    methanol = rng.uniform(0, 4, n)
    ph = rng.uniform(5, 7, n)
    titer = 1.5 * methanol - 0.8 * (ph - 6) ** 2 + rng.normal(0, 0.1, n)
    return pd.DataFrame({"Methanol": methanol.round(3), "pH": ph.round(2),
                         "lipase_titer": titer.round(3)})


def _csv(seed: int) -> str:
    return _sheet(seed).to_csv(index=False)


def _recipe(m: float, ph: float) -> dict[str, Any]:
    return {"recipe": {"Methanol": m, "pH": ph}, "pred": 1.0, "std": 0.1,
            "mode": "explore", "reason": "seed"}


class _SilentModel:
    """Stands in for the chat model; no route below should reach it with A's data."""

    provider = "fake"
    model = "r4-isolation"
    local = True

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return ""


@dataclass
class Tenant:
    cid: str = ""            # main campaign (seeded, setup, stages, gate, clone, runs, bundle)
    job_cid: str = ""        # campaign holding the queued analysis job
    runs: list[str] = field(default_factory=list)  # [measured, awaiting]
    draft: str = ""
    bundle: str = ""
    job: str = ""
    snapshot: int = 0


@dataclass
class World:
    client: TestClient
    store: CampaignStore
    state_dir: Path
    model: _SilentModel
    a: Tenant
    b: Tenant
    a_files: frozenset[str]
    packet_spec: str = ""  # a HarmonizeSpec B drafted offline for the intruder packet

    def call(self, method: str, path: str, auth: dict[str, str], **kw: Any):
        return self.client.request(method, path, headers=auth, **kw)

    def a_secrets(self) -> list[str]:
        """Strings that identify A's objects; none may reach B."""
        a = self.a
        return [A_MARK, "alice@acme", a.cid, a.job_cid, *a.runs, a.draft, a.bundle, a.job]


def _ok(r, *codes: int) -> dict[str, Any]:
    assert r.status_code in codes, (r.request.method, r.request.url.path, r.status_code, r.text)
    return r.json()


def _build(w: World, who: Tenant, auth: dict[str, str], tenant: str, mark: str, seed: int) -> None:
    """Create one of every stored object for `tenant` through the real routes."""
    who.cid = _ok(w.call("POST", "/api/campaigns", auth, json={"name": mark}), 201)["id"]
    w.store.seed(_sheet(seed), "lipase_titer", ["Methanol", "pH"], tenant=tenant,
                 campaign_id=who.cid, dataset=f"{mark}.csv",
                 analysis={"target": "lipase_titer", "features": ["Methanol", "pH"],
                           "proposals": [_recipe(1.5, 6.0)], "marker": mark})
    c = f"/api/campaigns/{who.cid}"
    _ok(w.call("PUT", f"{c}/setup", auth, json={"goal": "maximize", "target_unit": "g/L"}), 200)
    _ok(w.call("PUT", f"{c}/stages", auth,
               json={"stages": [{"key": "S1", "label": f"{mark} stage"}], "current_stage": "S1"}), 200)
    _ok(w.call("PUT", f"{c}/gates/S1", auth, json={"decision": "go", "note": mark}), 200)
    _ok(w.call("PUT", f"{c}/clones/CHO-A12", auth, json={"status": "lead", "host": mark}), 200)
    _ok(w.call("POST", f"{c}/clones/CHO-A12/titer-history", auth,
               json={"basis": "harvest_titer", "value": 1.0, "unit": "g/L", "source_note": mark}), 200)
    started = _ok(w.call("POST", f"{c}/runs", auth,
                         json={"recipes": [_recipe(1.5, 6.0), _recipe(2.5, 6.4)]}), 200)["started"]
    who.runs = [run["id"] for run in started]
    _ok(w.call("POST", f"{c}/runs/{who.runs[0]}/result", auth, json={"value": 1.25}), 200)
    who.draft = _ok(w.call("POST", "/api/assist/sop/draft", auth,
                           json={"campaign_id": who.cid, "source": {"round": 0},
                                 "template": "batch_recipe", "title": mark}), 201)["draft_id"]
    who.bundle = _ok(w.call("POST", f"{c}/export/cmc-package", auth, json={}), 200)["bundle_id"]
    items = _ok(w.call("GET", f"{c}/analyses", auth), 200)["items"]
    who.snapshot = int(items[0]["id"])
    who.job_cid = _ok(w.call("POST", "/api/campaigns", auth, json={"name": f"{mark}-job"}), 201)["id"]
    who.job = _ok(w.call("POST", f"/api/campaigns/{who.job_cid}/jobs", auth,
                         files={"file": (f"{mark}.csv", _csv(seed), "text/csv")},
                         data={"target": "lipase_titer"}), 202)["job"]["id"]


def _files(root: Path) -> dict[str, str]:
    """sha256 of every stored file except the live SQLite files (compared by rows)."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.startswith("portal.db"):
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _a_rows(store: CampaignStore) -> dict[str, list[tuple]]:
    rows: dict[str, list[tuple]] = {}
    with store._txn(write=False) as conn:
        for table in TENANT_TABLES:
            got = conn.execute(f"SELECT * FROM {table} WHERE tenant = ?", (A_TENANT,)).fetchall()  # noqa: S608 - table names are module constants
            rows[table] = sorted((tuple(r) for r in got), key=repr)
    return rows


def a_fingerprint(w: World) -> tuple[dict[str, list[tuple]], dict[str, str]]:
    """Every row of every tenant table for A, and every file A's setup wrote (by
    content), plus any NEW file under A's tenant prefixes (which must not exist)."""
    now = _files(w.state_dir)
    hex_a = A_TENANT.encode().hex()
    a_prefixed = {k: v for k, v in now.items()
                  if k in w.a_files or f"/{A_TENANT}/" in f"/{k}" or f"t-{hex_a}" in k}
    return _a_rows(w.store), a_prefixed


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Iterator[World]:
    state = tmp_path_factory.mktemp("r4-state")
    with pytest.MonkeyPatch.context() as mp:
        for name in ("KALOS_AUTH_TOKENS_FILE", "KALOS_JWT_PUBLIC_KEYS_FILE", "KALOS_ENV"):
            mp.delenv(name, raising=False)
        mp.setenv("KALOS_AUTH_TOKENS", json.dumps(TOKENS))
        mp.setenv("KALOS_STATE_DIR", str(state))
        mp.setenv("KALOS_BLOB_STORE", "local")
        mp.setenv("KALOS_JOBS_ENABLED", "1")       # jobs are queued; no worker runs them
        mp.setenv("KALOS_ASSIST_EMBED", "0")
        mp.setenv("KALOS_LLM_PROVIDER", "ollama")  # assistant routes on; the model is the fake below
        mp.setenv("KALOS_ASSIST_ASK_PER_MINUTE", "0")  # no 429 between a foreign and a missing call
        mp.setenv("KALOS_NO_PAID_CALLS", "1")
        store = CampaignStore(state)
        mp.setattr(portal_module, "_STATE_DIR", state)
        mp.setattr(portal_module, "_LATEST_DIR", state / "latest")
        mp.setattr(campaign_module, "_STORE", store)
        model = _SilentModel()
        app.dependency_overrides[get_campaign_store] = lambda: store
        app.dependency_overrides[get_chat_model] = lambda: model
        w = World(TestClient(app), store, state, model, Tenant(), Tenant(), frozenset())
        try:
            _build(w, w.a, A_AUTH, A_TENANT, A_MARK, seed=1)
            w.a_files = frozenset(_files(state))
            _build(w, w.b, B_AUTH, B_TENANT, B_MARK, seed=2)
            drafted = _ok(w.call("POST", "/api/harmonize/draft", B_AUTH, **_packet({"mode": "offline"})({})), 200)
            w.packet_spec = json.dumps(drafted["spec"])
            yield w
        finally:
            app.dependency_overrides.pop(get_chat_model, None)
            app.dependency_overrides.pop(get_campaign_store, None)
            w.client.close()
            store.close()


# --- ids --------------------------------------------------------------------- #

def _made_up(w: World) -> dict[str, Any]:
    """Ids of the same shape as A's that exist nowhere."""
    hx = lambda: uuid.uuid4().hex  # noqa: E731
    return {"cid": f"cmp_{hx()}", "job_cid": f"cmp_{hx()}", "rid": hx(), "rid_measured": hx(),
            "did": f"sop_{hx()}", "bid": f"cmc_{hx()}", "jid": f"job_{hx()}", "sid": 2_000_000_000,
            "spec": w.packet_spec}


def _real_a(w: World) -> dict[str, Any]:
    a = w.a
    return {"cid": a.cid, "job_cid": a.job_cid, "rid": a.runs[1], "rid_measured": a.runs[0],
            "did": a.draft, "bid": a.bundle, "jid": a.job, "sid": a.snapshot, "spec": w.packet_spec}


def _mask(text: str, ids: dict[str, Any]) -> str:
    values = (str(v) for k, v in ids.items() if k != "spec")
    for value in sorted(values, key=len, reverse=True):
        if len(value) >= 8:  # the integer snapshot id is masked by the route, not here
            text = text.replace(value, "<ID>")
    return text


# --- the matrix: (id, method, path, request kwargs builder) ------------------- #
# Paths use {cid} {job_cid} {rid} {rid_measured} {did} {bid} {jid} {sid} {bcid}.

Req = Callable[[dict[str, Any]], dict[str, Any]]


def _json(body: dict[str, Any]) -> Req:
    def build(ids: dict[str, Any]) -> dict[str, Any]:
        return {"json": json.loads(json.dumps(body).replace("{cid}", ids["cid"]))}
    return build


def _none(_ids: dict[str, Any]) -> dict[str, Any]:
    return {}


def _upload(_ids: dict[str, Any]) -> dict[str, Any]:
    return {"files": {"file": ("intruder.csv", _csv(3), "text/csv")},
            "data": {"target": "lipase_titer", "replace": "true"}}


def _packet(extra: dict[str, str]) -> Req:
    def build(ids: dict[str, Any]) -> dict[str, Any]:
        data = {k: v.replace("{cid}", ids.get("cid", "")).replace("{spec}", ids.get("spec", ""))
                for k, v in extra.items()}
        return {"files": [("files", ("intruder.csv", _csv(3), "text/csv"))], "data": data}
    return build


FOREIGN: list[tuple[str, str, str, Req]] = [
    # campaign object: read, update, archive ("delete"), start work, export
    ("campaign-get", "GET", "/api/campaigns/{cid}", _none),
    ("campaign-rename", "PATCH", "/api/campaigns/{cid}", _json({"name": "intruder"})),
    ("campaign-archive", "PATCH", "/api/campaigns/{cid}", _json({"archived": True})),
    ("campaign-analysis", "GET", "/api/campaigns/{cid}/analysis", _none),
    ("campaign-upload", "POST", "/api/campaigns/{cid}/upload", _upload),
    ("campaign-harmonize", "POST", "/api/campaigns/{cid}/harmonize", _packet({"spec_json": "{spec}"})),
    ("campaign-start-runs", "POST", "/api/campaigns/{cid}/runs", _json({"recipes": [_recipe(1.0, 6.0)]})),
    ("campaign-reanalyze", "POST", "/api/campaigns/{cid}/reanalyze", _none),
    ("campaign-reanalyze-job", "POST", "/api/campaigns/{cid}/reanalyze/jobs", _none),
    ("campaign-submit-job", "POST", "/api/campaigns/{job_cid}/jobs", _upload),
    ("campaign-list-jobs", "GET", "/api/campaigns/{job_cid}/jobs", _none),
    # runs
    ("run-result-awaiting", "POST", "/api/campaigns/{cid}/runs/{rid}/result", _json({"value": 999.0})),
    ("run-result-correct-measured", "POST", "/api/campaigns/{cid}/runs/{rid_measured}/result",
     _json({"value": 999.0, "reason": "intruder"})),
    ("run-history", "GET", "/api/campaigns/{cid}/runs/{rid_measured}/history", _none),
    ("legacy-result-body-id", "POST", "/api/campaign/result",
     lambda ids: {"json": {"id": ids["rid"], "value": 999.0}}),
    # analyses and track record
    ("analyses-list", "GET", "/api/campaigns/{cid}/analyses", _none),
    ("analyses-snapshot", "GET", "/api/campaigns/{cid}/analyses/{sid}", _none),
    ("track-record", "GET", "/api/campaigns/{cid}/track-record", _none),
    ("track-record-runs", "GET", "/api/campaigns/{cid}/track-record/runs", _none),
    ("results-history", "GET", "/api/campaigns/{cid}/results/history", _none),
    # setup, stages, gates
    ("setup-get", "GET", "/api/campaigns/{cid}/setup", _none),
    ("setup-put", "PUT", "/api/campaigns/{cid}/setup", _json({"goal": "minimize", "target_unit": "mg/L"})),
    ("stages-get", "GET", "/api/campaigns/{cid}/stages", _none),
    ("stages-put", "PUT", "/api/campaigns/{cid}/stages",
     _json({"stages": [{"key": "S9", "label": "intruder"}], "current_stage": "S9"})),
    ("gates-get", "GET", "/api/campaigns/{cid}/gates", _none),
    ("gate-put", "PUT", "/api/campaigns/{cid}/gates/S1", _json({"decision": "no_go", "note": "intruder"})),
    ("gate-history", "GET", "/api/campaigns/{cid}/gates/S1/history", _none),
    # clones
    ("clones-list", "GET", "/api/campaigns/{cid}/clones", _none),
    ("clones-summary", "GET", "/api/campaigns/{cid}/clones/summary", _none),
    ("clone-put", "PUT", "/api/campaigns/{cid}/clones/CHO-A12", _json({"status": "retired"})),
    ("clone-titer-add", "POST", "/api/campaigns/{cid}/clones/CHO-A12/titer-history",
     _json({"basis": "harvest_titer", "value": 99.0, "unit": "g/L"})),
    ("clone-titer-list", "GET", "/api/campaigns/{cid}/clones/CHO-A12/titer-history", _none),
    # exports
    ("export-rows-json", "GET", "/api/campaigns/{cid}/export/rows", _none),
    ("export-rows-csv", "GET", "/api/campaigns/{cid}/export/rows?format=csv", _none),
    ("operating-ranges-get", "GET", "/api/campaigns/{cid}/operating-ranges?threshold=1&probability=0.9", _none),
    ("operating-ranges-post", "POST", "/api/campaigns/{cid}/operating-ranges", _json({"threshold": 1.0})),
    ("cmc-package-create", "POST", "/api/campaigns/{cid}/export/cmc-package", _json({})),
    ("cmc-package-download-zip", "GET", "/api/campaigns/{cid}/export/cmc-package/{bid}", _none),
    ("cmc-package-download-json", "GET", "/api/campaigns/{cid}/export/cmc-package/{bid}?format=json", _none),
    ("audit-verify", "GET", "/api/audit/verify?campaign_id={cid}", _none),
    # jobs (top-level ids)
    ("job-get", "GET", "/api/jobs/{jid}", _none),
    ("job-cancel", "POST", "/api/jobs/{jid}/cancel", _none),
    # assistant package (packages/kalos-assist)
    ("assist-next", "GET", "/api/assist/next?campaign_id={cid}", _none),
    ("assist-ask", "POST", "/api/assist/ask", _json({"question": "lipase titer", "campaign_id": "{cid}"})),
    ("assist-review", "POST", "/api/assist/review", _json({"question": "review", "campaign_id": "{cid}"})),
    ("assist-search", "GET", "/api/campaigns/{cid}/search?q=lipase", _none),
    ("assist-setup-suggestions", "POST", "/api/campaigns/{cid}/setup/suggestions", _json({})),
    ("sop-draft-for-foreign-campaign", "POST", "/api/assist/sop/draft",
     _json({"campaign_id": "{cid}", "source": {"round": 0}, "template": "batch_recipe"})),
    ("sop-get", "GET", "/api/assist/sop/{did}", _none),
    ("sop-export-md", "GET", "/api/assist/sop/{did}/export?format=md", _none),
    ("sop-export-docx", "GET", "/api/assist/sop/{did}/export?format=docx", _none),
    ("sop-revise", "POST", "/api/assist/sop/{did}/revise", _json({"instruction": "replace all text"})),
    ("sop-fill", "POST", "/api/assist/sop/{did}/fill", _json({"values": {"safety_notes": "intruder"}})),
    # packet harmonize: campaign_id is only an audit label; a foreign one must be dropped
    ("harmonize-draft-campaign-label", "POST", "/api/harmonize/draft",
     _packet({"mode": "offline", "campaign_id": "{cid}"})),
    ("harmonize-apply-campaign-label", "POST", "/api/harmonize/apply",
     _packet({"spec_json": "{spec}", "campaign_id": "{cid}"})),
]

# Routes that answer B normally because the id is only a label (B's own upload
# is previewed). They must still answer exactly as for a made-up id, with
# nothing of A's in the reply and nothing written to A.
_LABEL_ONLY = {"harmonize-draft-campaign-label", "harmonize-apply-campaign-label"}

# What a refusal may say. `invalid_request` is the legacy `/api/campaign/result`
# answer for a run id the caller's default campaign does not hold (400, the id
# echoed back), the same for a foreign and a made-up id.
_REFUSAL_CODES = ("not_found", "job_not_found", "draft_not_found", "run_not_found",
                  "snapshot_not_found", "bundle_not_found", "invalid_request")


def _path(template: str, ids: dict[str, Any], bcid: str = "") -> str:
    return template.format(bcid=bcid, **ids)


def _assert_nothing_of_a(r, w: World, sent: dict[str, Any] | None = None) -> None:
    """No id, name or subject of A's in the reply. `sent`: the ids B itself put
    in the request; a route may echo those back (the legacy result route does),
    which `_same_answer` has already shown is exactly what a made-up id gets."""
    text = _mask(r.content.decode("utf-8", errors="replace"), sent or {})
    for secret in w.a_secrets():
        assert secret not in text, (r.request.url.path, secret)
    assert "acme" not in text.lower(), (r.request.url.path, text[:400])


def _same_answer(foreign, missing, real: dict[str, Any], fake: dict[str, Any]) -> None:
    assert foreign.status_code == missing.status_code, (foreign.status_code, missing.status_code,
                                                       foreign.text[:300], missing.text[:300])
    assert foreign.headers.get("content-type") == missing.headers.get("content-type")
    f_body = _mask(foreign.content.decode("utf-8", errors="replace"), real)
    m_body = _mask(missing.content.decode("utf-8", errors="replace"), fake)
    if foreign.headers.get("content-type", "").startswith("application/json"):
        f_json, m_json = json.loads(f_body), json.loads(m_body)
        for volatile in ("created_at", "updated_at", "request_id"):
            f_json.pop(volatile, None) if isinstance(f_json, dict) else None
            m_json.pop(volatile, None) if isinstance(m_json, dict) else None
        assert f_json == m_json
    else:
        assert f_body == m_body


@pytest.mark.parametrize("name,method,template,req", FOREIGN, ids=[f[0] for f in FOREIGN])
def test_b_with_a_real_id_gets_the_missing_answer_and_a_is_untouched(world, name, method, template, req):
    w = world
    real, fake = _real_a(w), _made_up(w)
    before = a_fingerprint(w)
    foreign = w.call(method, _path(template, real), B_AUTH, **req(real))
    missing = w.call(method, _path(template, fake), B_AUTH, **req(fake))
    _same_answer(foreign, missing, real, fake)
    if name in _LABEL_ONLY:
        assert foreign.status_code == 200, foreign.text  # B's own packet, previewed
    else:
        assert 400 <= foreign.status_code < 500 and foreign.status_code != 403, foreign.text
        assert foreign.json().get("code") in _REFUSAL_CODES, foreign.text
    _assert_nothing_of_a(foreign, w, real)
    assert a_fingerprint(w) == before, f"{name}: B's request changed tenant A's stored data"
    assert all(A_MARK not in p for p in w.model.prompts)


# --- A's child ids under B's OWN campaign ------------------------------------- #

NESTED: list[tuple[str, str, str, Req]] = [
    ("own-campaign-a-run-result", "POST", "/api/campaigns/{bcid}/runs/{rid}/result", _json({"value": 999.0})),
    ("own-campaign-a-measured-run-correct", "POST", "/api/campaigns/{bcid}/runs/{rid_measured}/result",
     _json({"value": 999.0, "reason": "intruder"})),
    ("own-campaign-a-run-history", "GET", "/api/campaigns/{bcid}/runs/{rid_measured}/history", _none),
    ("own-campaign-a-snapshot", "GET", "/api/campaigns/{bcid}/analyses/{sid}", _none),
    ("own-campaign-a-bundle-zip", "GET", "/api/campaigns/{bcid}/export/cmc-package/{bid}", _none),
    ("own-campaign-a-bundle-json", "GET", "/api/campaigns/{bcid}/export/cmc-package/{bid}?format=json", _none),
    ("legacy-default-campaign-a-run", "POST", "/api/campaign/result",
     lambda ids: {"json": {"id": ids["rid"], "value": 999.0}}),
]


@pytest.mark.parametrize("name,method,template,req", NESTED, ids=[n[0] for n in NESTED])
def test_a_child_id_under_b_own_campaign_is_not_found(world, name, method, template, req):
    w = world
    real, fake = _real_a(w), _made_up(w)
    before = a_fingerprint(w)
    foreign = w.call(method, _path(template, real, w.b.cid), B_AUTH, **req(real))
    missing = w.call(method, _path(template, fake, w.b.cid), B_AUTH, **req(fake))
    _same_answer(foreign, missing, real, fake)
    assert foreign.status_code in (400, 404), foreign.text  # legacy result: 400 unknown run
    assert foreign.json().get("code") in _REFUSAL_CODES, foreign.text
    _assert_nothing_of_a(foreign, w, real)
    assert a_fingerprint(w) == before, f"{name}: B's request changed tenant A's stored data"


def test_the_snapshot_id_b_sends_is_really_a_snapshot_of_a(world):
    """Guards the nested matrix: snapshot ids are table-wide integers, so A's id
    is a live row that B's own campaign does NOT own, and A can read it."""
    w = world
    assert w.a.snapshot != w.b.snapshot
    r = w.call("GET", f"/api/campaigns/{w.a.cid}/analyses/{w.a.snapshot}", A_AUTH)
    assert r.status_code == 200 and A_MARK in r.text
    r = w.call("GET", f"/api/campaigns/{w.a.cid}/export/cmc-package/{w.a.bundle}", A_AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"


# --- B's lists never carry A's objects --------------------------------------- #

LISTS: list[tuple[str, str | None]] = [
    ("/api/campaigns?include_archived=true", "{bcid}"),
    ("/api/campaigns?summary=true&include_archived=true", "{bcid}"),
    ("/api/campaign", None),
    ("/api/latest", None),
    ("/api/assist/sop", "{bdid}"),
    ("/api/campaigns/{bjob_cid}/jobs", "{bjid}"),
    ('/api/campaigns/{bcid}/analyses', '"id":{bsid}'),
    ("/api/campaigns/{bcid}/track-record", None),
    ("/api/campaigns/{bcid}/track-record/runs", "{brid}"),
    ("/api/campaigns/{bcid}/results/history", "{brid}"),
    ("/api/campaigns/{bcid}/clones", "CHO-A12"),
    ("/api/campaigns/{bcid}/clones/CHO-A12/titer-history", B_MARK),
    ("/api/campaigns/{bcid}/gates/S1/history", B_MARK),
    ("/api/campaigns/{bcid}/stages", B_MARK),
    ("/api/campaigns/{bcid}/search?q=lipase", "{bcid}"),
    ("/api/audit/verify", None),
    ("/api/assist/index/status", None),
]


@pytest.mark.parametrize("template,own", LISTS, ids=[t[0] for t in LISTS])
def test_b_lists_carry_nothing_of_a(world, template, own):
    w = world
    ids = {"bcid": w.b.cid, "bdid": w.b.draft, "bjob_cid": w.b.job_cid, "bjid": w.b.job,
           "bsid": w.b.snapshot, "brid": w.b.runs[0]}
    before = a_fingerprint(w)
    r = w.call("GET", template.format(**ids), B_AUTH)
    assert r.status_code == 200, r.text
    _assert_nothing_of_a(r, w)
    if own is not None:  # the list is not trivially empty: B's own object is there
        assert own.format(**ids) in r.text
    assert a_fingerprint(w) == before


def test_a_still_sees_all_its_objects_after_the_attacks(world):
    """A sanity anchor: A's own reads still return A's objects as A wrote them,
    so 'B saw nothing' above is not because the objects vanished."""
    w = world
    c = f"/api/campaigns/{w.a.cid}"
    assert w.call("GET", c, A_AUTH).json()["campaign"]["name"] == A_MARK
    assert w.call("GET", f"/api/jobs/{w.a.job}", A_AUTH).json()["job"]["state"] == "queued"
    assert w.call("GET", f"/api/assist/sop/{w.a.draft}", A_AUTH).status_code == 200
    hist = w.call("GET", f"{c}/runs/{w.a.runs[0]}/history", A_AUTH).json()
    assert [v["value"] for v in hist["result_versions"]] == [1.25]
    pending = {r["id"]: r for r in w.store.get(tenant=A_TENANT, campaign_id=w.a.cid)["pending"]}
    assert pending[w.a.runs[1]]["result"] is None
    for path in (f"{c}/gates/S1/history", f"{c}/clones", f"{c}/setup", f"{c}/stages"):
        r = w.call("GET", path, A_AUTH)
        assert r.status_code == 200 and "intruder" not in r.text and "no_go" not in r.text, path
    assert '"lead"' in w.call("GET", f"{c}/clones", A_AUTH).text
    assert re.fullmatch(r"cmp_[0-9a-f]{32}", w.a.cid)
