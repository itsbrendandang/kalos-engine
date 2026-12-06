"""Behavioral integration tests for Wave 2 glue (settings, pipeline, jobs/queue)."""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from kalos.analysis.pipeline import compute_upload_analysis, preflight_upload
from kalos.campaigns.campaign import CampaignStore
from kalos.config.env import ConfigError
from kalos.config.settings import (
    calibration_mode_setting,
    check_env_settings,
    cv_workers_setting,
    hierarchical_batch_gp_setting,
    job_backend_setting,
    llm_provider_setting,
    tobit_censored_setting,
)
from kalos.jobs import queue as jobs
from kalos.jobs.pg_queue import PostgresJobQueue
from kalos.portal.job_worker import run_job


def test_wave2_settings_env_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KALOS_LLM_PROVIDER", "openai")
    assert llm_provider_setting() == "openai"

    monkeypatch.delenv("KALOS_CALIBRATION_MODE", raising=False)
    assert calibration_mode_setting() == "selection_aware"
    monkeypatch.setenv("KALOS_CALIBRATION_MODE", "shift_weighted")
    assert calibration_mode_setting() == "shift_weighted"
    monkeypatch.setenv("KALOS_CALIBRATION_MODE", "shift_conformal")
    assert calibration_mode_setting() == "shift_weighted"
    check_env_settings()

    monkeypatch.setenv("KALOS_CALIBRATION_MODE", "bad_mode")
    with pytest.raises(ConfigError, match="KALOS_CALIBRATION_MODE"):
        check_env_settings()
    monkeypatch.delenv("KALOS_CALIBRATION_MODE", raising=False)

    monkeypatch.setenv("KALOS_CV_WORKERS", "4")
    assert cv_workers_setting() == 4
    monkeypatch.delenv("KALOS_HIERARCHICAL_BATCH_GP", raising=False)
    monkeypatch.delenv("KALOS_TOBIT_CENSORED", raising=False)
    assert hierarchical_batch_gp_setting() is False
    assert tobit_censored_setting() is False
    monkeypatch.setenv("KALOS_HIERARCHICAL_BATCH_GP", "1")
    monkeypatch.setenv("KALOS_TOBIT_CENSORED", "1")
    assert hierarchical_batch_gp_setting() is True
    assert tobit_censored_setting() is True
    check_env_settings()

    monkeypatch.delenv("KALOS_JOB_BACKEND", raising=False)
    monkeypatch.setenv("KALOS_JOB_QUEUE_BACKEND", "postgres")
    assert job_backend_setting() == "postgres"
    check_env_settings()


def test_pipeline_forwards_cqa_setup_and_calibration_mode(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 16
    df = pd.DataFrame({
        "temp_c": rng.uniform(32.0, 38.0, n).round(3),
        "ph": rng.uniform(6.6, 7.2, n).round(3),
        "hmw_pct": rng.uniform(1.0, 4.0, n).round(3),
        "titer_g_l": rng.uniform(2.0, 5.0, n).round(3),
    })
    raw = df.to_csv(index=False).encode("utf-8")
    roles_json = json.dumps({
        "target": "titer_g_l",
        "features": ["temp_c", "ph"],
        "categoricals": [],
    })

    preflight_upload(
        raw,
        "titer_g_l",
        False,
        "run.csv",
        roles_json,
        setup={"goal": "maximize", "bounds": {"temp_c": {"lo": 33.0, "hi": 37.0}}},
        cqa_constraints=[{"column": "hmw_pct", "upper": 5.0, "hard": True}],
        calibration_mode="shift_weighted",
    )

    seen: dict[str, Any] = {}

    def _stub_analyze(frame: pd.DataFrame, target: str | None, **kwargs: Any) -> dict[str, Any]:
        seen["target"] = target
        seen["kwargs"] = kwargs
        return {
            "target": target,
            "d": 2,
            "n": len(frame),
            "proposal_features": ["temp_c", "ph"],
            "proposals": [],
        }

    partial_analyze = functools.partial(_stub_analyze, setup={"goal": "maximize"})
    _df_out, result = compute_upload_analysis(
        raw,
        "titer_g_l",
        False,
        "run.csv",
        roles_json,
        analyze=partial_analyze,
        setup={"goal": "maximize", "bounds": {"temp_c": {"lo": 33.0, "hi": 37.0}}},
        cqa_constraints=[{"column": "hmw_pct", "upper": 5.0, "hard": True}],
        calibration_mode="shift_weighted",
    )
    assert result["target"] == "titer_g_l"
    assert seen["kwargs"]["setup"]["goal"] == "maximize"
    assert seen["kwargs"]["setup"]["bounds"] == {"temp_c": {"lo": 33.0, "hi": 37.0}}
    assert seen["kwargs"]["cqa_constraints"] == [{"column": "hmw_pct", "upper": 5.0, "hard": True}]
    assert seen["kwargs"]["calibration_mode"] == "shift_weighted"


def test_enqueue_harmonize_worker_and_create_job_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KALOS_JOB_BACKEND", raising=False)
    monkeypatch.delenv("KALOS_JOB_QUEUE_BACKEND", raising=False)
    assert jobs.create_job_queue() is None

    monkeypatch.setenv("KALOS_JOB_BACKEND", "postgres")
    pg_q = jobs.create_job_queue(conn_factory=lambda: None)
    assert isinstance(pg_q, PostgresJobQueue)
    monkeypatch.delenv("KALOS_JOB_BACKEND", raising=False)

    store = CampaignStore(tmp_path)
    cid = store.create_campaign(tenant="acme", name="Harmonize Job", created_by="alice")["id"]
    csv_bytes = (
        "temp_c,ph,titer_g_l\n"
        + "\n".join(f"{33.0 + i * 0.2},{6.8 + (i % 3) * 0.1},{2.0 + i * 0.1}" for i in range(10))
    ).encode("utf-8")
    roles_json = json.dumps({"target": "titer_g_l", "features": ["temp_c", "ph"]})
    harmonize_meta = {"source_hashes": {"meta.csv": "abc123"}, "cqa_columns": ["hmw_pct"]}

    job = jobs.enqueue_harmonize(
        store,
        tenant="acme",
        campaign_id=cid,
        raw=csv_bytes,
        filename="harmonized_packet.csv",
        target="titer_g_l",
        anonymize=False,
        roles=roles_json,
        sheet=None,
        requested_by="alice",
        replace=False,
        spec_json='{"schema_version": 1}',
        harmonize_meta=harmonize_meta,
    )
    assert job["kind"] == "harmonize"
    assert job["state"] == "queued"

    claimed = jobs.claim(store, tenant="acme", runner_id="runner-test")
    assert claimed is not None

    def _stub_analyze(frame: pd.DataFrame, target: str | None, **_kwargs: Any) -> dict[str, Any]:
        return {
            "target": target,
            "d": 2,
            "n": len(frame),
            "proposal_features": ["temp_c", "ph"],
            "proposals": [{"recipe": {"temp_c": 34.0, "ph": 6.9}}],
        }

    outcome = run_job(store, job["id"], analyze=_stub_analyze)
    assert outcome == "succeeded"

    done_job = jobs.get_job(store, tenant="acme", job_id=job["id"])
    assert done_job is not None
    assert done_job["kind"] == "harmonize"
    assert done_job["state"] == "succeeded"

    loaded_raw = jobs.load_for_worker(store, job["id"])
    assert loaded_raw is not None
    assert json.loads(loaded_raw["params"]) == {"mode": "harmonize"}

    published = store.load_analysis(tenant="acme", campaign_id=cid)
    assert published is not None
    assert published["harmonize"] == harmonize_meta
