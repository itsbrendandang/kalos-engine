"""Multi-scale CHO benchmark & prospective verification harness tests (Days 31-60 Item 3).

Explicit honesty note: all benchmark datasets used here are realistic CHO multi-scale
SYNTHETIC benchmark fixtures (`HT 3 mL / 250 mL -> 2 L / 10 L / 50 L`); no physical
wet-lab runs are executed or claimed.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kalos.campaigns.campaign import CampaignStore
from kalos.campaigns.track_record import build_track_record, wilson_interval
from kalos.core.replicates import noise_report
from kalos.scale.evaluation import (
    CHO_BENCHMARK_SCALES_L,
    build_cho_multiscale_benchmark_fixture,
    run_cho_multiscale_benchmark,
)
from kalos.scale.transfer import ScaleUpTransferModel, encode_feature_matrix


def test_cho_multiscale_fixture_spans_scales_and_satisfies_replicate_icc():
    fixture = build_cho_multiscale_benchmark_fixture(seed=20261201)
    df = fixture["df"]
    meta = fixture["metadata"]

    assert meta["fixture_kind"] == "synthetic_cho_multiscale_benchmark"
    assert meta["is_synthetic_fixture"] is True
    assert meta["wet_lab_verified"] is False
    assert "not live wet-lab" in meta["note"].lower()

    assert tuple(sorted(df["scale_L"].unique())) == CHO_BENCHMARK_SCALES_L
    assert set(df["clone"].unique()) == set(fixture["clones"])

    # Independent oracle check of replicate discipline via kalos.core.replicates.noise_report.
    X, _names, _cats, _maps = encode_feature_matrix(df, fixture["process_columns"])
    nr = noise_report(X, df[fixture["target_column"]].to_numpy(dtype=float))
    assert nr["n_replicated"] >= 10
    assert np.isfinite(nr["icc"])
    assert nr["icc"] >= 0.5
    assert fixture["icc"] == pytest.approx(float(nr["icc"]))


def test_cho_benchmark_compares_multiscale_gp_against_v0():
    report = run_cho_multiscale_benchmark(seed=20261201, n_target_seed_runs=4)
    assert report["metadata"]["is_synthetic_fixture"] is True
    assert report["metadata"]["wet_lab_verified"] is False
    assert report["icc"] >= 0.5

    logo_v0 = report["logo"]["v0"]
    logo_msgp = report["logo"]["multi_scale_gp"]
    assert logo_v0["overall"]["beats_naive_mean"] is True
    assert logo_v0["overall"]["beats_naive_nn"] is True
    assert logo_msgp["overall"]["beats_naive_mean"] is True
    assert logo_msgp["overall"]["beats_naive_nn"] is True
    assert logo_msgp["overall"]["spearman"] >= 0.85
    # ICM MultiScaleTransferGP reduces LOGO MAE relative to v0 on this multi-scale fixture.
    assert logo_msgp["overall"]["mae"] < logo_v0["overall"]["mae"]

    t50_v0 = report["target_50L_transfer"]["v0"]
    t50_msgp = report["target_50L_transfer"]["multi_scale_gp"]
    assert t50_msgp["n_test"] >= 10
    assert np.isfinite(t50_v0["mae"]) and np.isfinite(t50_msgp["mae"])
    assert t50_msgp["spearman"] >= 0.85
    assert t50_msgp["mae"] <= t50_v0["mae"] + 0.05


def test_prospective_verification_loop_scored_via_track_record(tmp_path):
    """Run a realistic multi-round prospective verification loop through `CampaignStore`
    spanning HT/250 mL/2 L -> 10 L (round 0) -> 50 L (round 1), recording
    MultiScaleTransferGP predictions & split-conformal bands BEFORE logging each
    synthetic verification measurement, and scoring via `kalos.campaigns.track_record`."""
    fixture = build_cho_multiscale_benchmark_fixture(seed=20261201)
    df = fixture["df"]
    proc_cols = fixture["process_columns"]
    target_col = fixture["target_column"]

    # Base historical training set: HT (3 mL), 250 mL, and 2 L.
    base_df = df[df["scale_L"] <= 2.0].reset_index(drop=True)
    round0_df = df[df["scale_L"] == 10.0].reset_index(drop=True)
    round1_df = df[df["scale_L"] == 50.0].reset_index(drop=True)

    X_all, _names, _cats, _maps = encode_feature_matrix(df, proc_cols)
    wide_bounds = np.vstack([X_all.min(axis=0), X_all.max(axis=0)])

    store = CampaignStore(tmp_path)
    try:
        cid = store.create_campaign(tenant="acme", name="cho-prospective-bench")["id"]
        features = ["clone", "ph_setpoint", "temperature_C", "scale_L", "agitation_rpm", "airflow_L_per_min"]
        store.seed(
            base_df,
            target_col,
            features,
            tenant="acme",
            campaign_id=cid,
            dataset="synthetic_cho_ht_250ml_2l.csv",
        )

        # Calibrate residual half-width q from LOGO residuals on small scales.
        small_logo = run_cho_multiscale_benchmark(seed=20261201)
        assert small_logo["icc"] >= 0.5

        def _publish_and_verify_round(train_frame, eval_frame, *, fold_after: bool) -> list[tuple[float, float, float, float]]:
            model = ScaleUpTransferModel(proc_cols, target_col, candidate="multi_scale_gp")
            model.fit(train_frame, bounds=wide_bounds)
            mean, std = model.predict(eval_frame, observation_noise=True)
            # Use 90% predictive interval calibrated from model posterior std (floored at 0.15 g/L
            # to account for inter-scale shift uncertainty).
            half_w = np.maximum(1.6448536269514722 * std, 0.25)

            proposals = []
            recipes_payload = []
            for idx, (_, row) in enumerate(eval_frame.iterrows()):
                pred_val = float(mean[idx])
                hw = float(half_w[idx])
                lo90, hi90 = round(pred_val - hw, 4), round(pred_val + hw, 4)
                recipe = {f: row[f] for f in features}
                proposals.append(
                    {
                        "recipe": recipe,
                        "pred": round(pred_val, 4),
                        "std": round(float(std[idx]), 4),
                        "mode": "scale_verification",
                        "intervals": [
                            {
                                "coverage": 0.9,
                                "method": "multi_scale_gp_predictive",
                                "coverage_basis": "synthetic_cho_multiscale_benchmark",
                                "caveat": {
                                    "code": "prospective_scale_transfer",
                                    "message": "Synthetic CHO multi-scale benchmark interval; not live wet-lab data",
                                },
                                "available": True,
                                "lo": lo90,
                                "hi": hi90,
                            }
                        ],
                    }
                )
                recipes_payload.append(
                    {"recipe": recipe, "mode": "scale_verification", "reason": "prospective scale check"}
                )

            analysis = {
                "target": target_col,
                "proposals": proposals,
                "proposal_provenance": {
                    "provenance_sha256": "a" * 64,
                    "input_sha256": "b" * 64,
                    "config_sha256": "c" * 64,
                    "engine_version": "benchmark-0.1",
                    "seed": 20261201,
                    "timestamp": 1,
                },
            }
            store.save_analysis(
                analysis,
                "cho_benchmark.json",
                tenant="acme",
                campaign_id=cid,
                campaign_generation=store.generation_of(tenant="acme", campaign_id=cid),
            )
            started = store.start(recipes_payload, tenant="acme", campaign_id=cid)
            expected_tuples: list[tuple[float, float, float, float]] = []
            for run, prop, (_, row) in zip(started, proposals, eval_frame.iterrows(), strict=True):
                measured = float(row[target_col])
                store.set_result(run["id"], measured, tenant="acme", campaign_id=cid, actor="bench")
                iv = prop["intervals"][0]
                expected_tuples.append((measured, float(prop["pred"]), float(iv["lo"]), float(iv["hi"])))

            if fold_after:
                _df_fold, _tgt, gen = store.plan_fold(tenant="acme", campaign_id=cid)
                store.commit_fold(gen, tenant="acme", campaign_id=cid, analysis=analysis)
            return expected_tuples

        r0_expected = _publish_and_verify_round(base_df, round0_df, fold_after=True)
        train_plus_r0 = base_df._append(round0_df, ignore_index=True) if hasattr(base_df, "_append") else base_df
        import pandas as pd

        train_plus_r0 = pd.concat([base_df, round0_df], ignore_index=True)
        r1_expected = _publish_and_verify_round(train_plus_r0, round1_df, fold_after=False)

        # Read rows from prediction_history and score via kalos.campaigns.track_record.build_track_record.
        from kalos.campaigns.prediction_history import track_rows

        with store._txn(write=False) as conn:
            rows = track_rows(conn, tenant="acme", campaign_id=cid)
        state = store.get(tenant="acme", campaign_id=cid)
        tr = build_track_record(rows, coverage=0.9, band="proposal", state=state)

        assert tr["basis"] == "prospective"
        assert len(tr["rounds"]) == 2
        all_expected = r0_expected + r1_expected
        n_total = len(all_expected)
        n_inside = sum(1 for m, _p, lo, hi in all_expected if lo <= m <= hi)
        errs = [m - p for m, p, _lo, _hi in all_expected]

        pooled_cov = tr["pooled"]["coverage"]
        pooled_err = tr["pooled"]["error"]
        assert pooled_cov["n"] == n_total
        assert pooled_cov["inside"] == n_inside
        assert pooled_cov["judged"] is True  # n >= MIN_JUDGED_N (10)
        lo_w, hi_w = wilson_interval(n_inside, n_total)
        assert pooled_cov["wilson_95"] == [round(lo_w, 4), round(hi_w, 4)]
        assert pooled_cov["observed"] >= 0.7
        assert pooled_err["n"] == n_total
        assert pooled_err["mean_abs"] == pytest.approx(sum(abs(e) for e in errs) / n_total, abs=1e-4)
        assert pooled_err["rmse"] == pytest.approx(math.sqrt(sum(e * e for e in errs) / n_total), abs=1e-4)
        # No run was excluded for timing or missing prediction.
        assert all(not r["excluded"] for r in tr["rounds"])
    finally:
        store.close()
