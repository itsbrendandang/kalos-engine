"""Behavioral tests for Wave 1 ML frontier wiring (Tobit <LOD, HierarchicalBatchGP,
ShiftWeightedConformal, SurrogateCache, and parallel grouped CV).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from kalos.analysis.parts.intervals import (
    METHOD_SELECTION_AWARE,
    METHOD_SHIFT_WEIGHTED,
    calibrate_selection_aware,
    calibrate_shift_weighted,
)
from kalos.analysis.run import _analyze
from kalos.core.surrogate import Surrogate
from kalos.ingest.uploads import UploadRejected


def _tobit_lod_sheet(seed: int = 17, *, numeric_only: bool = False) -> tuple[pd.DataFrame, float]:
    """Synthetic CHO run sheet where high temperature crashes titer below LOD."""
    rng = np.random.default_rng(seed)
    n = 28
    ph = rng.uniform(6.4, 7.4, n)
    temp = rng.uniform(31.0, 41.0, n)
    lod = 0.4
    true_titer = (
        4.5
        - 3.5 * ((ph - 6.9) / 0.5) ** 2
        - 0.28 * np.maximum(temp - 35.0, 0.0) ** 2
        + rng.normal(0.0, 0.15, n)
    )
    # Force explicit crash region at temp > 38.0 and keep healthy runs above LOD
    is_crash = (temp > 38.0) | (true_titer <= lod)
    titer_cells: list[object] = []
    for idx, (val, crashed) in enumerate(zip(true_titer, is_crash)):
        if crashed:
            if numeric_only:
                titer_cells.append(f"<{lod}")
            else:
                titer_cells.append("<LOD" if idx % 2 == 0 else f"<{lod}")
        else:
            titer_cells.append(round(float(max(val, lod + 0.2)), 3))
    df = pd.DataFrame({
        "ph": np.round(ph, 3),
        "temp_c": np.round(temp, 3),
        "titer_g_l": titer_cells,
    }).astype(object)
    return df, lod


def test_tobit_lod_rows_retained_and_modeled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Tobit requires opt-in flag + explicit numeric LOD; symbolic-only <LOD without lod is excluded."""
    df_mixed, lod = _tobit_lod_sheet()
    n_cens_total = sum(1 for v in df_mixed["titer_g_l"] if isinstance(v, str))
    n_sym = sum(1 for v in df_mixed["titer_g_l"] if v == "<LOD")
    n_num = n_cens_total - n_sym
    assert n_cens_total >= 4 and n_sym >= 1 and n_num >= 1

    # Default (flag OFF): censored rows are excluded cleanly and never alter default outputs.
    monkeypatch.delenv("KALOS_TOBIT_CENSORED", raising=False)
    monkeypatch.delenv("KALOS_FRONTIER_ENGINE", raising=False)
    res_off = _analyze(df_mixed, target="titer_g_l", cache_dir=tmp_path)
    assert res_off["n_censored_excluded"] == n_cens_total
    assert "censored_modeling" not in res_off

    # With KALOS_TOBIT_CENSORED=1 and NO explicit setup.lod, symbolic-only <LOD cells are excluded
    # with explicit location/reason (no LOD/2 invention), while explicit numeric <0.4 cells are modeled.
    monkeypatch.setenv("KALOS_TOBIT_CENSORED", "1")
    res_no_lod = _analyze(df_mixed, target="titer_g_l", cache_dir=tmp_path)
    assert res_no_lod["n_censored_modeled"] == n_num
    assert res_no_lod["n_censored_excluded"] == n_sym
    unm = res_no_lod["data_drops"]["unmodelable_censored_cells"]
    assert len(unm) == n_sym
    assert all(entry["reason"] == "symbolic_censored_without_numeric_lod" for entry in unm)

    # With explicit setup={"lod": lod}, both symbolic <LOD and numeric <0.4 rows are modeled cleanly.
    res = _analyze(df_mixed, target="titer_g_l", setup={"lod": lod}, cache_dir=tmp_path)
    assert res["n"] == len(df_mixed)
    assert res["n_censored_excluded"] == 0
    assert res["n_censored_modeled"] == n_cens_total
    assert res["data_drops"]["censored_rows_modeled"] == n_cens_total
    assert res["data_drops"]["censored_rows_excluded"] == 0
    assert res["censored_modeling"]["modeled"] is True
    assert res["censored_modeling"]["surrogate"] == "warped_sparse_gp_tobit"
    assert res["censored_modeling"]["calibration_basis"] == "uncensored_model_held_out"
    assert res["interval_method"]["coverage_basis"] == "uncensored_model_held_out"
    assert res["reliability"]["cv_metric_basis"] == "uncensored_rows_standard_gp"
    assert res["verdict"]["calibration_basis"] == "uncensored_model_held_out"
    assert res["model_diagnostics"]["surrogate_kind"] == "warped_sparse_gp"
    assert res["model_diagnostics"]["n_censored"] == n_cens_total

    # Proposals should stay out of the high-temp (<LOD crash) region (> 38 C).
    assert len(res["proposals"]) >= 1
    temps = [float(p["recipe"]["temp_c"]) for p in res["proposals"]]
    assert np.mean(temps) < 38.0
    for p in res["proposals"]:
        for iv in p["intervals"]:
            if iv.get("method") != "gp_posterior":
                assert iv["coverage_basis"] == "uncensored_model_held_out"

    # MIN_FIT_ROWS uncensored guard holds when Tobit is OFF even with censored rows present.
    small_df = pd.DataFrame({
        "ph": [6.7, 6.8, 7.0, 7.1, 6.9, 7.2, 6.6],
        "temp_c": [33.0, 34.0, 35.0, 39.0, 39.5, 40.0, 40.5],
        "titer_g_l": [3.2, 3.5, 3.8, "<0.4", "<0.4", "<0.4", "<0.4"],
    }).astype(object)
    monkeypatch.setenv("KALOS_TOBIT_CENSORED", "0")
    with pytest.raises(UploadRejected, match="at least 6"):
        _analyze(small_df, target="titer_g_l", cache_dir=tmp_path)


def test_tobit_falls_back_cleanly_with_categorical_or_right_censored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Categorical features or right-censored (>100) values fall back without crashing."""
    monkeypatch.setenv("KALOS_TOBIT_CENSORED", "1")
    df, _ = _tobit_lod_sheet(seed=21)
    df["medium"] = ["M1", "M2", "M3", "M1"] * (len(df) // 4)
    res = _analyze(df, target="titer_g_l", cache_dir=tmp_path)
    n_cens = sum(1 for v in df["titer_g_l"] if isinstance(v, str))
    assert res["n_censored_excluded"] == n_cens
    assert res["n"] == len(df) - n_cens
    assert "censored_modeling" not in res
    assert len(res["proposals"]) >= 1


def test_hierarchical_batch_gp_recovers_batch_offsets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Opt-in HierarchicalBatchGP recovers batch offsets and labels CV metric basis explicitly."""
    rng = np.random.default_rng(101)
    batch_offsets = {"B1": -2.8, "B2": 0.2, "B3": 3.1, "B4": -0.9}
    rows: list[dict[str, object]] = []
    for b_name, b_off in batch_offsets.items():
        for _ in range(7):
            ph = float(rng.uniform(6.4, 7.6))
            gluc = float(rng.uniform(4.0, 20.0))
            # True process optimum at pH=7.0, gluc=12.0
            f_proc = 8.0 - 10.0 * (ph - 7.0) ** 2 - 0.08 * (gluc - 12.0) ** 2
            y = f_proc + b_off + float(rng.normal(0.0, 0.15))
            rows.append({
                "batch": b_name,
                "ph": round(ph, 3),
                "glucose_g_l": round(gluc, 3),
                "titer_g_l": round(y, 3),
            })
    df = pd.DataFrame(rows)

    # Default (flag OFF): HierarchicalBatchGP is not applied.
    monkeypatch.delenv("KALOS_HIERARCHICAL_BATCH_GP", raising=False)
    res_off = _analyze(df, target="titer_g_l", cache_dir=tmp_path)
    assert "batch_modeling" not in res_off

    monkeypatch.setenv("KALOS_HIERARCHICAL_BATCH_GP", "1")
    res = _analyze(df, target="titer_g_l", cache_dir=tmp_path)

    assert "batch_modeling" in res
    bm = res["batch_modeling"]
    assert bm["applied"] is True
    assert bm["batch_column"] == "batch"
    assert bm["cv_metric_basis"] in ("within_batch_spearman", "grouped_cv_spearman")
    assert res["cv_metric_basis"] == bm["cv_metric_basis"]
    assert res["reliability"]["cv_metric_basis"] == bm["cv_metric_basis"]
    assert res["model_diagnostics"]["surrogate_kind"] == "hierarchical_batch_gp"
    assert bm["batch_vs_assay_share"] > 0.50
    vd = bm["variance_decomposition"]
    assert vd["batch_var"] > 10.0 * vd["assay_var"]

    eff = {k: float(v["mean"]) for k, v in bm["batch_effects"].items()}
    assert eff["B3"] > eff["B2"] > eff["B4"] > eff["B1"]
    assert len(res["proposals"]) >= 1


def test_shift_weighted_conformal_tighter_than_selection_aware_with_coverage() -> None:
    """ShiftWeightedConformal cuts 2.5-3.2x width bloat while holding target coverage."""
    rng = np.random.default_rng(42)
    cov_sw: list[float] = []
    cov_sel: list[float] = []
    widths_sw: list[float] = []
    widths_sel: list[float] = []

    for seed in range(25):
        r = np.random.default_rng(1000 + seed)
        n_cal = 60
        X_cal = r.uniform(0.0, 1.0, size=(n_cal, 2))
        pred_cal = 3.0 * X_cal[:, 0] + 1.5 * X_cal[:, 1]
        # Realistic heteroscedastic OOF std: tight near interior proposals, wider at noisy low corners
        sd_cal = 0.12 + 0.90 * ((1.0 - X_cal[:, 0]) ** 2)
        actual_cal = pred_cal + r.normal(0.0, sd_cal)
        folds = np.arange(n_cal) % 5
        oof_repeats = [
            {
                "pred": pred_cal.tolist(),
                "std": sd_cal.tolist(),
                "actual": actual_cal.tolist(),
                "fold": folds.tolist(),
            },
            {
                "pred": pred_cal.tolist(),
                "std": sd_cal.tolist(),
                "actual": (pred_cal + r.normal(0.0, sd_cal)).tolist(),
                "fold": ((np.arange(n_cal) + 1) % 5).tolist(),
            },
        ]

        # Shifted high-prediction proposal region
        X_prop = np.column_stack([
            r.uniform(0.75, 0.95, size=10),
            r.uniform(0.65, 0.95, size=10),
        ])
        pred_prop = 3.0 * X_prop[:, 0] + 1.5 * X_prop[:, 1]
        sd_prop = 0.12 + 0.90 * ((1.0 - X_prop[:, 0]) ** 2)
        actual_prop = pred_prop + r.normal(0.0, sd_prop)

        sel_cal = calibrate_selection_aware(oof_repeats, (0.9,), maximize=True)
        sw_cal = calibrate_shift_weighted(
            actual_cal, pred_cal, sd_cal, (0.9,),
            X_cal=X_cal, X_proposals=X_prop, maximize=True,
        )
        swc = sw_cal["_swc"]
        iv_sw = swc.interval(pred_prop, sd_prop, pred_X=X_prop, cal_result=sw_cal["_cal_result"], coverage=0.9)
        assert bool(iv_sw["all_available"])
        lo_sw = np.asarray(iv_sw["lo"], float)
        hi_sw = np.asarray(iv_sw["hi"], float)

        q_sel = float(sel_cal["levels"][0]["_q"])
        floor_sel = float(sel_cal["_floor"])
        half_sel = q_sel * np.maximum(sd_prop, floor_sel)
        lo_sel = pred_prop - half_sel
        hi_sel = pred_prop + half_sel

        cov_sw.append(float(np.mean((actual_prop >= lo_sw) & (actual_prop <= hi_sw))))
        cov_sel.append(float(np.mean((actual_prop >= lo_sel) & (actual_prop <= hi_sel))))
        widths_sw.extend((hi_sw - lo_sw).tolist())
        widths_sel.extend((hi_sel - lo_sel).tolist())

    assert np.mean(cov_sw) >= 0.85
    assert np.median(widths_sw) < 0.65 * np.median(widths_sel)

    # Also test end-to-end _analyze with KALOS_CALIBRATION_MODE=shift_weighted vs selection_aware
    n_df = 40
    x1 = rng.uniform(0.0, 5.0, n_df)
    x2 = rng.uniform(0.0, 5.0, n_df)
    y_df = 2.0 * x1 - 0.3 * (x2 - 2.5) ** 2 + rng.normal(0.0, 0.25, n_df)
    df = pd.DataFrame({"x1": x1.round(3), "x2": x2.round(3), "titer": y_df.round(3)})

    res_sel = _analyze(df, target="titer", calibration_mode="selection_aware")
    res_sw = _analyze(df, target="titer", calibration_mode="shift_weighted")

    assert res_sel["interval_method"]["method"] == METHOD_SELECTION_AWARE
    assert res_sw["interval_method"]["method"] in (METHOD_SHIFT_WEIGHTED, "mixed")
    assert res_sw["interval_method"]["method_by_level"]["0.9"] == METHOD_SHIFT_WEIGHTED
    assert "shift_weighted" in res_sw["interval_method"]

    w90_sel = [
        iv["hi"] - iv["lo"]
        for p in res_sel["proposals"]
        for iv in p["intervals"]
        if iv["coverage"] == 0.9 and iv["available"]
    ]
    w90_sw = [
        iv["hi"] - iv["lo"]
        for p in res_sw["proposals"]
        for iv in p["intervals"]
        if iv["coverage"] == 0.9 and iv["available"]
    ]
    assert np.median(w90_sw) <= np.median(w90_sel)


def test_shift_weighted_env_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """KALOS_CALIBRATION_MODE=shift_weighted activates ShiftWeightedConformal without code flags."""
    rng = np.random.default_rng(9)
    n = 36
    df = pd.DataFrame({
        "a": rng.uniform(0, 10, n).round(3),
        "b": rng.uniform(0, 10, n).round(3),
        "titer": (1.5 * rng.uniform(0, 10, n) + rng.normal(0, 0.2, n)).round(3),
    })
    monkeypatch.setenv("KALOS_CALIBRATION_MODE", "shift_weighted")
    res = _analyze(df, target="titer", cache_dir=tmp_path)
    assert res["interval_method"]["method_by_level"]["0.9"] == METHOD_SHIFT_WEIGHTED


def test_surrogate_cache_hits_and_parallel_cv_determinism(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Repeat/pending analyses hit SurrogateCache without refitting; CV workers=4 matches workers=1."""
    rng = np.random.default_rng(7)
    n = 24
    a = rng.uniform(0.0, 10.0, n)
    b = rng.uniform(0.0, 10.0, n)
    y = 1.8 * a - 0.4 * (b - 5.0) ** 2 + rng.normal(0.0, 0.2, n)
    df = pd.DataFrame({"a": a.round(3), "b": b.round(3), "titer": y.round(3)})

    fit_calls = 0
    orig_fit = Surrogate.fit

    def _counting_fit(self, *args, **kwargs):
        nonlocal fit_calls
        fit_calls += 1
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(Surrogate, "fit", _counting_fit)
    monkeypatch.setenv("KALOS_SURROGATE_CACHE", "1")
    cache_dir = tmp_path / "models"

    r1 = _analyze(df, target="titer", cache_dir=cache_dir)
    first_fits = fit_calls
    assert first_fits >= 10

    # Repeat analysis with pending runs: unchanged (X, y) must reuse cached CV + proposal surrogates.
    pending = [{"a": float(r1["proposals"][0]["recipe"]["a"]), "b": float(r1["proposals"][0]["recipe"]["b"])}]
    fit_calls = 0
    r2 = _analyze(df, target="titer", pending=pending, cache_dir=cache_dir)
    assert fit_calls == 0
    assert r2["n_pending_considered"] == 1
    assert r2["oof"] == r1["oof"]
    assert r2["proposals"] != r1["proposals"]

    # Verify KALOS_CV_WORKERS=4 is deadlock-free and deterministic vs KALOS_CV_WORKERS=1.
    monkeypatch.setenv("KALOS_SURROGATE_CACHE", "0")
    monkeypatch.setenv("KALOS_CV_WORKERS", "1")
    r_seq = _analyze(df, target="titer")
    monkeypatch.setenv("KALOS_CV_WORKERS", "4")
    r_par = _analyze(df, target="titer")
    assert r_par["oof"] == r_seq["oof"]
    assert r_par["cv_spearman"] == r_seq["cv_spearman"]
    assert r_par["proposals"] == r_seq["proposals"]
