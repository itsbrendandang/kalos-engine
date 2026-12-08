"""Honest cross-SCALE evaluation for the v0 transfer model.

The product claim ScaleBridge exists to make is "train on small-scale runs,
predict a large scale you have not run yet". A model can look excellent on an
ordinary shuffled or grouped k-fold CV while doing nothing of the sort - CV
that lets folds interpolate between scales it already has both smaller and
larger examples of is an easier question than the one that matters. This
module answers the harder one directly:

  - `leave_one_scale_out_report` holds out every value of `scale_L` in turn
    (never mixing a scale's own runs between train and test), reusing
    `kalos.core.evaluation.logo_report` for the headline pooled number (same
    leakage-checked splitter, same `Surrogate`) and then breaking that same
    per-fold evaluation down two ways the pooled number hides:

    1. PER HELD-OUT SCALE - Spearman and MAE at each of the (typically ~11)
       distinct scales, so one bad scale cannot hide inside an average.

    2. BY EXTRAPOLATION DIRECTION - every held-out scale is labeled
       `extrapolate_up` (every training scale is SMALLER - the product
       claim), `extrapolate_down` (every training scale is LARGER - the
       easier, opposite direction), or `interpolate` (training scales on
       both sides). Interpolating between two known scales is a materially
       easier problem than extrapolating past the largest scale ever run;
       reporting one pooled number across all three would let a model that
       only interpolates well read as if it had solved the harder problem.

  - Every report also carries two NAIVE baselines computed on the exact same
    per-scale train/test split, so the GP's lift is MEASURED, not asserted:

    - `naive_mean`: "carry the small-scale mean" - predict the held-out
      scale's target as the mean target at the SMALLEST scale present in the
      training fold. This is the null hypothesis that there is no scale
      effect at all.
    - `naive_nn`: "nearest matched recipe" - predict each held-out row as the
      target of its nearest training row in STANDARDIZED process-feature
      space (Euclidean, excluding the physics scale features), i.e. "find
      the most similar recipe run at another scale and assume it behaves the
      same".

HONESTY CLAUSE. This module does not assert that the physics-feature GP beats
either naive baseline. `beats_naive_mean`/`beats_naive_nn` on the returned
report say whether it measurably did, on whatever data was passed in. Run
against the real `mab-scaleup-synthetic` dataset (see this package's tests
for how, and `docs/SCALE_EVIDENCE.md` for the exact command and measured
numbers): on that ONE synthetic dataset (simulator not in this repo) v0 had
a lower `extrapolate_up` MAE than both naive baselines (0.53 vs naive_mean
1.51 / naive_nn 1.38, at n=5 - the 2000 L bucket; MAE only, no CI), and lower
MAE on `interpolate` and pooled across all scales too. No real scale-up batch
data has been tested; scale claims are on hold until it exists. What is NOT
demonstrated is v0's RANKING at that same `extrapolate_up` bucket: Spearman
is -0.7 at n=5, and the exact permutation-null p-value for that statistic is
0.233 - indistinguishable from chance. Ranking at the target scale is
therefore UNMEASURED, not demonstrated bad, at this n; five points is simply
too few for a rank correlation to be a measurement. See
`docs/SCALE_EVIDENCE.md` for the full reproduction and the known limitation
(the `extrapolate_up` bucket is always exactly the single largest trained
scale's own replicates, so its n cannot exceed how many runs were made at
that scale); this is a finding about the evaluation harness and the current
feature set on the synthetic mab-scaleup dataset with modest replication at the largest scale, not a
claim that scale-dependent ranking is unlearnable in general.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from kalos.core.replicates import noise_report

if TYPE_CHECKING:
    from .candidates import ScaleCandidateModel
from .transfer import (
    DEFAULT_SCALE_FEATURE_CONFIG,
    ScaleFeatureConfig,
    ScaleUpTransferModel,
    encode_feature_matrix,
    make_scale_candidate,
)

_MIN_SPEARMAN_N = 3
# Below three points a rank correlation is not a measurement (matches
# `kalos.core.evaluation._spearman`'s convention, restated here rather than
# importing a private helper).


def _spearman(pred: NDArray[np.float64], actual: NDArray[np.float64]) -> float:
    # `np.ptp` (max - min), not `np.std`, decides constancy: for an array of
    # bit-identical values `np.std` can come out a tiny nonzero float (e.g.
    # ~1e-15) from rounding in its own mean/variance computation, which would
    # let a genuinely constant array slip past an `== 0` check straight into
    # `spearmanr` - which then raises `ConstantInputWarning` and returns nan
    # anyway. `ptp` on identical values is exactly 0, no summation involved.
    if len(pred) < _MIN_SPEARMAN_N or np.ptp(pred) == 0 or np.ptp(actual) == 0:
        return float("nan")
    r = spearmanr(pred, actual).statistic
    return float(r) if r == r else float("nan")


def _direction(held_out_scale: float, train_scales: NDArray[np.float64]) -> str:
    """`extrapolate_up` if every training scale is smaller than the held-out
    one, `extrapolate_down` if every training scale is larger, else
    `interpolate`. See the module docstring."""
    smaller = bool(np.any(train_scales < held_out_scale))
    larger = bool(np.any(train_scales > held_out_scale))
    if smaller and not larger:
        return "extrapolate_up"
    if larger and not smaller:
        return "extrapolate_down"
    return "interpolate"


def _naive_carry_small_scale_mean(y_train: NDArray[np.float64], scale_train: NDArray[np.float64]) -> float:
    """Mean target among training rows AT THE SMALLEST TRAINING SCALE - the
    "no scale effect, whatever we saw small is what we'll get" null model."""
    smallest = scale_train.min()
    return float(np.mean(y_train[scale_train == smallest]))


def _naive_nearest_recipe(
    process_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    process_test: NDArray[np.float64],
    *,
    cat_dims: Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Nearest-training-row prediction in standardized process-feature space
    (Euclidean distance over continuous cols + 0/1 mismatch over categorical cols;
    train-set mean/std, a zero-std column contributes 0 rather than dividing by
    zero). A test row whose distance to EVERY training row is non-finite (e.g. a
    NaN process feature) predicts `nan` rather than an arbitrary match."""
    if process_train.shape[1] == 0:
        return np.full(process_test.shape[0], float(np.mean(y_train)))
    cat_set = set(cat_dims or ())
    cont_cols = [j for j in range(process_train.shape[1]) if j not in cat_set]
    cat_cols = [j for j in range(process_train.shape[1]) if j in cat_set]

    if cont_cols:
        tr_cont = process_train[:, cont_cols]
        te_cont = process_test[:, cont_cols]
        mu = tr_cont.mean(axis=0)
        sigma = tr_cont.std(axis=0)
        sigma_safe = np.where(sigma > 0, sigma, 1.0)
        train_z = (tr_cont - mu) / sigma_safe
        test_z = (te_cont - mu) / sigma_safe
    else:
        train_z = np.empty((process_train.shape[0], 0), dtype=float)
        test_z = np.empty((process_test.shape[0], 0), dtype=float)

    preds = np.full(test_z.shape[0], np.nan)
    for i in range(process_test.shape[0]):
        dist_sq = (
            np.sum((train_z - test_z[i]) ** 2, axis=1)
            if cont_cols
            else np.zeros(process_train.shape[0], dtype=float)
        )
        for j in cat_cols:
            if not np.isfinite(process_test[i, j]):
                dist_sq = dist_sq + np.nan
            else:
                dist_sq = dist_sq + (process_train[:, j] != process_test[i, j]).astype(float)
        dist = np.sqrt(dist_sq)
        if np.isfinite(dist).any():
            preds[i] = y_train[int(np.nanargmin(dist))]
    return preds


def _bucket_metrics(
    pred: NDArray[np.float64],
    actual: NDArray[np.float64],
    naive_mean: NDArray[np.float64],
    naive_nn: NDArray[np.float64],
) -> dict:
    nn_finite = np.isfinite(naive_nn)
    out = {
        "n": len(actual),
        "mae": float(mean_absolute_error(actual, pred)) if len(actual) else float("nan"),
        "spearman": _spearman(pred, actual),
        "naive_mean_mae": float(mean_absolute_error(actual, naive_mean)) if len(actual) else float("nan"),
        "naive_mean_spearman": _spearman(naive_mean, actual),
        "naive_nn_mae": (
            float(mean_absolute_error(actual[nn_finite], naive_nn[nn_finite])) if nn_finite.any() else float("nan")
        ),
        "naive_nn_spearman": _spearman(naive_nn[nn_finite], actual[nn_finite]) if nn_finite.any() else float("nan"),
    }
    out["beats_naive_mean"] = bool(
        np.isfinite(out["mae"]) and np.isfinite(out["naive_mean_mae"]) and out["mae"] < out["naive_mean_mae"]
    )
    out["beats_naive_nn"] = bool(
        np.isfinite(out["mae"]) and np.isfinite(out["naive_nn_mae"]) and out["mae"] < out["naive_nn_mae"]
    )
    return out


def leave_one_scale_out_report(
    df: pd.DataFrame,
    target_column: str,
    process_columns: Sequence[str],
    *,
    config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
    bounds: NDArray[np.float64] | None = None,
    model_factory: Callable[[list[str]], ScaleCandidateModel] | None = None,
    model_label: str = "v0_surrogate",
    candidate: str = "v0",
    include_oof: bool = False,
    held_out_scales: Sequence[float] | None = None,
) -> dict:
    """Leave-one-scale-out evaluation of the physics-feature GP against two
    naive baselines. See the module docstring for what each field means.

    `candidate` (optional, default `"v0"`): selects a registered scale transfer
    candidate (`"v0"`, `"physics_mean"`, `"multi_fidelity"`, `"multi_scale_gp"`)
    when `model_factory` is omitted.

    `model_factory` (optional): swaps which model is fit in every fold,
    for comparing v0 (`kalos.core.surrogate.Surrogate`, the default when
    `model_factory` is omitted and `candidate == "v0"`) against custom
    candidates under this SAME harness.
    """
    X, names, cat_dims, _cat_maps = encode_feature_matrix(df, process_columns, config)
    y = df[target_column].to_numpy(dtype=float)
    scale = df[config.scale_column].to_numpy(dtype=float)
    n_process = len(process_columns)

    finite = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(scale)
    n_dropped = int((~finite).sum())
    X, y, scale = X[finite], y[finite], scale[finite]
    scale = np.round(scale, 6)
    process_only = X[:, :n_process]

    if bounds is None:
        box = np.vstack([X.min(axis=0), X.max(axis=0)]) if len(X) else None
    else:
        box = np.asarray(bounds, dtype=float)

    unique_scales = np.unique(scale)
    if held_out_scales is not None:
        requested = set(np.round(np.asarray(list(held_out_scales), dtype=float), 6).tolist())
        unique_scales = np.array(sorted(set(unique_scales.tolist()) & requested))

    use_default_v0 = model_factory is None and candidate == "v0"
    effective_label = (
        candidate if (model_factory is None and candidate != "v0" and model_label == "v0_surrogate")
        else model_label
    )

    from kalos.core.evaluation import logo_report
    from kalos.core.surrogate import Surrogate

    pooled_logo: dict | None = (
        logo_report(X, y, scale, bounds=box, cat_dims=cat_dims or None)
        if use_default_v0 and held_out_scales is None
        else None
    )
    pooled_logo_skipped: str | None = (
        "held_out_scales restricts folds; pooled LOGO would require every fold"
        if held_out_scales is not None
        else None
    )

    per_scale: list[dict] = []
    all_pred: list[float] = []
    all_actual: list[float] = []
    all_naive_mean: list[float] = []
    all_naive_nn: list[float] = []
    all_direction: list[str] = []
    all_scale_l: list[float] = []

    for s in unique_scales:
        test_mask = scale == s
        train_mask = ~test_mask
        n_test = int(test_mask.sum())
        n_train = int(train_mask.sum())
        if n_train < 4 or n_test < 1:
            continue

        direction = _direction(float(s), scale[train_mask])

        assert box is not None
        if model_factory is not None:
            model = model_factory(names)
            model.fit(X[train_mask], y[train_mask], bounds=box)
            mean, _std = model.posterior(X[test_mask], observation_noise=True)
        elif candidate != "v0":
            cand = make_scale_candidate(candidate, names, cat_dims=cat_dims)
            cand.fit(X[train_mask], y[train_mask], bounds=box)
            mean, _std = cand.posterior(X[test_mask], observation_noise=True)
        else:
            surr = Surrogate()
            surr.fit(X[train_mask], y[train_mask], bounds=box, cat_dims=cat_dims or None)
            mean, _std = surr.posterior(X[test_mask], observation_noise=True)

        naive_mean_val = _naive_carry_small_scale_mean(y[train_mask], scale[train_mask])
        naive_mean_pred = np.full(n_test, naive_mean_val)
        naive_nn_pred = _naive_nearest_recipe(
            process_only[train_mask], y[train_mask], process_only[test_mask], cat_dims=cat_dims
        )

        actual = y[test_mask]
        scale_metrics = _bucket_metrics(mean, actual, naive_mean_pred, naive_nn_pred)
        per_scale.append({"scale_L": float(s), "direction": direction, **scale_metrics})

        all_pred.extend(np.asarray(mean).tolist())
        all_actual.extend(actual.tolist())
        all_naive_mean.extend(naive_mean_pred.tolist())
        all_naive_nn.extend(naive_nn_pred.tolist())
        all_direction.extend([direction] * n_test)
        all_scale_l.extend([float(s)] * n_test)

    pred_arr = np.asarray(all_pred)
    actual_arr = np.asarray(all_actual)
    naive_mean_arr = np.asarray(all_naive_mean)
    naive_nn_arr = np.asarray(all_naive_nn)
    direction_arr = np.asarray(all_direction)

    by_direction: dict[str, dict | None] = {}
    for label in ("extrapolate_up", "extrapolate_down", "interpolate"):
        mask = direction_arr == label
        by_direction[label] = (
            _bucket_metrics(pred_arr[mask], actual_arr[mask], naive_mean_arr[mask], naive_nn_arr[mask])
            if mask.any()
            else None
        )

    overall = _bucket_metrics(pred_arr, actual_arr, naive_mean_arr, naive_nn_arr)

    if held_out_scales is not None:
        pooled_logo = None
    elif pooled_logo is not None:
        pooled_logo = {**pooled_logo, "independent_crosscheck": True}
    else:
        pooled_logo = {
            "spearman": _spearman(pred_arr, actual_arr),
            "n_groups": len(unique_scales),
            "n_oof": len(pred_arr),
            "independent_crosscheck": False,
        }

    report = {
        "model": effective_label,
        "feature_names": names,
        "n_rows_used": len(X),
        "n_rows_dropped": n_dropped,
        "n_scales": len(unique_scales),
        "pooled_logo": pooled_logo,
        "per_scale": per_scale,
        "by_direction": by_direction,
        "overall": overall,
    }
    if pooled_logo_skipped is not None:
        report["pooled_logo_skipped"] = pooled_logo_skipped
    if include_oof:
        report["oof"] = {
            "scale_L": all_scale_l,
            "actual": all_actual,
            "pred": all_pred,
            "naive_mean_pred": all_naive_mean,
            "naive_nn_pred": all_naive_nn,
            "direction": all_direction,
        }
    return report


# --- CHO multi-scale synthetic benchmark fixture & harness (Days 31-60) ------ #

CHO_BENCHMARK_SCALES_L: tuple[float, ...] = (0.003, 0.25, 2.0, 10.0, 50.0)
CHO_BENCHMARK_CLONES: tuple[str, ...] = ("CHO-K1-Lead", "CHO-DG44-Backup", "CHO-GS-Alt")
CHO_BENCHMARK_DISCLAIMER = (
    "Realistic CHO multi-scale synthetic benchmark fixture (HT 3 mL / 250 mL -> "
    "2 L / 10 L / 50 L). Not live wet-lab runs."
)

_CHO_SCALE_SHIFT_GAIN: dict[float, tuple[float, float]] = {
    0.003: (0.85, 0.80),
    0.25: (1.00, 1.00),
    2.0: (1.12, 1.15),
    10.0: (1.18, 1.25),
    50.0: (1.22, 1.32),
}

_CHO_CLONE_OFFSET: dict[str, float] = {
    "CHO-K1-Lead": 0.90,
    "CHO-DG44-Backup": 0.35,
    "CHO-GS-Alt": -0.25,
}


def _cho_latent_titer(
    ph: float,
    temp_c: float,
    clone: str,
    scale_L: float,
) -> float:
    """Smooth nonlinear CHO process surface with consistent clone ranking and
    per-scale shift/gain across HT -> bench -> pilot scales."""
    process_signal = (
        2.8
        + 1.6 * float(np.exp(-((ph - 7.05) ** 2) / 0.03 - ((temp_c - 36.2) ** 2) / 1.2))
        + 0.35 * float(np.sin(2.5 * (ph - 6.8)))
        + _CHO_CLONE_OFFSET[clone]
    )
    gain, shift = _CHO_SCALE_SHIFT_GAIN[scale_L]
    return gain * process_signal + shift


def build_cho_multiscale_benchmark_fixture(
    *,
    seed: int = 20261201,
    n_replicates: int = 2,
    assay_noise_sd: float = 0.08,
) -> dict[str, Any]:
    """Build a realistic CHO multi-scale synthetic benchmark fixture spanning
    HT (3 mL / 0.003 L) and 250 mL (0.25 L) -> 2 L / 10 L / 50 L with replicate
    discipline (ICC >= 0.5). Explicitly synthetic; never live wet-lab data."""
    rng = np.random.default_rng(seed)
    recipe_grid = [
        (6.85, 35.5),
        (7.05, 36.2),
        (7.20, 36.8),
        (6.95, 37.2),
    ]
    rows: list[dict[str, Any]] = []
    for scale_L in CHO_BENCHMARK_SCALES_L:
        rpm_base = 380.0 if scale_L < 0.1 else (220.0 if scale_L < 1.0 else (160.0 if scale_L < 20.0 else 120.0))
        vvm = 0.05
        # Use all clones and recipes at HT/250 mL/2 L, and focused subset + verification
        # runs at 10 L and 50 L to mirror realistic CHO tech-transfer density.
        scale_recipes = recipe_grid if scale_L <= 2.0 else recipe_grid[:3]
        for clone in CHO_BENCHMARK_CLONES:
            for ph, temp in scale_recipes:
                airflow = round(float(scale_L * vvm), 6)
                for rep in range(n_replicates):
                    true_val = _cho_latent_titer(ph, temp, clone, scale_L)
                    titer = float(true_val + rng.normal(0.0, assay_noise_sd))
                    rows.append(
                        {
                            "scale_L": float(scale_L),
                            "volume_L": float(scale_L),
                            "scale_label": "HT_3mL" if scale_L < 0.01 else ("250mL" if scale_L < 1.0 else f"{int(scale_L)}L"),
                            "clone": clone,
                            "ph_setpoint": float(ph),
                            "temperature_C": float(temp),
                            "agitation_rpm": float(rpm_base),
                            "airflow_L_per_min": airflow,
                            "replicate_id": int(rep + 1),
                            "titer_g_per_L": round(titer, 4),
                        }
                    )

    df = pd.DataFrame(rows)
    process_columns = ["clone", "ph_setpoint", "temperature_C"]
    X, _names, _cat_dims, _cat_maps = encode_feature_matrix(df, process_columns)
    nr = noise_report(X, df["titer_g_per_L"].to_numpy(dtype=float))
    return {
        "df": df,
        "process_columns": process_columns,
        "target_column": "titer_g_per_L",
        "scales_L": list(CHO_BENCHMARK_SCALES_L),
        "clones": list(CHO_BENCHMARK_CLONES),
        "icc": float(nr["icc"]) if np.isfinite(nr["icc"]) else None,
        "noise_report": nr,
        "metadata": {
            "fixture_kind": "synthetic_cho_multiscale_benchmark",
            "is_synthetic_fixture": True,
            "wet_lab_verified": False,
            "seed": int(seed),
            "note": CHO_BENCHMARK_DISCLAIMER,
        },
    }


def run_cho_multiscale_benchmark(
    *,
    seed: int = 20261201,
    n_target_seed_runs: int = 4,
) -> dict[str, Any]:
    """Compare `MultiScaleTransferGP` (`"multi_scale_gp"`) vs `"v0"` on the
    synthetic CHO multi-scale benchmark fixture (HT 3 mL / 250 mL -> 2 L / 10 L / 50 L).

    Evaluates:
      1. Leave-one-scale-out cross-scale accuracy across all 5 scales.
      2. Few-shot target-scale transfer (`0.003..10 L` + `n_target_seed_runs` at
         `50 L` -> predicting held-out `50 L` verification batches with 90%
         prediction intervals).
    """
    fixture = build_cho_multiscale_benchmark_fixture(seed=seed)
    df = fixture["df"]
    process_cols = fixture["process_columns"]
    target_col = fixture["target_column"]

    logo_v0 = leave_one_scale_out_report(
        df, target_col, process_cols, candidate="v0", model_label="v0"
    )
    logo_msgp = leave_one_scale_out_report(
        df, target_col, process_cols, candidate="multi_scale_gp", model_label="multi_scale_gp"
    )

    # Few-shot 50 L transfer split: all <=10 L runs + `n_target_seed_runs` from 50 L
    # -> predict remaining held-out 50 L verification runs.
    small_df = df[df["scale_L"] < 50.0].copy()
    large_df = df[df["scale_L"] == 50.0].reset_index(drop=True)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(large_df))
    seed_idx = perm[:n_target_seed_runs]
    eval_idx = perm[n_target_seed_runs:]

    train_df = pd.concat([small_df, large_df.iloc[seed_idx]], ignore_index=True)
    test_df = large_df.iloc[eval_idx].reset_index(drop=True)

    X_all, _names, _cat_dims, _cat_maps = encode_feature_matrix(df, process_cols)
    wide_bounds = np.vstack([X_all.min(axis=0), X_all.max(axis=0)])

    results_by_candidate: dict[str, dict[str, Any]] = {}
    for cand in ("v0", "multi_scale_gp"):
        model = ScaleUpTransferModel(process_cols, target_col, candidate=cand)
        model.fit(train_df, bounds=wide_bounds)
        mean, std = model.predict(test_df, observation_noise=True)
        actual = test_df[target_col].to_numpy(dtype=float)
        mae = float(mean_absolute_error(actual, mean))
        rmse = float(np.sqrt(np.mean((actual - mean) ** 2)))
        rho = _spearman(mean, actual)
        z_90 = 1.6448536269514722
        lo_90 = mean - z_90 * std
        hi_90 = mean + z_90 * std
        cov_90 = float(np.mean((actual >= lo_90) & (actual <= hi_90)))
        results_by_candidate[cand] = {
            "mae": mae,
            "rmse": rmse,
            "spearman": rho,
            "coverage_90": cov_90,
            "n_test": len(test_df),
            "predictions": [
                {
                    "clone": str(row["clone"]),
                    "ph_setpoint": float(row["ph_setpoint"]),
                    "temperature_C": float(row["temperature_C"]),
                    "scale_L": float(row["scale_L"]),
                    "actual": float(act),
                    "pred": float(m),
                    "std": float(s),
                    "lo_90": float(lo),
                    "hi_90": float(hi),
                }
                for (_, row), act, m, s, lo, hi in zip(
                    test_df.iterrows(), actual, mean, std, lo_90, hi_90, strict=True
                )
            ],
        }

    return {
        "metadata": fixture["metadata"],
        "icc": fixture["icc"],
        "n_rows": len(df),
        "scales_L": fixture["scales_L"],
        "clones": fixture["clones"],
        "logo": {
            "v0": logo_v0,
            "multi_scale_gp": logo_msgp,
        },
        "target_50L_transfer": results_by_candidate,
    }


__all__ = [
    "CHO_BENCHMARK_CLONES",
    "CHO_BENCHMARK_DISCLAIMER",
    "CHO_BENCHMARK_SCALES_L",
    "build_cho_multiscale_benchmark_fixture",
    "leave_one_scale_out_report",
    "run_cho_multiscale_benchmark",
]
