"""The v0 scale-up transfer model.

ARCHITECTURE, stated once because it is the whole design decision: this is
NOT a new model class. It is `kalos.core.surrogate.Surrogate` (the same GP
every other part of kalos fits) trained on
`[process features, physics scale features]`, where the physics features
(`kalos.scale.features`) are the layer that is supposed to carry the
scale-dependent signal. Scale-up prediction is a FEATURE-ENGINEERING problem
here, not a new-architecture problem - the prior company's mistake was a
hardcoded slope with no mechanism; this module's answer is to give the
proven GP a mechanistic feature instead of inventing a new model to replace
it.

`ScaleUpTransferModel.fit(df_small_scales)` / `.predict(df_new_scale)` is the
public contract. Internally it:
  1. builds `[process_columns..., physics feature columns...]` via
     `build_feature_matrix` (this module) + `compute_scale_features`
     (`kalos.scale.features`);
  2. drops rows with a non-finite feature or target (no imputation - see
     `fit`'s docstring for what is dropped and how the count is reported);
  3. fits `Surrogate` on what remains.

BOUNDS AND EXTRAPOLATION. `Surrogate.fit` requires an explicit `(2, d)` bounds
box and internally sanitizes it via `sanitize_bounds` (this module does not
reimplement that logic - see `kalos.core.surrogate.sanitize_bounds`'s
docstring for what "sanitize" means: finite, non-degenerate, lower <= upper).
When `fit(bounds=None)` (the default), the box is the TRAINING data's own
min/max envelope - the same fallback `kalos.core.evaluation._oof` uses. For a
model that is only ever asked to interpolate, that default is fine. For
genuine scale-UP prediction - the product claim - the box almost certainly
does NOT include the target scale, since by construction `df_small_scales`
does not contain it. BoTorch's `Normalize` input transform does not clamp
inputs to the box; features outside `[0, 1]` after normalization are simply
passed through, and how well the GP extrapolates there is an honest empirical
question, not a guarantee - which is exactly what
`kalos.scale.evaluation.leave_one_scale_out_report`'s "extrapolate_up" bucket
measures. A caller who already knows the target scale range should pass an
explicit `bounds` spanning both the training and target scales (matching how
`kalos.core.evaluation._oof` fixes ONE box across every CV fold, train and
held-out alike, so the reported CV number describes the same normalization
the deployed model would use).

V1 CANDIDATES - MEASURED, NOT PROMOTED. `kalos.scale.candidates` has two
architectural fixes for v0's extrapolate-up ranking failure (a
physics-informed mean function, `PhysicsMeanSurrogate`; scale-as-fidelity,
`MultiFidelitySurrogate`), evaluated against v0 under
`leave_one_scale_out_report` on both the real `mab-scaleup-synthetic`
dataset and a harder synthetic dataset with a planted, strong recipe-x-scale
interaction (see this repo's v1 report for the full numbers). Neither
candidate cleared the promotion bar this module's `fit` uses to select a
default: on the real data, none of the three models' extrapolate-up
Spearman (v0 -0.7, `physics_mean` -0.4, `multi_fidelity` 0.0, all at n=5)
is distinguishable from a no-correlation null (exact permutation p >= 0.23
for every one of them - n=5 is simply too few points for a rank correlation
to be a measurement); v0 also posts the best extrapolate-up MAE of the
three. On the harder synthetic dataset - built specifically to check
whether the harness or these architectures can recover a genuine, strong
rank-crossing when one is actually present - all three, INCLUDING
unmodified v0, correctly recovered it (extrapolate-up Spearman ~0.86-0.89),
which is why this module's default stays v0: the real dataset's -0.7 reads
as evaluation noise on a weak-to-absent true recipe signal (see the v1
report's rank-crossing check: a pooled OLS F-test for a
feature-by-log-scale interaction across all 55 real rows is NOT significant,
F=0.92, p=0.44), not a v0 architecture failure the candidates fix - so
there was nothing here that clears "a measured extrapolate-up win that is
not within noise". Both candidates remain available, evidence attached,
behind the explicit `candidate` constructor parameter below.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from kalos.core.frontier.hierarchical_gp import MultiScaleTransferGP
from kalos.core.surrogate import Surrogate

from .candidates import (
    MultiFidelitySurrogate,
    PhysicsMeanSurrogate,
    ScaleCandidateModel,
)
from .features import (
    DEFAULT_GEOMETRY,
    DEFAULT_POWER_NUMBER,
    DEFAULT_VANT_RIET,
    PHYSICS_FEATURE_COLUMNS,
    SCALE_ONLY_FEATURE_COLUMNS,
    GeometryAssumptions,
    PowerNumberAssumption,
    VantRietParams,
    compute_scale_features,
)

_CATEGORICAL_COLUMN_NAMES = frozenset({"clone", "strain", "cell_line"})


@dataclass(frozen=True)
class ScaleFeatureConfig:
    """Column names + physics-proxy parameters for building the feature
    matrix. Bundles `kalos.scale.features.compute_scale_features`'s
    arguments so a caller states them once and reuses the same config for
    `fit`, `predict`, and the evaluation harness.

    `feature_set` (default `"physics"` - UNCHANGED default behavior):
    which physics columns `build_feature_matrix` appends after the process
    columns.
      - `"physics"` (default): `PHYSICS_FEATURE_COLUMNS`, exactly as
        before this field existed.
      - `"scale_only"`: `SCALE_ONLY_FEATURE_COLUMNS` - the two physics
        features computable from `scale_L` alone (`log_volume_ratio`,
        `hydrostatic_pressure_mmHg`), for a run sheet that does not record
        `agitation_rpm`/`airflow_L_per_min`. Choosing this explicitly, so
        those two features are never silently all-NaN (which the
        no-imputation `fit` contract would otherwise turn into "every row
        dropped" - see `kalos.scale.readout.build_readout`'s feature_set
        selection for the caller that actually picks this).

    `categorical_columns` (optional): column names in `process_columns`
    treated as categorical labels rather than continuous floats. Non-numeric
    string/object/categorical columns (such as `"clone"`) are also detected
    automatically.
    """

    scale_column: str = "scale_L"
    agitation_column: str = "agitation_rpm"
    airflow_column: str = "airflow_L_per_min"
    reference_scale_L: float = 1.0
    geometry: GeometryAssumptions = DEFAULT_GEOMETRY
    power: PowerNumberAssumption = DEFAULT_POWER_NUMBER
    kla_params: VantRietParams = DEFAULT_VANT_RIET
    feature_set: Literal["physics", "scale_only"] = "physics"
    categorical_columns: tuple[str, ...] = ()


DEFAULT_SCALE_FEATURE_CONFIG = ScaleFeatureConfig()


def _is_categorical_series(series: pd.Series, col_name: str, explicit: frozenset[str]) -> bool:
    if col_name in explicit:
        return True
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    if pd.api.types.is_numeric_dtype(series.dtype):
        return False
    # Non-numeric dtype (string, object, category): check if it holds text labels
    # (or is a known categorical column like `clone`).
    if col_name.lower() in _CATEGORICAL_COLUMN_NAMES:
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False
    return bool(
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or series.dtype == object
    )


def infer_categorical_columns(
    df: pd.DataFrame,
    process_columns: Sequence[str],
    config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
    *,
    category_maps: Mapping[str, Mapping[str, int]] | None = None,
) -> list[str]:
    """Identify which `process_columns` in `df` are categorical."""
    explicit = frozenset(config.categorical_columns) | frozenset(category_maps or ())
    return [col for col in process_columns if col in df.columns and _is_categorical_series(df[col], col, explicit)]


def _clean_category_label(val: object) -> str | None:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return None
    if pd.isna(val):  # type: ignore[call-overload]
        return None
    text = str(val).strip()
    return text if text else None


def build_category_maps(
    df: pd.DataFrame,
    categorical_columns: Sequence[str],
) -> dict[str, dict[str, int]]:
    """Build deterministic `{label: int_code}` vocabularies for each categorical column."""
    maps: dict[str, dict[str, int]] = {}
    for col in categorical_columns:
        if col not in df.columns:
            continue
        labels = sorted(
            {
                lbl
                for raw in df[col].tolist()
                if (lbl := _clean_category_label(raw)) is not None
            }
        )
        maps[col] = {lbl: idx for idx, lbl in enumerate(labels)}
    return maps


def encode_feature_matrix(
    df: pd.DataFrame,
    process_columns: Sequence[str],
    config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
    *,
    category_maps: Mapping[str, Mapping[str, int]] | None = None,
) -> tuple[NDArray[np.float64], list[str], list[int], dict[str, dict[str, int]]]:
    """Assemble `[process_columns..., physics feature columns...]` as `(X, names, cat_dims, cat_maps)`.

    Continuous columns are cast directly to float64 (identical to the pre-categorical
    path). Categorical columns (such as `clone`) are mapped to integer category codes
    (0..K-1) as float64, with missing/blank values mapped to `np.nan` so the
    no-imputation row-drop contract applies uniformly, and unseen labels at predict
    time mapped to `len(cat_map)` when `category_maps` is provided.
    """
    missing = [c for c in process_columns if c not in df.columns]
    if missing:
        raise KeyError(f"process_columns missing from df: {missing}")

    process_cols = list(process_columns)
    cat_cols = infer_categorical_columns(df, process_cols, config, category_maps=category_maps)
    cat_set = set(cat_cols)

    resolved_maps: dict[str, dict[str, int]] = {}
    if cat_cols:
        inferred = build_category_maps(df, [c for c in cat_cols if not category_maps or c not in category_maps])
        for col in cat_cols:
            if category_maps and col in category_maps:
                resolved_maps[col] = dict(category_maps[col])
            else:
                resolved_maps[col] = inferred.get(col, {})

    cat_dims: list[int] = [i for i, col in enumerate(process_cols) if col in cat_set]

    if not process_cols:
        process_arr = np.empty((len(df), 0), dtype=float)
    elif not cat_set:
        process_arr = df[process_cols].to_numpy(dtype=float)
    else:
        cols_arrays: list[NDArray[np.float64]] = []
        for col in process_cols:
            if col not in cat_set:
                cols_arrays.append(df[col].to_numpy(dtype=float).reshape(-1, 1))
            else:
                cmap = resolved_maps[col]
                unseen_code = float(len(cmap))
                encoded = np.empty(len(df), dtype=float)
                for r_i, raw in enumerate(df[col].tolist()):
                    lbl = _clean_category_label(raw)
                    if lbl is None:
                        encoded[r_i] = np.nan
                    else:
                        encoded[r_i] = float(cmap.get(lbl, unseen_code))
                cols_arrays.append(encoded.reshape(-1, 1))
        process_arr = np.hstack(cols_arrays)

    physics = compute_scale_features(
        df,
        scale_column=config.scale_column,
        agitation_column=config.agitation_column,
        airflow_column=config.airflow_column,
        reference_scale_L=config.reference_scale_L,
        geometry=config.geometry,
        power=config.power,
        kla_params=config.kla_params,
    )
    if config.feature_set == "scale_only":
        physics_columns: tuple[str, ...] = SCALE_ONLY_FEATURE_COLUMNS
        physics = physics[list(physics_columns)]
    else:
        physics_columns = PHYSICS_FEATURE_COLUMNS
    physics_arr = physics.to_numpy(dtype=float)

    X = np.hstack([process_arr, physics_arr])
    names = process_cols + list(physics_columns)
    return X, names, cat_dims, resolved_maps


def build_feature_matrix(
    df: pd.DataFrame,
    process_columns: Sequence[str],
    config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
    *,
    category_maps: Mapping[str, Mapping[str, int]] | None = None,
) -> tuple[NDArray[np.float64], list[str]]:
    """Assemble `[process_columns..., physics feature columns...]` as a plain
    `(n, d)` float array, plus the matching column names in the same order.

    Raises `KeyError` up front, naming every missing column at once, if any
    `process_columns` entry is not in `df`.
    """
    X, names, _cat_dims, _cat_maps = encode_feature_matrix(
        df, process_columns, config, category_maps=category_maps
    )
    return X, names


_PURE_SCALE_PHYSICS_COLUMNS = frozenset({"log_volume_ratio", "hydrostatic_pressure_mmHg"})


class MultiScaleTransferGPSurrogate:
    """Adapter wiring `kalos.core.frontier.hierarchical_gp.MultiScaleTransferGP`
    into the `ScaleCandidateModel` protocol used by `ScaleUpTransferModel` and
    `leave_one_scale_out_report`.

    Splits each row into:
      - discrete scale label (`log_volume_ratio` rounded to 6 decimals), and
      - spatial/process/operating features (expanding any categorical `cat_dims`
        such as `clone` into one-hot columns for the Matern-5/2 ARD kernel).

    For scales seen during `fit()`, queries `MultiScaleTransferGP.posterior`
    directly at `target_scale`. For unseen scales (e.g. leave-one-scale-out),
    interpolates between bracketing seen scales or extrapolates from the nearest
    seen scale with a linear-in-log-volume baseline adjustment.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        cat_dims: Sequence[int] | None = None,
        scale_feature_name: str = "log_volume_ratio",
        rank: int = 2,
        seed: int = 0,
        n_restarts: int = 5,
    ) -> None:
        self.feature_names = list(feature_names)
        if scale_feature_name not in self.feature_names:
            raise KeyError(f"scale_feature_name {scale_feature_name!r} not in feature_names")
        self.scale_feature_name = scale_feature_name
        self._scale_idx = self.feature_names.index(scale_feature_name)
        self.cat_dims = sorted({int(i) for i in (cat_dims or ())})
        self.rank = int(rank)
        self.seed = int(seed)
        self.n_restarts = int(n_restarts)

        # Exclude pure-scale columns from spatial kernel inputs when other features
        # exist so identical recipes/clones across scales correlate directly via B.
        non_pure = [
            i
            for i, name in enumerate(self.feature_names)
            if name not in _PURE_SCALE_PHYSICS_COLUMNS and i not in self.cat_dims
        ]
        if not non_pure and not self.cat_dims:
            non_pure = [i for i in range(len(self.feature_names)) if i != self._scale_idx]
        if not non_pure and not self.cat_dims:
            non_pure = list(range(len(self.feature_names)))
        self._cont_indices = non_pure

        self._cat_codes: dict[int, list[int]] = {}
        self._tgp: MultiScaleTransferGP | None = None
        self._seen_scales: list[tuple[float, str]] = []
        self._seen_baselines: list[float] = []
        self._trend_slope: float = 0.0
        self._fallback_std: float = 1.0

    @staticmethod
    def _scale_key(log_vol: float) -> str:
        return f"{round(float(log_vol), 6):.6f}"

    def _transform_spatial(self, Xa: NDArray[np.float64]) -> NDArray[np.float64]:
        parts: list[NDArray[np.float64]] = []
        if self._cont_indices:
            parts.append(Xa[:, self._cont_indices])
        for c_dim in self.cat_dims:
            codes = self._cat_codes[c_dim]
            col = np.rint(Xa[:, c_dim]).astype(int)
            onehot = np.zeros((Xa.shape[0], len(codes)), dtype=np.float64)
            for j, code in enumerate(codes):
                onehot[:, j] = (col == code).astype(np.float64)
            parts.append(onehot)
        if not parts:
            return np.ones((Xa.shape[0], 1), dtype=np.float64)
        return np.hstack(parts)

    def _spatial_bounds(self, bounds: ArrayLike, X_spatial: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(bounds, dtype=np.float64)
        lower_parts: list[NDArray[np.float64]] = []
        upper_parts: list[NDArray[np.float64]] = []
        if self._cont_indices:
            lower_parts.append(arr[0, self._cont_indices])
            upper_parts.append(arr[1, self._cont_indices])
        for c_dim in self.cat_dims:
            k = len(self._cat_codes[c_dim])
            lower_parts.append(np.zeros(k, dtype=np.float64))
            upper_parts.append(np.ones(k, dtype=np.float64))
        if not lower_parts:
            return np.vstack([X_spatial.min(axis=0), X_spatial.max(axis=0)])
        return np.vstack([np.concatenate(lower_parts), np.concatenate(upper_parts)])

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        bounds: ArrayLike,
        noise: ArrayLike | float | None = None,
    ) -> MultiScaleTransferGPSurrogate:
        del noise  # MultiScaleTransferGP estimates per-scale noise via MLL.
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64).reshape(-1)
        if Xa.ndim != 2 or Xa.shape[0] == 0 or Xa.shape[1] != len(self.feature_names):
            raise ValueError(
                f"X must have shape (n, {len(self.feature_names)}) with n >= 1"
            )
        if Xa.shape[0] != ya.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if not np.isfinite(Xa).all() or not np.isfinite(ya).all():
            raise ValueError("X and y must be finite (no NaN/inf)")

        self._cat_codes = {
            c_dim: sorted({int(round(v)) for v in Xa[:, c_dim].tolist()})
            for c_dim in self.cat_dims
        }
        X_spatial = self._transform_spatial(Xa)
        spatial_bounds = self._spatial_bounds(bounds, X_spatial)

        log_vols = Xa[:, self._scale_idx]
        scale_keys = [self._scale_key(v) for v in log_vols]

        tgp = MultiScaleTransferGP()
        tgp.fit(
            X_spatial,
            ya,
            scale_keys,
            spatial_bounds,
            rank=self.rank,
            seed=self.seed,
            n_restarts=self.n_restarts,
        )
        self._tgp = tgp

        # Record sorted (log_vol, key) and per-scale GLS baselines for unseen-scale bridge.
        key_to_vol: dict[str, float] = {}
        for v, k in zip(log_vols.tolist(), scale_keys, strict=True):
            key_to_vol[k] = round(float(v), 6)

        assert tgp._scale_shift is not None and tgp._scale_factor is not None and tgp._c_hat is not None
        seen_pairs: list[tuple[float, str, float]] = []
        for idx, s_name in enumerate(tgp._scale_names):
            base = float(tgp._scale_shift[idx] + tgp._scale_factor[idx] * tgp._c_hat[idx])
            seen_pairs.append((key_to_vol[s_name], s_name, base))
        seen_pairs.sort(key=lambda t: t[0])

        self._seen_scales = [(v, k) for v, k, _ in seen_pairs]
        self._seen_baselines = [b for _, _, b in seen_pairs]
        if len(seen_pairs) >= 2:
            vs = np.array([v for v, _, _ in seen_pairs], dtype=np.float64)
            bs = np.array([b for _, _, b in seen_pairs], dtype=np.float64)
            v_centered = vs - float(np.mean(vs))
            denom = float(np.dot(v_centered, v_centered))
            self._trend_slope = float(np.dot(v_centered, bs - float(np.mean(bs))) / denom) if denom > 0 else 0.0
        else:
            self._trend_slope = 0.0
        y_std = float(np.std(ya, ddof=0))
        self._fallback_std = y_std if y_std > 1e-6 else 1.0
        return self

    def posterior(
        self,
        X: ArrayLike,
        *,
        observation_noise: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self._tgp is None:
            raise RuntimeError("call fit() before posterior()")
        Xa = np.asarray(X, dtype=np.float64)
        if Xa.ndim == 1:
            Xa = Xa.reshape(1, -1)
        m = Xa.shape[0]
        mean_out = np.full(m, np.nan, dtype=np.float64)
        std_out = np.full(m, np.nan, dtype=np.float64)
        if m == 0:
            return mean_out, std_out

        finite_mask = np.isfinite(Xa).all(axis=1)
        if not finite_mask.any():
            return mean_out, std_out

        X_fin = Xa[finite_mask]
        X_spatial = self._transform_spatial(X_fin)
        log_vols = X_fin[:, self._scale_idx]

        sub_mean = np.empty(len(X_fin), dtype=np.float64)
        sub_std = np.empty(len(X_fin), dtype=np.float64)

        grouped: dict[float, list[int]] = {}
        for pos, v in enumerate(log_vols.tolist()):
            grouped.setdefault(round(float(v), 6), []).append(pos)

        seen_vols = [v for v, _ in self._seen_scales]
        for lv, idxs in grouped.items():
            idx_arr = np.asarray(idxs, dtype=int)
            Xq = X_spatial[idx_arr]
            key = self._scale_key(lv)
            if key in self._tgp._scale_to_idx:
                mu_s, sd_s = self._tgp.posterior(Xq, target_scale=key, observation_noise=observation_noise)
                sub_mean[idx_arr] = mu_s
                sub_std[idx_arr] = sd_s
                continue

            # Unseen scale: bracket-interpolate if inside seen range, else
            # nearest-scale spatial residual + linear-in-log-volume trend shift.
            if len(seen_vols) >= 2 and seen_vols[0] < lv < seen_vols[-1]:
                pos_hi = int(np.searchsorted(seen_vols, lv, side="right"))
                pos_lo = pos_hi - 1
                v_lo, k_lo = self._seen_scales[pos_lo]
                v_hi, k_hi = self._seen_scales[pos_hi]
                w = (lv - v_lo) / max(v_hi - v_lo, 1e-12)
                mu_lo, sd_lo = self._tgp.posterior(Xq, target_scale=k_lo, observation_noise=observation_noise)
                mu_hi, sd_hi = self._tgp.posterior(Xq, target_scale=k_hi, observation_noise=observation_noise)
                sub_mean[idx_arr] = (1.0 - w) * mu_lo + w * mu_hi
                sub_std[idx_arr] = np.sqrt(((1.0 - w) * sd_lo) ** 2 + (w * sd_hi) ** 2)
            else:
                nearest_idx = int(np.argmin([abs(v - lv) for v in seen_vols]))
                v_near, k_near = self._seen_scales[nearest_idx]
                mu_near, sd_near = self._tgp.posterior(
                    Xq, target_scale=k_near, observation_noise=observation_noise
                )
                shift = self._trend_slope * (lv - v_near)
                sub_mean[idx_arr] = mu_near + shift
                sub_std[idx_arr] = sd_near

        mean_out[finite_mask] = sub_mean
        std_out[finite_mask] = sub_std
        return mean_out, std_out

    @property
    def transfer_correlation_matrix(self) -> tuple[list[str], NDArray[np.float64]]:
        if self._tgp is None:
            raise RuntimeError("call fit() before accessing transfer_correlation_matrix")
        return self._tgp.transfer_correlation_matrix()


_CANDIDATE_FACTORIES: dict[str, Callable[[list[str]], ScaleCandidateModel] | None] = {
    "v0": None,  # unchanged: `Surrogate()` directly, no `kalos.scale.candidates` involved.
    "physics_mean": lambda names: PhysicsMeanSurrogate(names),
    "multi_fidelity": lambda names: MultiFidelitySurrogate(names),
    "multi_scale_gp": lambda names: MultiScaleTransferGPSurrogate(names),
}


def make_scale_candidate(
    candidate: str,
    feature_names: list[str],
    *,
    cat_dims: Sequence[int] | None = None,
) -> ScaleCandidateModel:
    """Instantiate a `ScaleCandidateModel` by candidate name (excluding `"v0"`)."""
    if candidate not in _CANDIDATE_FACTORIES:
        raise ValueError(
            f"candidate must be one of {sorted(_CANDIDATE_FACTORIES)}, got {candidate!r}"
        )
    if candidate == "v0":
        raise ValueError("use Surrogate() directly for candidate 'v0'")
    if candidate == "multi_scale_gp":
        return MultiScaleTransferGPSurrogate(feature_names, cat_dims=cat_dims)
    factory = _CANDIDATE_FACTORIES[candidate]
    assert factory is not None
    return factory(feature_names)


class ScaleUpTransferModel:
    """Predict a target KPI at a new scale from small-scale observations.

    See the module docstring for the architecture (a `Surrogate` GP over
    process + physics-scale features) and the bounds/extrapolation caveat.
    """

    def __init__(
        self,
        process_columns: Sequence[str],
        target_column: str,
        config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
        *,
        candidate: str = "v0",
    ) -> None:
        """`candidate` (optional, default `"v0"` - UNCHANGED default
        behavior): selects which model `fit` builds.

          - `"v0"` (default): `kalos.core.surrogate.Surrogate` directly,
            exactly as before this parameter existed.
          - `"physics_mean"`: `kalos.scale.candidates.PhysicsMeanSurrogate`.
          - `"multi_fidelity"`: `kalos.scale.candidates.MultiFidelitySurrogate`.
          - `"multi_scale_gp"`: `MultiScaleTransferGPSurrogate` (wrapping
            `kalos.core.frontier.hierarchical_gp.MultiScaleTransferGP`).

        Raises `ValueError` for any other value, naming the valid choices.
        """
        if candidate not in _CANDIDATE_FACTORIES:
            raise ValueError(
                f"candidate must be one of {sorted(_CANDIDATE_FACTORIES)}, got {candidate!r}"
            )
        self.process_columns = list(process_columns)
        self.target_column = target_column
        self.config = config
        self.candidate = candidate
        self.feature_names: list[str] | None = None
        self.bounds_: NDArray[np.float64] | None = None
        self.n_dropped_rows_: int = 0
        self.cat_dims_: list[int] = []
        self.category_maps_: dict[str, dict[str, int]] = {}
        self._surrogate: Surrogate | ScaleCandidateModel | None = None

    def fit(
        self,
        df_small_scales: pd.DataFrame,
        *,
        bounds: ArrayLike | None = None,
        noise: ArrayLike | float | None = None,
    ) -> ScaleUpTransferModel:
        """Fit on `df_small_scales`. Rows with a non-finite process column,
        physics feature, or target value are DROPPED, not imputed; the dropped
        count is recorded on `self.n_dropped_rows_` after the call.

        `bounds` (optional): passed straight through to the underlying surrogate's
        `fit`, which sanitizes it (`sanitize_bounds`). Defaults to the (post-drop)
        training data's own min/max per feature when omitted.

        `noise` (optional): forwarded to `Surrogate.fit` unchanged.

        Raises `ValueError` if no rows survive the drop.
        """
        X, names, cat_dims, cat_maps = encode_feature_matrix(
            df_small_scales, self.process_columns, self.config
        )
        y = df_small_scales[self.target_column].to_numpy(dtype=float)
        finite = np.isfinite(X).all(axis=1) & np.isfinite(y)
        self.n_dropped_rows_ = int((~finite).sum())
        X_clean, y_clean = X[finite], y[finite]
        if X_clean.shape[0] == 0:
            raise ValueError(
                "no finite rows remain after dropping non-finite process/physics "
                "features or target values - nothing to fit"
            )

        if bounds is None:
            box = np.vstack([X_clean.min(axis=0), X_clean.max(axis=0)])
        else:
            box = np.asarray(bounds, dtype=float)

        if self.candidate == "v0":
            surrogate = Surrogate()
            self._surrogate = surrogate.fit(
                X_clean,
                y_clean,
                bounds=box,
                noise=noise,
                cat_dims=cat_dims or None,
            )
        else:
            cand = make_scale_candidate(self.candidate, names, cat_dims=cat_dims)
            self._surrogate = cand.fit(X_clean, y_clean, bounds=box, noise=noise)
        self.feature_names = names
        self.bounds_ = box
        self.cat_dims_ = cat_dims
        self.category_maps_ = cat_maps
        return self

    def predict(
        self, df_new_scale: pd.DataFrame, *, observation_noise: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict the target at `df_new_scale`. Returns `(mean, std)` in the
        target's original units."""
        if self._surrogate is None or self.feature_names is None:
            raise RuntimeError("call fit() before predict()")
        X, names = build_feature_matrix(
            df_new_scale,
            self.process_columns,
            self.config,
            category_maps=self.category_maps_,
        )
        assert names == self.feature_names, "feature layout changed between fit() and predict()"
        return self._surrogate.posterior(X, observation_noise=observation_noise)


__all__ = [
    "DEFAULT_SCALE_FEATURE_CONFIG",
    "MultiScaleTransferGPSurrogate",
    "ScaleFeatureConfig",
    "ScaleUpTransferModel",
    "build_category_maps",
    "build_feature_matrix",
    "encode_feature_matrix",
    "infer_categorical_columns",
    "make_scale_candidate",
]
