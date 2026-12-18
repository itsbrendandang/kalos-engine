"""The transparent decision layer: turn validation evidence into one of four
states, with every check listed.

States (precedence top to bottom):

``refused``                the inputs are invalid, non-finite or contradictory
                           (length mismatch, NaN/inf, sd <= 0, a constant target,
                           rows on both sides of a split). Nothing is judged.
``insufficient_evidence``  inputs are valid but there are too few points or
                           groups to judge. Maps to the existing ``not_judged``.
``exploratory``            judged, and at least one check failed.
``reliable``               judged, and every judged check passed.

"reliable" is an empirical statement about held-out predictions on data like
the validation data. It is NOT a guarantee for points chosen adaptively by an
optimizer (see ``kalos.reliability.conformal`` and docs/uncertainty_and_validation.md).

No threshold is hidden: ``ReliabilityConfig`` holds them all, and each
``Reason`` records the metric, its value, the threshold used and whether it
passed (``None`` = not judged).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm, spearmanr

from kalos.core.gates import PromotionResult
from kalos.util.trust_vocabulary import (
    EXPLORATORY,
    INSUFFICIENT_EVIDENCE,
    NOT_JUDGED,
    REFUSED,
    RELIABLE,
)

from . import metrics as M
from .validation import CVResult

State = Literal["reliable", "exploratory", "insufficient_evidence", "refused"]
Kind = Literal["input", "evidence", "check"]

STATES: tuple[State, ...] = (RELIABLE, EXPLORATORY, INSUFFICIENT_EVIDENCE, REFUSED)
_GATE_STATUS = {RELIABLE: "passed", EXPLORATORY: "failed",
                INSUFFICIENT_EVIDENCE: NOT_JUDGED, REFUSED: REFUSED}


@dataclass(frozen=True)
class ReliabilityConfig:
    """Thresholds of the decision layer. Rationale in docs/uncertainty_and_validation.md.

    min_points: fewest held-out predictions to judge anything (20, the same
        floor ``GatesConfig.min_ece_n`` uses: below it calibration numbers are
        dominated by sampling noise).
    min_groups: fewest distinct groups when the caller reports ``n_groups`` (5:
        one group per fold of a 5-fold grouped CV).
    min_spearman: floor on Spearman(mean, y) (0.20, equal to ``GatesConfig.min_spearman``).
    require_spearman_ci_above_zero: also require the Fisher-z lower confidence
        bound of Spearman to exceed 0, so a 0.25 from 20 points does not pass.
    coverage_confidence: level of the Wilson interval on empirical coverage (0.95).
    coverage_tolerance: practical margin added to the Wilson interval (0.03):
        coverage passes when ``nominal`` lies in ``[ci_low - tol, ci_high + tol]``.
        Without it a large n would fail a 0.5-point deviation nobody cares about.
    flag_overcoverage: treat intervals that are too WIDE (Wilson lower bound
        above nominal + tol) as a failed check too (True: a "90%" band that
        covers 100% is not a 90% band and misprices experiments).
    max_ece: ceiling on the central-interval ECE (0.10). The threshold actually
        applied is ``max(max_ece, ece_null_quantile(n, q=ece_null_q))`` so a
        perfectly calibrated model is not failed by sampling noise at small n.
    ece_null_q: quantile of the calibrated-model ECE null used above (0.95).
    max_extrapolation_fraction: largest share of query points flagged as
        extrapolation (0.20).
    max_shift_auc: largest domain-classifier AUC between training and new
        inputs (0.75; 0.5 = indistinguishable).
    max_outlier_fraction: largest share of held-out points with a robust
        |z| above the outlier cut (0.10).
    """

    min_points: int = 20
    min_groups: int = 5
    min_spearman: float = 0.20
    require_spearman_ci_above_zero: bool = True
    coverage_confidence: float = 0.95
    coverage_tolerance: float = 0.03
    flag_overcoverage: bool = True
    max_ece: float = 0.10
    ece_null_q: float = 0.95
    max_extrapolation_fraction: float = 0.20
    max_shift_auc: float = 0.75
    max_outlier_fraction: float = 0.10

    def __post_init__(self) -> None:
        if self.min_points < 4:
            raise ValueError("min_points must be >= 4 (Spearman's Fisher interval needs n > 3)")
        if self.min_groups < 2:
            raise ValueError("min_groups must be >= 2")
        for name in ("coverage_confidence", "ece_null_q"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie strictly between 0 and 1")
        for name in ("coverage_tolerance", "max_ece", "max_extrapolation_fraction", "max_outlier_fraction"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0.5 <= self.max_shift_auc <= 1.0:
            raise ValueError("max_shift_auc must lie in [0.5, 1]")


@dataclass(frozen=True)
class Reason:
    """One check. ``passed`` is True, False, or None (not judged).

    ``kind`` says what a failure means: ``input`` -> refused, ``evidence`` ->
    insufficient_evidence, ``check`` -> exploratory.
    """

    code: str
    message: str
    metric: str | None = None
    value: float | None = None
    threshold: float | None = None
    passed: bool | None = None
    kind: Kind = "check"
    fix: str = ""


def _json_safe(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_json_safe(x) for x in v.tolist()]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if v is None or isinstance(v, str):
        return v
    return str(v)


@dataclass
class ReliabilityDecision:
    state: State
    reasons: list[Reason] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    actionable_fix: str = ""

    @property
    def failed(self) -> list[Reason]:
        return [r for r in self.reasons if r.passed is False]

    @property
    def not_judged(self) -> list[Reason]:
        return [r for r in self.reasons if r.passed is None]

    @property
    def gate_status(self) -> str:
        """The nearest ``kalos.core.gates`` vocabulary: ``passed`` / ``failed``
        / ``not_judged`` / ``refused``."""
        return _GATE_STATUS[self.state]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (non-finite floats become ``null``)."""
        return _json_safe({
            "state": self.state, "gate_status": self.gate_status,
            "reasons": [asdict(r) for r in self.reasons],
            "metrics": self.metrics, "actionable_fix": self.actionable_fix,
        })

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReliabilityDecision:
        if d.get("state") not in STATES:
            raise ValueError(f"unknown state {d.get('state')!r}")
        return cls(state=d["state"], reasons=[Reason(**r) for r in d.get("reasons", [])],
                   metrics=dict(d.get("metrics", {})), actionable_fix=str(d.get("actionable_fix", "")))


def _state_of(reasons: list[Reason]) -> State:
    failed = {r.kind for r in reasons if r.passed is False}
    if "input" in failed:
        return REFUSED
    if "evidence" in failed:
        return INSUFFICIENT_EVIDENCE
    if "check" in failed:
        return EXPLORATORY
    return RELIABLE


def _finalize(reasons: list[Reason], metrics: dict[str, Any]) -> ReliabilityDecision:
    state = _state_of(reasons)
    decisive = {REFUSED: "input", INSUFFICIENT_EVIDENCE: "evidence", EXPLORATORY: "check"}.get(state)
    fixes = [r.fix for r in reasons if r.passed is False and r.kind == decisive and r.fix]
    fix = " ".join(dict.fromkeys(fixes)) if fixes else (
        "No action needed. This verdict covers predictions on data like the validation data; "
        "re-validate as measurements accrue." if state == "reliable" else "")
    return ReliabilityDecision(state=state, reasons=reasons, metrics=metrics, actionable_fix=fix)


def _refuse(code: str, message: str, fix: str, metrics: dict[str, Any] | None = None) -> ReliabilityDecision:
    return _finalize([Reason(code=code, message=message, passed=False, kind="input", fix=fix)], metrics or {})


def _validate(y_true: ArrayLike, mean: ArrayLike, std: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray] | ReliabilityDecision:
    arrays: dict[str, np.ndarray] = {}
    for name, raw in (("y_true", y_true), ("mean", mean), ("std", std)):
        try:
            a = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            return _refuse("not_numeric", f"{name} is not numeric.",
                           f"Pass {name} as numbers; report unreadable or below-LOD cells upstream instead of text.")
        if a.ndim == 2 and 1 in a.shape:
            a = a.reshape(-1)
        if a.ndim != 1:
            return _refuse("not_one_dimensional", f"{name} has shape {a.shape}; a one-dimensional array is required.",
                           "Assess one target at a time.")
        arrays[name] = a
    sizes = {k: int(v.size) for k, v in arrays.items()}
    if len(set(sizes.values())) != 1:
        return _refuse("length_mismatch", f"y_true, mean and std have different lengths: {sizes}.",
                       "Pass one prediction (mean and std) per held-out observation.", {"lengths": sizes})
    for name, a in arrays.items():
        bad = int((~np.isfinite(a)).sum())
        if bad:
            return _refuse("non_finite_input", f"{name} has {bad} non-finite value(s) (NaN or inf).",
                           f"Remove or fix the non-finite {name} entries at their source; they are not imputed here.",
                           {"n": sizes[name], f"n_non_finite_{name}": bad})
    y, mu, sd = arrays["y_true"], arrays["mean"], arrays["std"]
    if y.size and (sd <= 0).any():
        return _refuse("non_positive_std", f"std has {int((sd <= 0).sum())} value(s) <= 0.",
                       "Pass the predictive standard deviation of a new measurement (strictly positive).",
                       {"n": int(y.size)})
    if y.size >= 2 and float(np.ptp(y)) == 0.0:
        return _refuse("constant_target", "y_true is constant, so neither ranking nor calibration can be judged.",
                       "Validate on held-out observations whose measured values differ.", {"n": int(y.size)})
    return y, mu, sd


def _extrapolation_fraction(extrapolation: Any) -> float | None:
    if extrapolation is None:
        return None
    if isinstance(extrapolation, dict):
        v = extrapolation.get("fraction_flagged")
    else:
        v = extrapolation
    if v is None:
        return None
    f = float(v)
    if not (math.isfinite(f) and 0.0 <= f <= 1.0):
        raise ValueError("extrapolation must be a fraction in [0, 1] or the dict from extrapolation_score")
    return f


def assess_predictions(
    y_true: ArrayLike, mean: ArrayLike, std: ArrayLike, *, coverage: float = 0.9,
    n_groups: int | None = None, extrapolation: Any = None, config: ReliabilityConfig | None = None,
) -> ReliabilityDecision:
    """Judge held-out Gaussian predictions ``N(mean, std^2)`` against ``y_true``.

    ``std`` is the predictive sd of a new measurement (latent + noise).
    ``n_groups`` is the number of distinct groups behind the held-out points
    (omit when ungrouped). ``extrapolation`` is a fraction in [0, 1] or the dict
    returned by ``diagnostics.extrapolation_score`` for the points the model
    will be used on.

    Checks, each listed in ``reasons`` whatever its outcome:
      inputs_valid (input) - same length, finite, std > 0, non-constant target;
      min_points, min_groups (evidence);
      rank_skill - Spearman(mean, y) >= ``min_spearman``;
      rank_skill_ci - lower bound of the Fisher-z interval, ``tanh(atanh(r) -
        z * sqrt(1.06 / (n - 3)))``, > 0;
      coverage_not_below_nominal / coverage_not_above_nominal - the Wilson
        interval (widened by ``coverage_tolerance``) of the empirical coverage
        of ``mean +/- z*std`` reaches / does not exceed ``coverage``;
      calibration_ece - ECE <= max(``max_ece``, calibrated-model null quantile at n);
      extrapolation - flagged fraction <= ``max_extrapolation_fraction``.

    When evidence is insufficient the checks are still computed where possible
    and reported with ``passed=None`` (not judged). The Wilson and Fisher
    intervals assume independent points; grouped or adaptively sampled points
    make them optimistic.
    """
    cfg = config or ReliabilityConfig()
    if not 0.0 < float(coverage) < 1.0:
        raise ValueError("coverage must lie strictly between 0 and 1")
    if n_groups is not None and n_groups < 0:
        raise ValueError("n_groups must be non-negative")
    frac_ext = _extrapolation_fraction(extrapolation)
    checked = _validate(y_true, mean, std)
    if isinstance(checked, ReliabilityDecision):
        return checked
    y, mu, sd = checked
    n = int(y.size)
    metrics: dict[str, Any] = {"n": n, "n_groups": n_groups, "nominal_coverage": float(coverage)}
    reasons: list[Reason] = [Reason("inputs_valid", "Inputs are the same length, finite, with positive std.",
                                    passed=True, kind="input")]

    enough_n = n >= cfg.min_points
    reasons.append(Reason(
        "min_points", f"{n} held-out prediction(s); at least {cfg.min_points} are needed to judge.",
        metric="n", value=float(n), threshold=float(cfg.min_points), passed=enough_n, kind="evidence",
        fix=f"Collect at least {cfg.min_points} held-out predictions (currently {n})."))
    if n_groups is None:
        enough_g = True
        reasons.append(Reason("min_groups", "Number of groups not provided; not judged.",
                              metric="n_groups", threshold=float(cfg.min_groups), passed=None, kind="evidence"))
    else:
        enough_g = n_groups >= cfg.min_groups
        reasons.append(Reason(
            "min_groups", f"{n_groups} distinct group(s); at least {cfg.min_groups} are needed to judge.",
            metric="n_groups", value=float(n_groups), threshold=float(cfg.min_groups), passed=enough_g,
            kind="evidence", fix=f"Add data from more distinct groups (have {n_groups}, need {cfg.min_groups})."))
    judged = enough_n and enough_g

    def verdict(ok: bool) -> bool | None:
        return bool(ok) if judged else None

    # --- ranking skill -------------------------------------------------------
    rho: float | None = None
    rho_lo: float | None = None
    if n >= 2 and float(np.ptp(mu)) > 0.0:
        rho = float(spearmanr(mu, y).statistic)
        if n > 3 and abs(rho) < 1.0:
            z = float(norm.ppf(0.5 + cfg.coverage_confidence / 2.0))
            rho_lo = float(np.tanh(np.arctanh(rho) - z * math.sqrt(1.06 / (n - 3))))
        elif n > 3:
            rho_lo = rho
    metrics.update(spearman=rho, spearman_ci_low=rho_lo)
    reasons.append(Reason(
        "rank_skill",
        ("Spearman rank correlation between prediction and measurement."
         if rho is not None else "Predictions are constant (or n < 2): rank skill cannot be measured; fails closed."),
        metric="spearman", value=rho, threshold=cfg.min_spearman,
        passed=verdict(rho is not None and rho >= cfg.min_spearman),
        fix="The model does not rank held-out runs well enough; add informative runs or revisit the features."))
    if cfg.require_spearman_ci_above_zero:
        reasons.append(Reason(
            "rank_skill_ci", "Lower Fisher-z confidence bound of Spearman must exceed 0.",
            metric="spearman_ci_low", value=rho_lo, threshold=0.0,
            passed=verdict(rho_lo is not None and rho_lo > 0.0),
            fix="Rank skill is not distinguishable from zero at this sample size; collect more held-out runs."))

    # --- interval coverage ---------------------------------------------------
    if n >= 1:
        lo, hi = M.gaussian_interval(mu, sd, coverage)
        cov = M.coverage_with_ci(y, lo, hi, confidence=cfg.coverage_confidence)
        metrics.update(
            coverage=cov["coverage"], coverage_ci_low=cov["ci_low"], coverage_ci_high=cov["ci_high"],
            mean_interval_width=M.mean_interval_width(lo, hi),
            interval_score=M.interval_score(y, lo, hi, 1.0 - coverage),
            gaussian_nll=M.gaussian_nll(y, mu, sd), sharpness=M.sharpness(sd),
            rmse=float(np.sqrt(np.mean((y - mu) ** 2))),
            mean_standardized_residual=float(np.mean((y - mu) / sd)),
            std_standardized_residual=float(np.std((y - mu) / sd)),
        )
        tol = cfg.coverage_tolerance
        reasons.append(Reason(
            "coverage_not_below_nominal",
            f"Upper Wilson bound (+{tol:g}) of empirical coverage must reach the nominal {coverage:g}.",
            metric="coverage_ci_high", value=cov["ci_high"], threshold=float(coverage) - tol,
            passed=verdict(cov["ci_high"] + tol >= coverage),
            fix="Intervals are too narrow (overconfident): recalibrate, e.g. normalised conformal on held-out scores."))
        if cfg.flag_overcoverage:
            reasons.append(Reason(
                "coverage_not_above_nominal",
                f"Lower Wilson bound (-{tol:g}) of empirical coverage must not exceed the nominal {coverage:g}.",
                metric="coverage_ci_low", value=cov["ci_low"], threshold=float(coverage) + tol,
                passed=verdict(cov["ci_low"] - tol <= coverage),
                fix="Intervals are too wide (underconfident): the stated level overstates the uncertainty; recalibrate."))
        ece = M.expected_calibration_error(y, mu, sd)
        null = M.ece_null_quantile(n, q=cfg.ece_null_q)
        thr = max(cfg.max_ece, null)
        metrics.update(ece=ece, ece_null_quantile=null, ece_threshold=thr)
        reasons.append(Reason(
            "calibration_ece",
            "Central-interval ECE vs max(max_ece, sampling-noise quantile of a calibrated model at this n).",
            metric="ece", value=ece, threshold=thr, passed=verdict(ece <= thr),
            fix="Predicted sd does not match the size of held-out errors across levels; recalibrate the sd."))

    # --- extrapolation -------------------------------------------------------
    metrics["extrapolation_fraction"] = frac_ext
    if frac_ext is None:
        reasons.append(Reason("extrapolation", "No extrapolation diagnostic supplied; not judged.",
                              metric="extrapolation_fraction", threshold=cfg.max_extrapolation_fraction, passed=None))
    else:
        reasons.append(Reason(
            "extrapolation", "Share of query points flagged as outside the training support.",
            metric="extrapolation_fraction", value=frac_ext, threshold=cfg.max_extrapolation_fraction,
            passed=verdict(frac_ext <= cfg.max_extrapolation_fraction),
            fix="Query points lie outside the validated region; validation does not transfer there. "
                "Measure runs in that region first."))
    return _finalize(reasons, metrics)


def assess(
    cv: CVResult, *, coverage: float = 0.9, extrapolation: Any = None,
    shift: dict[str, Any] | None = None, outliers: dict[str, Any] | None = None,
    config: ReliabilityConfig | None = None,
) -> ReliabilityDecision:
    """``assess_predictions`` on pooled cross-validation output, plus checks
    from optional diagnostics.

    Adds: ``split_integrity`` (input: a row or a group on both sides of a split
    refuses), ``duplicate_rows_across_split`` (check, judged only when no
    grouping was declared; with declared groups, replicate rows in different
    groups are reported but not judged), ``distribution_shift`` (domain
    classifier AUC from ``diagnostics.distribution_shift`` <= ``max_shift_auc``)
    and ``outliers`` (flagged fraction from ``diagnostics.outlier_report`` <=
    ``max_outlier_fraction``).
    """
    cfg = config or ReliabilityConfig()
    base = assess_predictions(cv.y_true, cv.mean, cv.std, coverage=coverage, n_groups=cv.n_groups,
                              extrapolation=extrapolation, config=cfg)
    reasons, metrics = list(base.reasons), dict(base.metrics)
    metrics["n_folds"] = cv.n_folds
    judged = base.state in ("reliable", "exploratory")

    hard = sum(int(r["n_index_overlap"]) + int(r["n_shared_groups"]) for r in cv.leakage)
    dups = sum(int(r["n_exact_duplicates"]) + int(r["n_near_duplicates"]) for r in cv.leakage)
    metrics.update(n_split_overlaps=hard, n_duplicate_rows_across_splits=dups)
    reasons.append(Reason(
        "split_integrity", "No row index or group may sit on both sides of a split.",
        metric="n_split_overlaps", value=float(hard), threshold=0.0,
        passed=(hard == 0) if cv.leakage else None, kind="input",
        fix="The splits leak rows or groups between train and test; rebuild them with a grouped splitter."))
    reasons.append(Reason(
        "duplicate_rows_across_split",
        ("Exact or near-duplicate input rows across a split with no grouping declared."
         if cv.n_groups is None else
         "Duplicate input rows across a split; groups were declared, so reported but not judged."),
        metric="n_duplicate_rows_across_splits", value=float(dups), threshold=0.0,
        passed=((dups == 0) if judged else None) if (cv.n_groups is None and cv.leakage) else None,
        fix="Replicate rows are split between train and test; group replicates (e.g. row_hash_groups) and re-run."))

    if shift is None:
        reasons.append(Reason("distribution_shift", "No shift diagnostic supplied; not judged.",
                              metric="shift_auc", threshold=cfg.max_shift_auc, passed=None))
    else:
        raw = shift.get("auc")
        auc = float(raw) if isinstance(raw, (int, float)) and math.isfinite(float(raw)) else None
        metrics["shift_auc"] = auc
        reasons.append(Reason(
            "distribution_shift", "Domain-classifier AUC between training inputs and new inputs (0.5 = same).",
            metric="shift_auc", value=auc, threshold=cfg.max_shift_auc,
            passed=(bool(auc is not None and auc <= cfg.max_shift_auc) if judged else None),
            fix="New inputs are distinguishable from the training inputs; validation may not transfer to them."))
    if outliers is None:
        reasons.append(Reason("outliers", "No outlier diagnostic supplied; not judged.",
                              metric="outlier_fraction", threshold=cfg.max_outlier_fraction, passed=None))
    else:
        frac = float(outliers.get("fraction_flagged", float("nan")))
        ok = math.isfinite(frac)
        metrics["outlier_fraction"] = frac if ok else None
        reasons.append(Reason(
            "outliers", "Share of held-out points with a robust |z| above the outlier cut.",
            metric="outlier_fraction", value=frac if ok else None, threshold=cfg.max_outlier_fraction,
            passed=(bool(ok and frac <= cfg.max_outlier_fraction) if judged else None),
            fix="Many held-out points are outliers under the model; inspect them (listed in the outlier report) "
                "before trusting the intervals."))
    return _finalize(reasons, metrics)


def from_promotion_result(result: PromotionResult) -> ReliabilityDecision:
    """Express a ``kalos.core.gates.PromotionResult`` in this vocabulary,
    without re-deciding anything.

    ``passed`` -> ``reliable``; ``status == "failed"`` -> ``exploratory``;
    ``status == "not_measurable"`` (every blocking gate unmeasured) ->
    ``insufficient_evidence``. Each gate failure, each measured metric that did
    not fail and each ``not_judged`` entry becomes one ``Reason``. The gates'
    own thresholds live in ``GatesConfig`` and are not repeated here.
    """
    reasons: list[Reason] = []
    status = result.status
    failed_keys: set[str] = set()
    unmeasured = set(result.unmeasured)
    for msg in result.failures:
        key = next((k for k in (*unmeasured, *result.metrics) if msg.startswith(k)), None)
        if key is None and "group-mean floor" in msg:
            key = "group_mean_margin_ci_lo"
        if key:
            failed_keys.add(key)
        is_unmeasured = key in unmeasured
        reasons.append(Reason(
            code="gate_unmeasured" if is_unmeasured else "gate_failed", message=msg, metric=key,
            value=result.metrics.get(key) if key else None, passed=False,
            kind="evidence" if (is_unmeasured and status == "not_measurable") else "check",
            fix=("This gate's metric could not be measured on the data; see the gate message."
                 if is_unmeasured else "A promotion gate missed its threshold; see the gate message.")))
    for key, val in result.metrics.items():
        if key not in failed_keys:
            reasons.append(Reason("gate_passed", f"{key} cleared its promotion gate.", metric=key,
                                  value=float(val), passed=True))
    for msg in result.not_judged:
        reasons.append(Reason("gate_not_judged", msg, metric=msg.split(":", 1)[0].strip() or None, passed=None))
    decision = _finalize(reasons, dict(result.metrics))
    decision.metrics["gate_summary"] = result.summary
    return decision


__all__ = [
    "STATES", "Reason", "ReliabilityConfig", "ReliabilityDecision", "State", "assess",
    "assess_predictions", "from_promotion_result",
]
