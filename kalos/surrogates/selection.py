"""Cross-validated surrogate selection with a documented, deterministic ranking rule.

`select_surrogate` scores each candidate by grouped K-fold cross-validation (rows with
identical inputs are replicates and always stay in the same fold), pools the
out-of-fold predictions, and applies `RANKING_RULE`. It never silently substitutes a
model: a candidate that cannot handle the data (capability refusal) or fails to fit is
listed with its reason and left unranked, and too little data yields an explicit
`insufficient_data` report with no choice.
"""
from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from kalos.surrogates.base import (
    CapabilityError,
    InvalidInputError,
    SurrogateFitError,
    as_matrix,
    as_target,
    regression_metrics,
)
from kalos.surrogates.registry import get_surrogate, surrogate_class

DEFAULT_CANDIDATES: tuple[str, ...] = (
    "gp", "gp_matern52", "bayesian_linear", "bayesian_quadratic", "random_forest",
)
COVERAGE = 0.9
#: Smallest training fold the selection will score a model on.
MIN_TRAIN_ROWS = 4
#: Fewest distinct replicate groups for a grouped split to mean anything.
MIN_GROUPS = 3

RANKING_RULE = (
    "1. Each candidate is scored on pooled out-of-fold predictions from grouped K-fold CV. "
    "2. 'Distributional' candidates are those with uncertainty_kind='posterior'; "
    "ensemble-spread and point-only models are 'point' candidates. "
    "3. Coverage guard-rail: a distributional candidate passes when its empirical 90% "
    "coverage error |coverage - 0.9| is at most max(0.10, 2*sqrt(0.9*0.1/n)). "
    "4. Among distributional candidates that pass (all of them if none pass, flagged), the "
    "best is the lowest NLPD. Candidates whose NLPD is within one standard error of the "
    "best (SE of the best model's per-point NLPD) are tied, and the tie goes to the lowest "
    "declared complexity, then the lowest NLPD. "
    "5. Point candidates are ranked after all distributional ones, by RMSE, and are chosen "
    "only when no distributional candidate was scored. If a point candidate's RMSE is more "
    "than 10% below the chosen model's, that is reported as a reason code, not acted on. "
    "6. Failed or unsupported candidates are listed unranked with the reason."
)


@dataclass
class SelectionReport:
    """Outcome of `select_surrogate`.

    `status` is `"ok"`, `"insufficient_data"` or `"no_viable_candidate"`; `chosen` is
    `None` unless `status == "ok"`. `table` holds one row per candidate (ranked rows
    first). `reasons` are machine-readable `{"code", "detail"}` entries. `nested` holds
    the outer-fold estimate of the whole select-then-fit pipeline when requested.
    """

    status: str
    chosen: str | None
    reasons: list[dict[str, Any]]
    table: list[dict[str, Any]]
    n: int
    n_groups: int
    n_splits: int
    seed: int
    coverage_nominal: float = COVERAGE
    rule: str = RANKING_RULE
    nested: dict[str, Any] | None = None
    fold_sizes: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def row(self, name: str) -> dict[str, Any]:
        for r in self.table:
            if r["name"] == name:
                return r
        raise KeyError(name)


def duplicate_row_groups(X: np.ndarray) -> np.ndarray:
    """Group ids in which rows with identical (6-decimal rounded) inputs share a group
    (`kalos.core.splits.row_hash_groups`)."""
    import pandas as pd

    from kalos.core.splits import row_hash_groups

    return np.asarray(row_hash_groups(pd.DataFrame(X)))


def grouped_folds(
    n: int, groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled, seeded `GroupKFold` splits via `kalos.core.splits.make_splits`, which
    also asserts that no group appears on both sides of any fold."""
    from kalos.core.splits import make_splits

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the n_splits > n_groups notice; we report it ourselves
        return make_splits(
            np.zeros((n, 1)), np.zeros(n), groups, n_splits=n_splits, stratify=False,
            random_state=seed, shuffle=True,
        )


def _normalize_candidates(candidates: Sequence[Any] | None) -> list[tuple[str, str, dict[str, Any]]]:
    out: list[tuple[str, str, dict[str, Any]]] = []
    for c in candidates if candidates is not None else DEFAULT_CANDIDATES:
        if isinstance(c, str):
            out.append((c, c, {}))
        else:
            try:
                label, name, kwargs = c
            except (TypeError, ValueError) as exc:
                raise InvalidInputError(
                    "each candidate must be a registry name or a (label, registry_name, kwargs) tuple"
                ) from exc
            out.append((str(label), str(name), dict(kwargs)))
    if len({label for label, _, _ in out}) != len(out):
        raise InvalidInputError("candidate labels must be unique")
    for _, name, _ in out:
        surrogate_class(name)  # raises on an unknown / unimplemented name
    return out


def _cv_candidate(
    label: str, name: str, kwargs: dict[str, Any], X: np.ndarray, y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]], bounds: np.ndarray | None, cat_dims: list[int] | None,
) -> dict[str, Any]:
    cls = surrogate_class(name)
    row: dict[str, Any] = {
        "name": label, "registry_name": name, "kwargs": kwargs, "status": "ok", "reason": None,
        "uncertainty_kind": cls.uncertainty_kind, "complexity": cls.complexity,
        "distributional": cls.uncertainty_kind == "posterior", "rank": None,
    }
    mean = np.full(y.shape, np.nan)
    std = np.full(y.shape, np.nan)
    fit_s = pred_s = 0.0
    try:
        for tr, te in folds:
            t0 = time.perf_counter()
            model = get_surrogate(name, **kwargs).fit(X[tr], y[tr], bounds=bounds, cat_dims=cat_dims)
            t1 = time.perf_counter()
            mean[te], std[te] = model.predict(X[te])
            fit_s += t1 - t0
            pred_s += time.perf_counter() - t1
    except CapabilityError as exc:
        row.update(status="unsupported", reason=str(exc))
        return row
    except (SurrogateFitError, InvalidInputError) as exc:
        row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        return row
    row.update(regression_metrics(y, mean, std if cls.uncertainty_kind != "none" else None, coverage=COVERAGE))
    row.update(fit_seconds=round(fit_s, 4), predict_seconds=round(pred_s, 4))
    row["_oof_mean"], row["_oof_std"] = mean, std
    return row


def _rank(rows: list[dict[str, Any]], n: int) -> tuple[str | None, list[dict[str, Any]]]:
    """Apply `RANKING_RULE` in place (sets `rank`, `coverage_guardrail`); return the
    chosen label and the reason list."""
    reasons: list[dict[str, Any]] = []
    ok = [r for r in rows if r["status"] == "ok"]
    for r in rows:
        if r["status"] != "ok":
            reasons.append({"code": f"candidate_{r['status']}", "detail": {"name": r["name"], "reason": r["reason"]}})
    dist = [r for r in ok if r["distributional"]]
    point = sorted((r for r in ok if not r["distributional"]), key=lambda r: (r["rmse"], r["name"]))
    tol = max(0.10, 2.0 * math.sqrt(COVERAGE * (1.0 - COVERAGE) / n))
    for r in dist:
        r["coverage_guardrail"] = "pass" if r["coverage_error"] <= tol else "fail"
    for r in point:
        r["coverage_guardrail"] = "not_applicable"
        reasons.append({
            "code": "point_model_ranked_on_rmse",
            "detail": {"name": r["name"], "uncertainty_kind": r["uncertainty_kind"]},
        })
    chosen: dict[str, Any] | None = None
    ordered: list[dict[str, Any]] = []
    if dist:
        passing = [r for r in dist if r["coverage_guardrail"] == "pass"]
        pool = passing
        if not passing:
            pool = dist
            reasons.append({
                "code": "no_candidate_within_coverage_guardrail",
                "detail": {"tolerance": tol, "coverage": {r["name"]: r["coverage"] for r in dist}},
            })
        best = min(pool, key=lambda r: (r["nlpd"], r["name"]))
        se = best["nlpd_se"] or 0.0
        tied = [r for r in pool if r["nlpd"] <= best["nlpd"] + se]
        chosen = min(tied, key=lambda r: (r["complexity"], r["nlpd"], r["name"]))
        reasons.append({
            "code": "lowest_nlpd_within_guardrail" if chosen is best else "simplest_within_one_se_of_best_nlpd",
            "detail": {
                "chosen": chosen["name"], "chosen_nlpd": chosen["nlpd"], "best_nlpd_model": best["name"],
                "best_nlpd": best["nlpd"], "nlpd_se": se, "tied": sorted(r["name"] for r in tied),
                "coverage_tolerance": tol,
            },
        })
        rest_pass = sorted((r for r in pool if r is not chosen), key=lambda r: (r["nlpd"], r["name"]))
        rest_fail = sorted((r for r in dist if r not in pool), key=lambda r: (r["nlpd"], r["name"]))
        ordered = [chosen, *rest_pass, *rest_fail, *point]
        if point and point[0]["rmse"] < 0.9 * chosen["rmse"]:
            reasons.append({
                "code": "point_model_has_lower_rmse",
                "detail": {"name": point[0]["name"], "rmse": point[0]["rmse"], "chosen_rmse": chosen["rmse"]},
            })
    elif point:
        chosen = point[0]
        ordered = point
        reasons.append({
            "code": "chosen_has_no_predictive_distribution",
            "detail": {"chosen": chosen["name"], "uncertainty_kind": chosen["uncertainty_kind"]},
        })
    for i, r in enumerate(ordered):
        r["rank"] = i + 1
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, r["name"]))
    return (chosen["name"] if chosen else None), reasons


def _strip(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def select_surrogate(
    X: Any, y: Any, *, candidates: Sequence[Any] | None = None, groups: Any = None,
    bounds: Any = None, cat_dims: Sequence[int] | None = None, n_splits: int = 5, seed: int = 0,
    nested: bool = False,
) -> SelectionReport:
    """Choose a surrogate for `(X, y)` by grouped K-fold CV; see `RANKING_RULE`.

    `candidates`: registry names, or `(label, registry_name, kwargs)` tuples; default
    `DEFAULT_CANDIDATES`. `groups`: one id per row; rows sharing an id never straddle a
    fold. Default: rows with identical inputs form a group. `bounds`: the `(2, d)` design
    box, passed to every fit; without it each fold scales by its own training envelope.
    `nested=True` adds an outer-fold estimate of the whole select-then-fit pipeline
    (selection rerun inside each outer training fold), which is the honest error estimate
    for the SELECTED model: the plain CV score of the winner is optimistically biased
    because the same folds picked it. Cost: about `n_splits` extra selections.

    Refuses with `status="insufficient_data"` when there are fewer than `MIN_GROUPS`
    distinct groups or any training fold would have fewer than `MIN_TRAIN_ROWS` rows.
    """
    Xa = as_matrix(X)
    ya = as_target(y, Xa.shape[0])
    n = Xa.shape[0]
    cand = _normalize_candidates(candidates)
    cats = [int(i) for i in cat_dims] if cat_dims is not None and len(cat_dims) else None
    box = None if bounds is None else np.asarray(bounds, float)
    g = duplicate_row_groups(Xa) if groups is None else np.asarray(groups).reshape(-1)
    if g.shape[0] != n:
        raise InvalidInputError(f"groups has {g.shape[0]} entries but X has {n} rows")
    n_groups = len(set(g.tolist()))
    if int(n_splits) < 2:
        raise InvalidInputError("n_splits must be >= 2")

    def refuse(detail: str, k: int, sizes: list[int]) -> SelectionReport:
        return SelectionReport(
            status="insufficient_data", chosen=None, table=[], n=n, n_groups=n_groups, n_splits=k,
            seed=int(seed), fold_sizes=sizes,
            reasons=[{
                "code": "insufficient_data",
                "detail": {
                    "message": detail, "n": n, "n_groups": n_groups,
                    "fix": f"collect at least {MIN_GROUPS} distinct input rows and enough rows that every "
                           f"training fold has {MIN_TRAIN_ROWS}+; until then fit a model directly and "
                           "treat its error as unmeasured",
                },
            }],
        )

    if n_groups < MIN_GROUPS:
        return refuse(f"{n_groups} distinct group(s); a grouped split needs at least {MIN_GROUPS}", 0, [])
    k = min(int(n_splits), n_groups)
    folds = grouped_folds(n, g, k, int(seed))
    sizes = [len(te) for _, te in folds]
    if not folds or min(len(tr) for tr, _ in folds) < MIN_TRAIN_ROWS:
        return refuse(
            f"the smallest training fold would have {min((len(tr) for tr, _ in folds), default=0)} "
            f"row(s); at least {MIN_TRAIN_ROWS} are required", k, sizes,
        )

    rows = [_cv_candidate(label, name, kw, Xa, ya, folds, box, cats) for label, name, kw in cand]
    chosen, reasons = _rank(rows, n)
    if k < int(n_splits):
        reasons.append({"code": "n_splits_reduced_to_group_count", "detail": {"requested": int(n_splits), "used": k}})
    report = SelectionReport(
        status="ok" if chosen else "no_viable_candidate", chosen=chosen, reasons=reasons,
        table=_strip(rows), n=n, n_groups=n_groups, n_splits=k, seed=int(seed), fold_sizes=sizes,
    )
    if nested and chosen:
        report.nested = _nested_estimate(Xa, ya, g, folds, cand, box, cats, k, int(seed), report)
    return report


def _nested_estimate(
    X: np.ndarray, y: np.ndarray, g: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
    cand: list[tuple[str, str, dict[str, Any]]], box: np.ndarray | None, cats: list[int] | None,
    k: int, seed: int, outer: SelectionReport,
) -> dict[str, Any]:
    """Outer-fold predictions of the pipeline "run selection on the training fold, fit
    the winner, predict the held-out fold". Compared with the winner's own CV score to
    expose selection bias."""
    lookup = {label: (name, kw) for label, name, kw in cand}
    mean = np.full(y.shape, np.nan)
    std = np.full(y.shape, np.nan)
    picks: list[str | None] = []
    for i, (tr, te) in enumerate(folds):
        inner = select_surrogate(
            X[tr], y[tr], candidates=cand, groups=g[tr], bounds=box, cat_dims=cats,
            n_splits=k, seed=seed + 1 + i, nested=False,
        )
        picks.append(inner.chosen)
        if inner.chosen is None:
            return {
                "status": "unavailable", "reason": f"inner selection on outer fold {i} returned {inner.status}",
                "inner_choices": picks,
            }
        name, kw = lookup[inner.chosen]
        model = get_surrogate(name, **kw).fit(X[tr], y[tr], bounds=box, cat_dims=cats)
        mean[te], std[te] = model.predict(X[te])
    metrics = regression_metrics(y, mean, std, coverage=COVERAGE)
    plain = outer.row(outer.chosen) if outer.chosen else {}
    gap = {
        m: (metrics[m] - plain[m]) if metrics.get(m) is not None and plain.get(m) is not None else None
        for m in ("rmse", "nlpd")
    }
    return {
        "status": "ok", "inner_choices": picks,
        "choice_stability": picks.count(outer.chosen) / len(picks),
        "metrics": metrics,
        "optimism": gap,
        "note": "optimism = nested estimate minus the chosen model's plain CV score; positive means the "
                "plain score flattered the selected model. Intervals mix models when inner choices differ.",
    }


__all__ = [
    "DEFAULT_CANDIDATES", "RANKING_RULE", "SelectionReport", "duplicate_row_groups", "grouped_folds",
    "select_surrogate",
]
