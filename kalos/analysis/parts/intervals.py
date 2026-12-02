"""Per-proposal intervals, predictive quantiles and improvement probabilities
(VIZ_SPEC engine request R4).

Two kinds of band, never mixed and always labeled:

- `intervals` (`method: "conformal_normalized"`, `calibrated_on:
  "grouped_cv_oof"`): normalized split conformal. Each grouped-CV out-of-fold
  point is scored `|y - mu_oof| / sigma_oof`, where `sigma_oof` is the held-out
  fold GP's PREDICTIVE sd (latent + fitted observation noise, see
  `kalos.core.evaluation._oof`). The finite-sample quantile `q_norm` of those
  scores (rank `ceil((n+1)(1-alpha))`) is scaled by each proposal's own
  predictive sd: `pred_i +/- q_norm * sigma_pred_i`. Held-out calibrated, but
  only approximately (grouped OOF scores come from fold models, the proposal
  from the full-data model). A level is refused, per level, when n is too small
  for its finite-sample rank or the OOF sds are degenerate.
- `gp_intervals` / `quantiles` (`method`/`basis: "gp_posterior"`): the GP's own
  Gaussian predictive distribution for ONE NEW MEASUREMENT (observation, i.e.
  latent + observation noise). Model-based, not held-out calibrated.

`expected_improvement` and `p_improve` are computed on the LATENT posterior
(the process mean, no observation noise) against the incumbent the proposal
path uses, the convention of analytic EI. Model-based. `p_improve` (shown by
the web as the "chance to beat" the best) is therefore P(the model's MEAN at the
recipe beats the incumbent), NOT P(one new measurement beats it): a single run
adds assay noise, which pulls that probability toward 0.5 (e.g. a mean 1 latent
sd above the incumbent gives p_improve 0.84; with observation noise equal to the
latent sd one run beats it with probability 0.76). Each value carries a
`description` saying so.

Every band carries the BASIS of its coverage claim (F02, ML audit B1):
`coverage_basis` is `"held_out_past_runs"` for the conformal bands (calibrated
on grouped-CV out-of-fold runs, i.e. runs like past runs) and `"model_based"`
for the GP's own bands. The conformal bands at proposals also carry a
structured `caveat` (`code: "coverage_lower_at_proposals"`, a plain message and
`coverage_at_proposals_estimate`, the coverage MEASURED at proposals in
simulation with its source; `kalos/portal/analysis_parts/coverage_evidence.py`).
A client must not say a proposal's range "is calibrated": it shows the caveat,
which names what the band was calibrated on and the coverage measured at
proposed recipes.

Torch-free: the surrogate is only ever called through its `posterior` method.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

from kalos.analysis.parts.coverage_evidence import (
    BASIS_HELD_OUT,
    BASIS_MODEL,
    BASIS_SELECTION_AWARE,
    CAVEAT_CODE,
    compact,
    coverage_at_proposals_estimate,
    proposal_caveat,
)
from kalos.core.conformal import normalized_conformal_quantile, normalized_scores

METHOD_CONFORMAL = "conformal_normalized"
CALIBRATED_ON = "grouped_cv_oof"
METHOD_GP = "gp_posterior"
GP_NOTE = "model-based, not held-out calibrated"
P_IMPROVE_DESCRIPTION = (
    "probability that the model's latent mean (the process mean, no assay noise) at this recipe "
    "beats the incumbent; not the probability that one new measurement beats it"
)
EI_DESCRIPTION = (
    "expected amount by which the model's latent mean (no assay noise) beats the incumbent"
)
QUANTILE_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
CALIBRATED_ON_SELECTED = "grouped_cv_oof_top_ranked"
METHOD_SHIFT_WEIGHTED = "conformal_shift_weighted"
CALIBRATED_ON_SHIFT_WEIGHTED = "grouped_cv_oof_shift_weighted"
BASIS_SHIFT_WEIGHTED = "shift_weighted_conformal"
CALIBRATION_MODE_VAR = "KALOS_CALIBRATION_MODE"
CALIBRATION_MODES = ("selection_aware", "shift_weighted")

# How `sigma_pred` at a proposal was obtained (reported in `interval_method`).
SIGMA_FITTED_NOISE = "surrogate_fitted_noise"
SIGMA_ASSAY_FLOOR = "latent_plus_assay_noise_floor"


def calibration_mode_setting(mode: str | None = None) -> str:
    """Resolve calibration mode (`selection_aware` default, or `shift_weighted`)."""
    if mode is None:
        from kalos.config.settings import (
            calibration_mode_setting as _env_calibration_mode,
        )

        return _env_calibration_mode()
    norm = str(mode).strip().lower()
    if not norm:
        return "selection_aware"
    if norm == "shift_conformal":
        norm = "shift_weighted"
    if norm not in CALIBRATION_MODES:
        raise ValueError(
            f"{CALIBRATION_MODE_VAR} must be one of {CALIBRATION_MODES}, got {mode!r}"
        )
    return norm


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def _sig(x: float, digits: int = 4) -> float:
    """Significant-figure rounding, so a tiny EI or probability is not shown as 0."""
    return float(f"{float(x):.{digits}g}")


def _fix_text(code: str, n: int, min_n: int | None) -> str:
    if code == "too_few_calibration_points" and min_n is not None:
        return (f"record at least {max(min_n - n, 1)} more run(s) so grouped cross-validation yields "
                f"{min_n} or more held-out predictions; the global conformal_q band still applies")
    if code == "degenerate_sigma":
        return ("the held-out GP sd collapsed (often exact duplicate rows or a fit at its noise floor); "
                "use the global conformal_q band, which does not depend on the sd")
    return "more held-out data"


def calibrate_normalized(
    oof_actual, oof_pred, oof_std, levels: Sequence[float],
) -> dict:
    """Per-level normalized-conformal calibration from grouped-CV OOF predictions.

    Returns `{"n_calibration", "levels": [...]}`; each level entry is either
    `{"coverage", "available": True, "q_norm", "rank", "n_calibration",
    "empirical_oof_coverage", "n_inside", "coverage_by_sigma_half"}` or
    `{"coverage", "available": False, "code", "reason", "what_would_fix_it",
    "n_calibration", ...}`. Never raises on data.

    `empirical_oof_coverage` is IN-SAMPLE: it counts the same scores that set
    `q_norm`, so it is >= rank / n by construction. `coverage_by_sigma_half`
    splits those points at the median OOF sd and shows whether the band adapts
    (equal coverage in both halves) or not.
    """
    sc = normalized_scores(oof_actual, oof_pred, oof_std)
    n = int(sc["n"])
    out_levels: list[dict] = []
    for lv in levels:
        cov = float(lv)
        alpha = 1.0 - cov
        if not sc["ok"]:
            out_levels.append({
                "coverage": _r(cov), "available": False, "code": sc["code"], "reason": sc["reason"],
                "what_would_fix_it": _fix_text(sc["code"], n, None), "n_calibration": n,
            })
            continue
        qd = normalized_conformal_quantile(sc["scores"], alpha)
        if not qd["available"]:
            out_levels.append({
                "coverage": _r(cov), "available": False, "code": qd["code"], "reason": qd["reason"],
                "what_would_fix_it": _fix_text(qd["code"], n, qd["min_n"]),
                "n_calibration": n, "rank": qd["rank"], "min_n": qd["min_n"],
            })
            continue
        scores = np.asarray(sc["scores"], float)
        q = float(qd["q"])
        inside = scores <= q
        sd = np.asarray(oof_std, float).reshape(-1)
        med = float(np.median(sd))
        low = sd <= med
        halves = {}
        for name, mask in (("low_sigma", low), ("high_sigma", ~low)):
            k = int(mask.sum())
            halves[name] = {"n": k, "coverage": _r(inside[mask].mean()) if k else None}
        out_levels.append({
            "coverage": _r(cov),
            "available": True,
            "q_norm": _r(q),
            "rank": int(qd["rank"]),
            "n_calibration": n,
            "empirical_oof_coverage": _r(inside.mean()),
            "n_inside": int(inside.sum()),
            "coverage_by_sigma_half": halves,
            "_q": q,  # unrounded, internal; stripped by interval_method_summary
        })
    return {"n_calibration": n, "levels": out_levels}


METHOD_SELECTION_AWARE = "conformal_selection_aware"
# F15 parameters, chosen on simulation seeds 0-39 (benchmarks/results/
# coverage_at_proposals_*.json, VALIDATION.md): the top 30% of each fold's
# held-out runs by the fold model's prediction (the runs a proposal step would
# have picked), pooled over the CV repeats, normalized scores, and the proposal
# sd floored at the 90th percentile of the held-out sds.
SELECTION_TOP_FRACTION = 0.3
SIGMA_FLOOR_QUANTILE = 0.9


def calibrate_selection_aware(oof_repeats, levels: Sequence[float], *, maximize: bool = True,
                              top_fraction: float = SELECTION_TOP_FRACTION,
                              sigma_floor_quantile: float = SIGMA_FLOOR_QUANTILE) -> dict:
    """Selection-aware normalized conformal (F15).

    Proposals are the recipes the model ranks highest, and their errors are not
    exchangeable with past runs: the model is optimistic there and its sd is
    smaller than the held-out sds the plain band was normalized by (measured
    sd ratio 0.6-0.8). This calibration mimics the selection inside the CV:

    1. in every fold of every repeat, keep the ceil(top_fraction * n_fold)
       held-out runs the FOLD model ranked best (highest prediction; lowest when
       minimizing) - the runs a proposal step would have picked;
    2. score them |y - mu| / sigma (the fold model's own predictive sd), and
       take `q_sel` = the ceil((n_sel + 1) * coverage)-th smallest score;
    3. at a proposal, use sd = max(predictive_sd, floor), where `floor` is the
       `sigma_floor_quantile` quantile of every held-out sd: the full-data
       model's sd at its own proposals was measured at 0.6-0.8 of the held-out
       sds while its errors there were larger, so the band never claims less
       uncertainty at a proposal than the model had on its less-certain
       held-out runs. Band: pred +/- q_sel * max(predictive_sd, floor).

    Not a guarantee: the pooled repeats re-use each run once per repeat with
    correlated errors, and held-out runs are only a proxy for proposals. The
    coverage at proposals is MEASURED by the benchmark and shipped with the
    band. A level is refused (with the plain normalized band as the fallback)
    when there are too few top-ranked runs for its rank.
    """
    sel_scores: list[float] = []
    all_sd: list[float] = []
    n_pool = 0
    ok = True
    for rep in oof_repeats or []:
        p = np.asarray(rep.get("pred", []), float)
        s = np.asarray(rep.get("std", []), float)
        a = np.asarray(rep.get("actual", []), float)
        f = np.asarray(rep.get("fold", []), int)
        if not (len(p) == len(s) == len(a) == len(f)) or len(p) == 0:
            continue
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(s)) and np.all(np.isfinite(a)) and np.all(s > 0)):
            ok = False
            continue
        all_sd.extend(s.tolist())
        n_pool += len(p)
        rank_by = p if maximize else -p
        for k in np.unique(f):
            idx = np.where(f == k)[0]
            m = int(np.ceil(top_fraction * len(idx) - 1e-9))
            top = idx[np.argsort(-rank_by[idx], kind="stable")[:m]]
            sel_scores.extend((np.abs(a[top] - p[top]) / s[top]).tolist())
    floor = float(np.quantile(all_sd, sigma_floor_quantile)) if all_sd else float("nan")
    scores = np.asarray(sel_scores, float)
    n_sel = int(len(scores))
    out_levels: list[dict] = []
    for lv in levels:
        cov = float(lv)
        base = {"coverage": _r(cov), "n_selected": n_sel, "n_pooled": n_pool}
        if not ok or not np.isfinite(floor) or floor <= 0:
            out_levels.append({**base, "available": False, "code": "degenerate_sigma",
                               "reason": "a held-out sd is non-finite or zero"})
            continue
        k = int(np.ceil((n_sel + 1) * cov - 1e-9))
        if n_sel == 0 or k > n_sel:
            need = int(np.ceil(cov / (1 - cov) - 1e-9))  # smallest n with ceil((n+1)cov) <= n
            out_levels.append({**base, "available": False, "code": "too_few_top_ranked_runs", "rank": k,
                               "min_selected": need,
                               "reason": (f"{n_sel} top-ranked held-out runs; the {int(round(cov * 100))}% "
                                          f"selection-aware band needs {need}")})
            continue
        q = float(np.sort(scores)[k - 1])
        out_levels.append({**base, "available": True, "q_sel": _r(q), "rank": k, "_q": q})
    return {"method": METHOD_SELECTION_AWARE, "top_fraction": top_fraction,
            "sigma_floor_quantile": sigma_floor_quantile,
            "sigma_floor": None if not np.isfinite(floor) else _r(floor), "_floor": floor,
            "n_selected": n_sel, "n_pooled": n_pool, "levels": out_levels}


def calibrate_shift_weighted(
    oof_actual,
    oof_pred,
    oof_std,
    levels: Sequence[float],
    *,
    X_cal: Any = None,
    X_proposals: Any = None,
    maximize: bool = True,
    beta: float = 1.0,
    w_min: float = 0.1,
    w_max: float = 10.0,
    min_n_eff: float = 8.0,
    sigma_floor_quantile: float = 0.60,
) -> dict[str, Any]:
    """Calibrate Tibshirani + rank-tilted shift-weighted conformal bands on OOF data."""
    from kalos.core.frontier.shift_conformal import ShiftWeightedConformal

    eff_beta = float(beta) if maximize else -float(beta)
    swc = ShiftWeightedConformal(
        beta=eff_beta, w_min=float(w_min), w_max=float(w_max), min_n_eff=float(min_n_eff)
    )
    xc_use = X_cal
    xp_use = X_proposals
    if xc_use is not None and xp_use is not None:
        xc_arr = np.asarray(xc_use, dtype=float)
        xp_arr = np.asarray(xp_use, dtype=float)
        actual_arr = np.asarray(oof_actual, dtype=float).reshape(-1)
        if (
            xc_arr.ndim != 2
            or xp_arr.ndim != 2
            or xc_arr.shape[0] != actual_arr.size
            or xp_arr.shape[0] < 1
            or xc_arr.shape[1] != xp_arr.shape[1]
            or not (np.isfinite(xc_arr).all() and np.isfinite(xp_arr).all())
        ):
            xc_use = None
            xp_use = None
    else:
        xc_use = None
        xp_use = None

    cal_res = swc.calibrate(
        oof_actual,
        oof_pred,
        oof_std,
        X_cal=xc_use,
        X_proposals=xp_use,
        levels=levels,
        sigma_floor_quantile=sigma_floor_quantile,
    )
    out_levels: list[dict[str, Any]] = []
    for lv in cal_res.get("levels", []):
        entry: dict[str, Any] = {
            "coverage": _r(lv["coverage"]),
            "available": bool(lv.get("available", False)),
            "n_calibration": int(lv.get("n_calibration", cal_res.get("n_calibration", 0))),
            "n_eff": _r(lv.get("n_eff", cal_res.get("n_eff", 0.0)), 3),
        }
        if lv.get("q_ref") is not None:
            entry["q_ref"] = _r(lv["q_ref"])
        if lv.get("p_new_ref") is not None:
            entry["p_new_ref"] = _r(lv["p_new_ref"])
        if not entry["available"]:
            entry["code"] = lv.get("code")
            entry["reason"] = lv.get("reason")
        out_levels.append(entry)

    sigma_floor = cal_res.get("sigma_floor")
    return {
        "method": METHOD_SHIFT_WEIGHTED,
        "ok": bool(cal_res.get("ok", False)),
        "available": bool(cal_res.get("available", False)),
        "code": cal_res.get("code"),
        "reason": cal_res.get("reason"),
        "n_calibration": int(cal_res.get("n_calibration", 0)),
        "n_eff": _r(cal_res.get("n_eff", 0.0), 3),
        "sigma_floor_quantile": float(sigma_floor_quantile),
        "sigma_floor": None if sigma_floor is None else _r(float(sigma_floor)),
        "beta": float(eff_beta),
        "has_density_ratio": bool(cal_res.get("density_model") is not None),
        "levels": out_levels,
        "_swc": swc,
        "_cal_result": cal_res,
        "_floor": float("nan") if sigma_floor is None else float(sigma_floor),
    }


def proposal_predictive_std(
    surrogate: Any, batch, latent_std, assay_noise_var: float | None = None,
) -> tuple[np.ndarray, str]:
    """Predictive sd for ONE new measurement at each proposal, matching the
    sd the OOF scores were normalized by (latent + observation noise).

    With `assay_noise_var` (the replicate-aware path, whose surrogate has FIXED
    per-recipe-mean noise sigma^2 / n_reps), the single-measurement noise floor
    is added to the latent variance explicitly; BoTorch would otherwise use the
    mean fixed noise, i.e. the noise of a replicate MEAN. Otherwise the
    surrogate's own `observation_noise=True` posterior (fitted noise)."""
    lat = np.asarray(latent_std, float).reshape(-1)
    if assay_noise_var is not None:
        return np.sqrt(lat ** 2 + float(assay_noise_var)), SIGMA_ASSAY_FLOOR
    if lat.size == 0:
        return lat, SIGMA_FITTED_NOISE
    _, sd = surrogate.posterior(batch, observation_noise=True)
    return np.asarray(sd, float).reshape(-1), SIGMA_FITTED_NOISE


def expected_improvement(mean, std, incumbent: float, *, maximize: bool = True) -> np.ndarray:
    """Analytic EI of a Gaussian posterior vs `incumbent`.
    maximize: E[max(f - inc, 0)]; minimize: E[max(inc - f, 0)]. sd <= 0 gives
    the deterministic improvement."""
    mu = np.asarray(mean, float).reshape(-1)
    sd = np.asarray(std, float).reshape(-1)
    imp = (mu - incumbent) if maximize else (incumbent - mu)
    out = np.maximum(imp, 0.0)
    pos = sd > 0
    z = imp[pos] / sd[pos]
    out[pos] = imp[pos] * ndtr(z) + sd[pos] * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return out


def probability_of_improvement(mean, std, incumbent: float, *, maximize: bool = True) -> np.ndarray:
    """P(f > incumbent) (maximize) or P(f < incumbent) (minimize) under a
    Gaussian posterior. sd <= 0 gives 1.0 / 0.0."""
    mu = np.asarray(mean, float).reshape(-1)
    sd = np.asarray(std, float).reshape(-1)
    imp = (mu - incumbent) if maximize else (incumbent - mu)
    out = (imp > 0).astype(float)
    pos = sd > 0
    out[pos] = ndtr(imp[pos] / sd[pos])
    return out


def proposal_interval_fields(
    mean, latent_std, predictive_std, calibration: Mapping[str, Any], levels: Sequence[float],
    incumbent: float, incumbent_basis: str, *, maximize: bool = True,
    selection: Mapping[str, Any] | None = None,
    shift_weighted: Mapping[str, Any] | None = None,
    pred_X: Any = None,
) -> list[dict]:
    """Additive per-proposal fields (one dict per proposal, merged by `_annotate`):
    `predictive_std`, `intervals`, `gp_intervals`, `quantiles`,
    `expected_improvement`, `p_improve`. See the module docstring."""
    mu = np.asarray(mean, float).reshape(-1)
    lat = np.asarray(latent_std, float).reshape(-1)
    pre = np.asarray(predictive_std, float).reshape(-1)
    ei = expected_improvement(mu, lat, incumbent, maximize=maximize)
    pi = probability_of_improvement(mu, lat, incumbent, maximize=maximize)
    cal_levels = list(calibration.get("levels", []))
    # Per proposal: the caveat with the measured numbers; the full source is
    # once per analysis, in `interval_method.coverage_at_proposals`.
    caveats = {}
    sel_levels = {float(lv["coverage"]): lv for lv in (selection or {}).get("levels", [])}
    sel_floor = float((selection or {}).get("_floor", float("nan")))
    sw_by_cov: dict[float, dict[str, Any]] = {}
    if shift_weighted is not None and shift_weighted.get("_swc") is not None and len(mu) > 0:
        swc = shift_weighted["_swc"]
        cal_res = shift_weighted["_cal_result"]
        px_use = pred_X
        if px_use is not None and cal_res.get("density_model") is not None:
            px_arr = np.asarray(px_use, dtype=float)
            n_feat = int(cal_res["density_model"]["n_features"])
            if px_arr.shape != (len(mu), n_feat) or not np.isfinite(px_arr).all():
                px_use = None
        else:
            px_use = None
        for c in cal_levels:
            cov = float(c["coverage"])
            sw_by_cov[cov] = swc.interval(
                mu, pre, pred_X=px_use, cal_result=cal_res, coverage=cov
            )
    for c in cal_levels:
        for meth in (METHOD_CONFORMAL, METHOD_SELECTION_AWARE):
            cav = proposal_caveat(meth, float(c["coverage"]))
            cav["coverage_at_proposals_estimate"] = compact(
                cav["coverage_at_proposals_estimate"],
                f"interval_method.coverage_at_proposals.{float(c['coverage']):g}")
            caveats[meth, float(c["coverage"])] = cav
    gp_estimates = {float(lv): compact(coverage_at_proposals_estimate(METHOD_GP, float(lv)),
                                       "interval_method.gp_coverage_at_proposals")
                    for lv in levels}
    rows: list[dict] = []
    for i in range(len(mu)):
        m, sp = float(mu[i]), float(pre[i])
        sp_ok = bool(np.isfinite(sp) and sp > 0)
        ivs: list[dict] = []
        for c in cal_levels:
            cov = float(c["coverage"])
            sw = sw_by_cov.get(cov)
            if sw is not None and sp_ok:
                sw_avail = bool(np.asarray(sw["available"])[i])
                if sw_avail:
                    lo_i = float(np.asarray(sw["lo"])[i])
                    hi_i = float(np.asarray(sw["hi"])[i])
                    q_i = float(np.asarray(sw["q"])[i])
                    p_new_i = float(np.asarray(sw["p_new"])[i])
                    w_new_i = float(np.asarray(sw["w_new"])[i])
                    sig_used_i = float(np.asarray(sw["sigma_used"])[i])
                    sw_cav = {
                        "code": BASIS_SHIFT_WEIGHTED,
                        "message": (
                            f"Based on held-out runs: this {int(round(cov * 100))}% range uses "
                            "shift-weighted conformal calibration (selection tilt and covariate "
                            "density ratio) to tighten selection-aware bounds without a 90th-pct floor."
                        ),
                        "coverage_at_proposals_estimate": None,
                    }
                    ivs.append({
                        "coverage": c["coverage"], "method": METHOD_SHIFT_WEIGHTED,
                        "calibrated_on": CALIBRATED_ON_SHIFT_WEIGHTED,
                        "n_calibration": int(shift_weighted.get("n_calibration", 0)) if shift_weighted else 0,
                        "n_eff": float(sw.get("n_eff", 0.0)),
                        "coverage_basis": BASIS_SHIFT_WEIGHTED,
                        "caveat": sw_cav,
                        "available": True, "lo": _r(lo_i), "hi": _r(hi_i),
                        "q_weighted": _r(q_i), "p_new": _r(p_new_i), "w_new": _r(w_new_i),
                        "sigma_floor": shift_weighted.get("sigma_floor") if shift_weighted else None,
                        "sigma_used": _r(sig_used_i),
                    })
                    continue
            sl = sel_levels.get(cov)
            if sw is None and sl is not None and sl.get("available") and sp_ok and np.isfinite(sel_floor):
                # F15: the selection-aware band (see `calibrate_selection_aware`).
                half = float(sl["_q"]) * max(sp, sel_floor)
                ivs.append({
                    "coverage": c["coverage"], "method": METHOD_SELECTION_AWARE,
                    "calibrated_on": CALIBRATED_ON_SELECTED, "n_calibration": sl["n_selected"],
                    "coverage_basis": BASIS_SELECTION_AWARE,
                    "caveat": caveats[METHOD_SELECTION_AWARE, cov],
                    "available": True, "lo": _r(m - half), "hi": _r(m + half),
                    "q_sel": sl["q_sel"], "sigma_floor": _r(sel_floor),
                    "sigma_used": _r(max(sp, sel_floor)),
                })
                continue
            base = {"coverage": c["coverage"], "method": METHOD_CONFORMAL, "calibrated_on": CALIBRATED_ON,
                    "n_calibration": c["n_calibration"], "coverage_basis": BASIS_HELD_OUT,
                    "caveat": caveats[METHOD_CONFORMAL, cov]}
            if not c["available"]:
                ivs.append({**base, "available": False, "lo": None, "hi": None, "code": c["code"],
                            "reason": c["reason"], "what_would_fix_it": c["what_would_fix_it"]})
            elif not sp_ok:
                ivs.append({**base, "available": False, "lo": None, "hi": None,
                            "code": "degenerate_proposal_sigma",
                            "reason": "the predictive sd at this proposal is non-finite or zero",
                            "what_would_fix_it": "use the global conformal_q band"})
            else:
                half = float(c["_q"]) * sp
                ivs.append({**base, "available": True, "lo": _r(m - half), "hi": _r(m + half),
                            "q_norm": c["q_norm"], "empirical_oof_coverage": c["empirical_oof_coverage"]})
            if sw is not None:
                sw_codes = sw.get("codes") or []
                sw_code = sw_codes[i] if i < len(sw_codes) and sw_codes[i] else "shift_weighted_unavailable"
                ivs[-1]["shift_weighted_unavailable"] = {
                    "code": sw_code,
                    "reason": (shift_weighted or {}).get("reason") or f"shift-weighted conformal refused ({sw_code})",
                }
            elif sl is not None:
                ivs[-1]["selection_aware_unavailable"] = {
                    "code": sl.get("code", "degenerate_proposal_sigma"),
                    "reason": sl.get("reason", "the predictive sd at this proposal is non-finite or zero"),
                }
        gp: list[dict] = []
        for lv in levels:
            cov = float(lv)
            entry: dict = {"coverage": _r(cov), "method": METHOD_GP, "posterior": "observation", "note": GP_NOTE,
                           "coverage_basis": BASIS_MODEL,
                           "coverage_at_proposals_estimate": gp_estimates[cov]}
            if np.isfinite(sp) and sp >= 0:
                half = float(ndtri(0.5 + cov / 2.0)) * sp
                entry.update(available=True, lo=_r(m - half), hi=_r(m + half))
            else:
                entry.update(available=False, lo=None, hi=None)
            gp.append(entry)
        quant: dict[str, Any] = {"basis": METHOD_GP, "posterior": "observation", "note": GP_NOTE,
                                 "coverage_basis": BASIS_MODEL}
        for p in QUANTILE_LEVELS:
            key = f"p{int(round(p * 100)):02d}"
            quant[key] = _r(m + float(ndtri(p)) * sp) if np.isfinite(sp) and sp >= 0 else None
        common = {"incumbent": _r(incumbent), "incumbent_basis": incumbent_basis, "maximize": bool(maximize),
                  "basis": "model", "posterior": "latent", "note": GP_NOTE}
        rows.append({
            "predictive_std": _r(sp) if np.isfinite(sp) else None,
            "intervals": ivs,
            "gp_intervals": gp,
            "quantiles": quant,
            "expected_improvement": {"value": _sig(ei[i]) if np.isfinite(ei[i]) else None,
                                     "method": "analytic_ei_gp_posterior", **common,
                                     "description": EI_DESCRIPTION},
            "p_improve": {"value": _sig(pi[i]) if np.isfinite(pi[i]) else None,
                          "method": "gp_posterior_cdf", **common,
                          "description": P_IMPROVE_DESCRIPTION},
        })
    return rows


def interval_method_summary(
    calibration: Mapping[str, Any], sigma_source: str, selection: Mapping[str, Any] | None = None,
    shift_weighted: Mapping[str, Any] | None = None,
) -> dict:
    """Top-level `interval_method`: how `proposals[].intervals` were built, per
    level, plus what the GP-based fields are. Internal keys are stripped."""
    levels = [{k: v for k, v in lv.items() if not k.startswith("_")} for lv in calibration.get("levels", [])]
    sel_levels = {float(lv["coverage"]): lv for lv in (selection or {}).get("levels", [])}
    sw_levels = {float(lv["coverage"]): lv for lv in (shift_weighted or {}).get("levels", [])}

    def used(cov: float) -> str:
        if shift_weighted is not None:
            sw_lv = sw_levels.get(cov)
            return METHOD_SHIFT_WEIGHTED if sw_lv is not None and sw_lv.get("available") else METHOD_CONFORMAL
        lv = sel_levels.get(cov)
        return METHOD_SELECTION_AWARE if lv is not None and lv.get("available") else METHOD_CONFORMAL

    methods = {used(float(lv["coverage"])) for lv in calibration.get("levels", [])}
    selection_block = None if selection is None else {
        **{k: v for k, v in selection.items() if not k.startswith("_") and k != "levels"},
        "levels": [{k: v for k, v in lv.items() if not k.startswith("_")} for lv in selection.get("levels", [])],
        "score": "abs(y - mu_oof) / sigma_oof over the selected held-out runs",
        "band": "pred +/- q_sel * max(predictive_sd, sigma_floor)",
        "selection": ("in every fold of every CV repeat, the ceil(top_fraction * n_fold) held-out runs the "
                      "fold model ranked best (highest prediction; lowest when minimizing)"),
        "coverage_guarantee": (
            "none: held-out top-ranked runs are a proxy for proposals and the pooled repeats are "
            "correlated; the coverage at proposals is measured in simulation and shipped with the band"
        ),
    }
    if methods == {METHOD_SHIFT_WEIGHTED}:
        top_method = METHOD_SHIFT_WEIGHTED
    elif methods == {METHOD_SELECTION_AWARE}:
        top_method = METHOD_SELECTION_AWARE
    elif methods == {METHOD_CONFORMAL}:
        top_method = METHOD_CONFORMAL
    else:
        top_method = "mixed"
    out = {
        "method": top_method,
        "method_by_level": {f"{float(lv['coverage']):g}": used(float(lv["coverage"]))
                            for lv in calibration.get("levels", [])},
        "selection_aware": selection_block,
        "calibrated_on": CALIBRATED_ON,
        # F02: what the coverage claim rests on, and what was measured where the
        # user acts (the proposals). Per level, same object each proposal carries.
        "coverage_basis": BASIS_HELD_OUT,
        "coverage_at_proposals": {
            f"{float(lv['coverage']):g}": proposal_caveat(used(float(lv["coverage"])), float(lv["coverage"]))
            for lv in calibration.get("levels", [])
        },
        "gp_coverage_at_proposals": {
            f"{float(lv['coverage']):g}": coverage_at_proposals_estimate(METHOD_GP, float(lv["coverage"]))
            for lv in calibration.get("levels", [])
        },
        "score": "abs(y - mu_oof) / sigma_oof",
        "quantile": "k-th smallest score, k = ceil((n + 1) * coverage)",
        "sigma": "gp_predictive_sd",
        "sigma_source": sigma_source,
        "n_calibration": calibration.get("n_calibration", 0),
        "coverage_guarantee": (
            "approximate: out-of-fold scores come from grouped-CV fold models and are not exactly "
            "exchangeable with a proposal from the full-data model"
        ),
        "empirical_oof_coverage_note": (
            "in-sample: counted on the same scores that set q_norm, so it is >= rank / n by construction; "
            "coverage_by_sigma_half shows whether the band adapts to the model's sd"
        ),
        "levels": levels,
        "gp_posterior": {
            "gp_intervals": "observation (latent + observation noise), one new measurement",
            "quantiles": "observation (latent + observation noise), one new measurement",
            "expected_improvement": "latent mean (no observation noise)",
            "p_improve": ("latent mean (no observation noise): P(the model's mean beats the incumbent), "
                          "not P(one new measurement beats it)"),
            "incumbent": ("the value the proposal annotation compares against (best single measurement, or "
                          "best replicate-averaged recipe mean when the replicate-aware surrogate proposed); "
                          "analytic EI is reported for ranking context, the batch itself was chosen by qLogNEI"),
            "note": GP_NOTE,
        },
    }
    if shift_weighted is not None:
        out["shift_weighted"] = {
            **{k: v for k, v in shift_weighted.items() if not k.startswith("_") and k != "levels"},
            "levels": [
                {k: v for k, v in lv.items() if not k.startswith("_")}
                for lv in shift_weighted.get("levels", [])
            ],
            "score": "abs(y - mu_oof) / sigma_oof weighted by selection tilt * covariate density ratio",
            "band": "pred +/- q_weighted * max(predictive_sd, sigma_floor)",
        }
    return out


def conformal_band_caveat(alpha: float) -> dict:
    """`conformal_caveat` for the global +/- `conformal_q` band (F02; the
    arch-safe-now `coverage_not_guaranteed` field, now with the measured
    coverage at proposals and its source)."""
    level = 1.0 - float(alpha)
    est = coverage_at_proposals_estimate("conformal_abs_global", level)
    cav = proposal_caveat("conformal_abs_global", level)
    return {
        "code": "coverage_not_guaranteed",
        "coverage_basis": BASIS_HELD_OUT,
        "message": (
            "The +/- conformal_q band's coverage was measured on held-out past runs. It is not "
            "guaranteed for proposals, especially those far from the data or at the box edge. "
            + cav["message"].split(". ", 1)[1]
        ),
        "caveat_code": CAVEAT_CODE,
        "coverage_at_proposals_estimate": est,
    }


def band_from_summary(mean, sd, method_summary: Mapping[str, Any], level: float):
    """Rebuild the shipped per-proposal band at arbitrary points from the
    response's `interval_method` (benchmarks and tests: the band a proposal at
    those points would carry). Returns `(lo, hi)` arrays, or `(None, None)` when
    the level is unavailable."""
    mu = np.asarray(mean, float).reshape(-1)
    sp = np.asarray(sd, float).reshape(-1)
    sel = method_summary.get("selection_aware") or {}
    for lv in sel.get("levels", []):
        if abs(float(lv["coverage"]) - float(level)) < 1e-9 and lv.get("available"):
            half = float(lv["q_sel"]) * np.maximum(sp, float(sel["sigma_floor"]))
            return mu - half, mu + half
    for lv in method_summary.get("levels", []):
        if abs(float(lv["coverage"]) - float(level)) < 1e-9 and lv.get("available"):
            half = float(lv["q_norm"]) * sp
            return mu - half, mu + half
    return None, None


__all__ = [
    "CALIBRATION_MODES",
    "CALIBRATION_MODE_VAR",
    "METHOD_SELECTION_AWARE",
    "METHOD_SHIFT_WEIGHTED",
    "band_from_summary",
    "calibrate_normalized",
    "calibrate_selection_aware",
    "calibrate_shift_weighted",
    "calibration_mode_setting",
    "conformal_band_caveat", "expected_improvement", "interval_method_summary",
    "probability_of_improvement", "proposal_interval_fields", "proposal_predictive_std",
]
