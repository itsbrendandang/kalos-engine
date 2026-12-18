"""Bioprocess twin as one stateless call: plain data in, plain JSON-safe data out.

`bioprocess_twin_report(request)` is what `POST /api/twin/bioprocess` runs
(`kalos.api.routers.twin`). It builds the runs, fits `BioprocessTwin`, predicts the
proposed runs and, when asked, runs the leave-one-run-out check. Nothing is stored.

Request (already shape-checked by the route; this module re-checks what the model
needs and raises `DataError` with the run index, never the caller's label):

    {"s_feed_g_l": 400.0,
     "runs": [{"label", "kind": "measured" | "synthetic_reference", "v0_l",
               "t_h": [...], "biomass_g_l": [...], "substrate_g_l": [...],
               "product_g_l": [...], "feed": <feed>, "vessel"?: <vessel>, "instrument"?: <instrument>}],
     "candidates": [{"label", "x0_g_l", "s0_g_l", "p0_g_l", "v0_l", "duration_h",
                     "feed": <feed>, "vessel"?: <vessel>, "instrument"?: <instrument>}],
     "validate": false, "scale_up_check": false}

`<vessel>` is a key of `kalos.twins.vessels.VESSELS` (6-well plate to production
bioreactor). It is stated by the caller, never inferred from the volume, and has no
default. The response's `progression` lists every stage in order with the runs sent
in it, ending in the Phase 1 clinical trial stage, which the twin does not model.
`scale_up_check: true` holds out the runs in the latest vessel and predicts them from
a fit to the runs in earlier vessels (one extra fit).

Both optional checks refit the model, so this synchronous route bounds their work at
`MAX_WORK_VALIDATE` / `MAX_WORK_SCALE_UP` on `CHECK_WORK_METRIC` (runs x total time
points). A request above the bound still gets the fit and the predictions; the check it
asked for comes back `not_judged`, naming the bound, the request's size and a fix. The
response's `check_work` states the metric, the request's value and both bounds.

The route also gives the whole report a wall-clock budget, `ROUTE_TIME_BUDGET_S`
(`time_budget_s=`; library callers and the demo export pass none and are not timed). The
deadline is checked between units of work: before every model evaluation of a fit,
before each simulation of a prediction band, before each held-out run of a check. Past
it the work stops and `TwinTimeBudgetExceeded` is raised with a reason (the stage, the
time used, the request's size) and a fix (the optional check to drop, or the runs, time
points and proposed runs to cut). Nothing partial is returned. A report that finishes
inside the budget is the same, bit for bit, as one computed without a budget: the
checks read the clock and never touch a seed, a draw or an evaluation.

`<instrument>` is a key of `kalos.twins.instruments.INSTRUMENTS`: reference metadata
copied from a public catalogue. It is stated by the caller, never inferred, changes no
prediction, and Kalos sends nothing to the instrument. The response's `instruments`
holds the catalogue entry of each instrument named in the request.

`<feed>` is one of

    {"profile": "none"}
    {"profile": "constant", "rate_l_h", "start_h", "stop_h"?}
    {"profile": "exponential", "f0_l_h", "growth_per_h", "start_h", "stop_h"?, "max_rate_l_h"?}
    {"profile": "sampled", "t_h": [...], "rates_l_h": [...]}

`sampled` is a logged feed rate: the rate at time t is the value at the last sample
at or before t (the first value before the first sample). Nothing is interpolated.

Honesty rules (see `kalos.twins.bioprocess`): `kind` has no default, predictions are
`kind="predicted"` and `wet_lab_verified=False`, a fit that cannot support a
prediction answers `not_judged` with a reason and a fix, and a non-finite number is
sent as `null`, never as a made-up value.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from kalos.twins.bioprocess import (
    OBSERVED,
    BioprocessTwin,
    FeedFn,
    ScaleUpCheck,
    TwinValidation,
    constant_feed,
    exponential_feed,
    feed_peak,
    run_from_measurements,
    scale_up_check_blocker,
)
from kalos.twins.instruments import (
    CATALOGUE,
    CATALOGUE_NOTE,
    INSTRUMENT_KEYS,
    instrument_record,
    vessel_mismatch,
)
from kalos.twins.simulate import simulate
from kalos.twins.systems import DataError
from kalos.twins.vessels import (
    CLINICAL_KEY,
    CLINICAL_LABEL,
    CLINICAL_NOTE,
    DEFINITION_NOTE,
    ONE_PARAMETER_SET_NOTE,
    VESSEL_KEYS,
    VESSEL_LABEL,
    VESSELS,
    vessel_order,
)

MAX_RUNS = 8
MIN_POINTS_PER_RUN = 3
MAX_POINTS_PER_RUN = 60
MAX_CANDIDATES = 6
MAX_DURATION_H = 2000.0
MAX_MAGNITUDE = 1e9  # any number larger than this in g/L, L, L/h or h is a unit error, and stalls the solver
PREDICTION_POINTS = 49  # time points of a predicted trajectory, evenly spaced over the duration
RUN_KINDS = ("measured", "synthetic_reference")
LEVEL = 0.9
SEED = 0
FIT_BUDGET = 600
N_SAMPLES = 200

#: How the work of the two optional checks is measured: runs x total time points in the request.
#: Both checks refit the model: leave-one-run-out refits once per run, the scale-up check once.
CHECK_WORK_METRIC = "runs x total time points"
#: Largest `CHECK_WORK_METRIC` value this route still runs `validate` (leave-one-run-out) for.
MAX_WORK_VALIDATE = 150
#: Largest `CHECK_WORK_METRIC` value this route still runs `scale_up_check` for (one refit, so looser).
MAX_WORK_SCALE_UP = 1200
#: Measured on the review machine, FIT_BUDGET=600 and N_SAMPLES=200, seconds (see docs/digital_twins.md
#: 3.6). The bounds were meant to keep the fit plus the check near 30 s. They do for the scale-up
#: check, not for `validate`: at work <= 150, many short runs make leave-one-run-out slow (7 runs x 3
#: points with both checks took 72 s there); `ROUTE_TIME_BUDGET_S` below caps what that costs.
CHECK_WORK_MEASURED = (
    "measured here (fit budget 600, 200 samples): 3 runs x 13 points (work 117) fit 4.8 s, "
    "leave-one-run-out 15.2 s; 4 x 15 (240) fit 10.0 s, check 34.1 s, scale-up 6.6 s; "
    "5 x 16 (400) fit 12.6 s, check 52.9 s, scale-up 8.5 s; 8 x 60 (3840, the largest request the "
    "route accepts) fit 24.2 s, check 173.1 s, scale-up 16.9 s"
)
CHECK_WORK_NOTE = (
    "The two optional checks refit the model (leave-one-run-out once per run, the scale-up check once), "
    f"so their cost grows with {CHECK_WORK_METRIC}. Above the bound the check that was asked for is "
    "reported as not_judged with its reason and a fix, while the fit and the predictions are still "
    f"computed in full. {CHECK_WORK_MEASURED}."
)

#: Wall-clock budget of one `POST /api/twin/bioprocess` report, in seconds. The route passes it;
#: library callers and scripts/export_site_twin.py are not budgeted unless they pass `time_budget_s`.
#: Sized so every request the route accepts today finishes on the measured timings with headroom
#: (docs/digital_twins.md 3.6, "Wall-clock budget"); it is above the 30 s many proxies cut at, see there for the trade-off.
ROUTE_TIME_BUDGET_S = 150.0
#: Stages of a report, in the order they run. The deadline names the one it stopped in.
STAGES = ("fit", "fitted curves", "predictions", "validate", "scale_up_check")


class TwinTimeBudgetExceeded(Exception):
    """The report ran past its wall-clock budget and was stopped; nothing partial is returned.

    `reason` and `fix` are built from the request's size and the measured elapsed time,
    never from the caller's labels or values."""

    def __init__(self, reason: str, fix: str, *, stage: str, elapsed_s: float, budget_s: float) -> None:
        super().__init__(reason)
        self.reason, self.fix, self.stage = reason, fix, stage
        self.elapsed_s, self.budget_s = float(elapsed_s), float(budget_s)


class _OutOfTime(Exception):
    """Internal: raised by `_Deadline` from inside the fit or a prediction to unwind the work."""


class _Deadline:
    """Cooperative wall-clock deadline: `check()` is called between units of work."""

    def __init__(self, budget_s: float, clock: Callable[[], float]) -> None:
        self.budget_s = float(budget_s)
        self.clock = clock
        self.start = clock()
        self.stage = STAGES[0]
        self.stage_done: dict[str, float] = {}

    def elapsed(self) -> float:
        return self.clock() - self.start

    def enter(self, stage: str) -> None:
        """Close the current stage (recording when it ended) and check the deadline in the next."""
        self.stage_done[self.stage] = self.elapsed()
        self.stage = stage
        self.check()

    def check(self) -> None:
        if self.elapsed() > self.budget_s:
            raise _OutOfTime


def _out_of_time(deadline: _Deadline, *, n_runs: int, n_points: int, n_candidates: int,
                 checks: Sequence[str]) -> TwinTimeBudgetExceeded:
    """The refusal for a report stopped at `deadline.stage`: what ran, what to send instead."""
    stage, budget = deadline.stage, deadline.budget_s
    elapsed = deadline.elapsed()
    reason = (f"stopped after {elapsed:.1f} s, past this route's budget of {budget:g} s, while computing "
              f"'{stage}' for {n_runs} run(s) with {n_points} time points in all and {n_candidates} proposed "
              "run(s). Nothing was returned: no fit, prediction or check from this request stands in for "
              "the full answer.")
    fixes: list[str] = []
    if stage in ("validate", "scale_up_check"):
        before = deadline.stage_done.get("predictions")
        took = f" (they took {before:.1f} s of the {budget:g} s here)" if before is not None else ""
        fixes.append(f"send the request again with '{stage}' false: the fit and the predictions finished "
                     f"inside the budget{took}")
        other = [c for c in checks if c != stage]
        if other:
            fixes.append(f"'{other[0]}' was also requested and refits the model too; leave it out as well if "
                         "the retry runs out of time")
    else:
        if checks:
            fixes.append("leave out " + " and ".join(f"'{c}'" for c in checks) + " (each refits the model)")
        fixes.append(f"send fewer runs or fewer time points per run than this request's {n_runs} run(s) "
                     f"and {n_points} time points: the fit simulates every time point of every run at each "
                     "model evaluation")
        if stage == "predictions" and n_candidates:
            fixes.append(f"send fewer proposed runs than {n_candidates} (each is simulated {N_SAMPLES} "
                         "times for its band)")
    fixes.append("retry when the engine is less busy, or run the report through the Python API "
                 "(kalos.twins.service.bioprocess_twin_report), which has no time budget")
    return TwinTimeBudgetExceeded(reason, "; ".join(fixes), stage=stage, elapsed_s=elapsed, budget_s=budget)


MODEL_NOTE = (
    "Fed-batch model: Monod growth, Luedeking-Piret product formation, known feed. It has no oxygen "
    "limitation, product or substrate inhibition, pH or temperature effect."
)


def json_safe(value: Any) -> Any:
    """`value` with numpy types converted and every non-finite float replaced by None."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    return value


def _num(spec: Mapping[str, Any], key: str, where: str, *, default: float | None = None) -> float:
    raw = spec.get(key)
    if raw is None:
        if default is None:
            raise DataError(f"{where}: '{key}' is required")
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise DataError(f"{where}: '{key}' must be a finite number")
    if abs(float(raw)) > MAX_MAGNITUDE:
        raise DataError(f"{where}: '{key}' is larger than {MAX_MAGNITUDE:g}; check the units")
    return float(raw)


def sampled_feed(t_h: Sequence[float], rate_l_h: Sequence[float]) -> FeedFn:
    """Logged feed rate, held from each sample until the next one."""
    t = np.asarray(t_h, float).reshape(-1)
    r = np.asarray(rate_l_h, float).reshape(-1)
    if t.shape[0] != r.shape[0] or t.shape[0] < 1:
        raise DataError("a sampled feed needs one rate per time point")
    if not (np.isfinite(t).all() and np.isfinite(r).all()) or (r < 0).any():
        raise DataError("a sampled feed needs finite times and finite rates >= 0")
    if (r > MAX_MAGNITUDE).any():
        raise DataError(f"a sampled feed rate is larger than {MAX_MAGNITUDE:g} L/h; check the units")
    if (np.diff(t) <= 0).any():
        raise DataError("sampled feed times must be strictly increasing")

    def feed(x: float) -> float:
        i = int(np.searchsorted(t, x, side="right")) - 1
        return float(r[max(i, 0)])

    feed.breakpoints = tuple(float(x) for x in t)  # type: ignore[attr-defined]
    return feed


def build_feed(spec: Mapping[str, Any] | None, where: str) -> FeedFn | None:
    if not isinstance(spec, Mapping):
        raise DataError(f"{where}: 'feed' is required; use {{\"profile\": \"none\"}} for a batch run")
    profile = spec.get("profile")
    try:
        if profile == "none":
            return None
        if profile == "constant":
            return constant_feed(_num(spec, "rate_l_h", where), start=_num(spec, "start_h", where),
                                 stop=_num(spec, "stop_h", where, default=math.inf))
        if profile == "exponential":
            return exponential_feed(_num(spec, "f0_l_h", where), _num(spec, "growth_per_h", where),
                                    start=_num(spec, "start_h", where),
                                    stop=_num(spec, "stop_h", where, default=math.inf),
                                    max_rate=_num(spec, "max_rate_l_h", where, default=math.inf))
        if profile == "sampled":
            return sampled_feed(spec.get("t_h") or [], spec.get("rates_l_h") or [])
    except DataError as exc:
        raise DataError(str(exc) if str(exc).startswith(where) else f"{where}: {exc}") from None
    raise DataError(f"{where}: feed profile must be none, constant, exponential or sampled")


def _vessel(spec: Mapping[str, Any], where: str) -> str | None:
    raw = spec.get("vessel")
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in VESSEL_LABEL:
        raise DataError(f"{where}: 'vessel' must be one of {list(VESSEL_KEYS)}, or left out when it is not known")
    return raw


def _instrument(spec: Mapping[str, Any], where: str) -> str | None:
    raw = spec.get("instrument")
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in INSTRUMENT_KEYS:
        raise DataError(f"{where}: 'instrument' must be one of {list(INSTRUMENT_KEYS)}, or left out")
    return raw


def _instruments(summaries: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Catalogue entries of the instruments named in the request, with who named them."""
    stated = []
    for key in INSTRUMENT_KEYS:
        runs = [s for s in summaries if s.get("instrument") == key]
        proposed = [c for c in candidates if c.get("instrument") == key]
        if not runs and not proposed:
            continue
        notes = sorted({n for n in (vessel_mismatch(key, x.get("vessel")) for x in (*runs, *proposed)) if n})
        stated.append({**instrument_record(key), "runs": [s["label"] for s in runs],
                       "proposed": [c["label"] for c in proposed], "vessel_notes": notes})
    return {"stated": stated,
            "n_runs_unstated": sum(1 for s in summaries if s.get("instrument") is None),
            "proposed_unstated": [c["label"] for c in candidates if c.get("instrument") is None],
            "catalogue": dict(CATALOGUE), "note": CATALOGUE_NOTE}


def _progression(summaries: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every stage in order, with the runs sent in it. Counts and volumes are from the request."""
    stages: list[dict[str, Any]] = []
    for key, label in VESSELS:
        here = [s for s in summaries if s["vessel"] == key]
        vols = [float(s["v0_l"]) for s in here]
        stages.append({"key": key, "label": label, "kind": "vessel", "modelled": True, "n_runs": len(here),
                       "runs": [s["label"] for s in here],
                       "v0_l_min": min(vols) if vols else None, "v0_l_max": max(vols) if vols else None,
                       "proposed": [c["label"] for c in candidates if c.get("vessel") == key], "note": ""})
    stages.append({"key": CLINICAL_KEY, "label": CLINICAL_LABEL, "kind": "clinical", "modelled": False,
                   "n_runs": 0, "runs": [], "v0_l_min": None, "v0_l_max": None, "proposed": [],
                   "note": CLINICAL_NOTE})
    vessels = [s["vessel"] for s in summaries]
    blocker = scale_up_check_blocker(vessels)
    stated = sorted({v for v in vessels if v is not None}, key=vessel_order)
    return {"stages": stages,
            "n_runs_unstated": sum(1 for v in vessels if v is None),
            "proposed_unstated": [c["label"] for c in candidates if c.get("vessel") is None],
            "fitted_vessels": stated,
            "scale_up_check": {"possible": blocker is None,
                               "reason": blocker[0] if blocker else "",
                               "fix": blocker[1] if blocker else "",
                               "held_out_vessel": stated[-1] if blocker is None else None},
            "note": ONE_PARAMETER_SET_NOTE, "definition_note": DEFINITION_NOTE}


def _peak_feed(feed: FeedFn | None, t0: float, t1: float) -> float:
    return feed_peak(feed, t0, t1)


def _build_runs(specs: Sequence[Mapping[str, Any]]) -> tuple[list[Any], list[dict[str, Any]]]:
    if not 1 <= len(specs) <= MAX_RUNS:
        raise DataError(f"send between 1 and {MAX_RUNS} runs")
    runs, summaries = [], []
    for i, spec in enumerate(specs):
        where = f"run {i + 1}"
        kind = spec.get("kind")
        if kind not in RUN_KINDS:
            raise DataError(f"{where}: 'kind' must be stated as one of {list(RUN_KINDS)}; it has no default")
        t = spec.get("t_h") or []
        if not MIN_POINTS_PER_RUN <= len(t) <= MAX_POINTS_PER_RUN:
            raise DataError(f"{where}: needs between {MIN_POINTS_PER_RUN} and {MAX_POINTS_PER_RUN} time points")
        tt = np.asarray(t, float)
        if not np.isfinite(tt).all() or (np.diff(tt) <= 0).any():
            raise DataError(f"{where}: times must be finite and strictly increasing")
        label = str(spec.get("label") or where)
        feed = build_feed(spec.get("feed"), where)
        vessel = _vessel(spec, where)
        try:
            run = run_from_measurements(tt, spec.get("biomass_g_l") or [], spec.get("substrate_g_l") or [],
                                        spec.get("product_g_l") or [], v0=_num(spec, "v0_l", where),
                                        kind=str(kind), feed=feed, label=label, vessel=vessel)
        except DataError as exc:
            raise DataError(str(exc) if str(exc).startswith(where) else f"{where}: {exc}") from None
        if (run.observations < 0).any():
            raise DataError(f"{where}: concentrations must be >= 0")
        if float(run.observations.max()) > MAX_MAGNITUDE:
            raise DataError(f"{where}: a concentration is larger than {MAX_MAGNITUDE:g} g/L; check the units")
        if not float(tt[-1] - tt[0]) <= MAX_DURATION_H:
            raise DataError(f"{where}: the run spans more than {MAX_DURATION_H:g} h")
        runs.append(run)
        summaries.append({"label": label, "kind": kind, "n_points": int(tt.shape[0]),
                          "duration_h": float(tt[-1] - tt[0]), "v0_l": float(run.meta["v0"]),
                          "vessel": vessel, "instrument": _instrument(spec, where),
                          "peak_feed_l_h": _peak_feed(feed, float(tt[0]), float(tt[-1]))})
    return runs, summaries


def _build_candidates(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if len(specs) > MAX_CANDIDATES:
        raise DataError(f"send at most {MAX_CANDIDATES} proposed runs")
    out = []
    for i, spec in enumerate(specs):
        where = f"proposed run {i + 1}"
        duration = _num(spec, "duration_h", where)
        if not 0 < duration <= MAX_DURATION_H:
            raise DataError(f"{where}: 'duration_h' must be > 0 and at most {MAX_DURATION_H:g}")
        s0 = tuple(_num(spec, k, where) for k in ("x0_g_l", "s0_g_l", "p0_g_l", "v0_l"))
        if min(s0[:3]) < 0 or s0[3] <= 0:
            raise DataError(f"{where}: starting concentrations must be >= 0 and the volume > 0")
        out.append({"label": str(spec.get("label") or where), "s0": s0,
                    "t_eval": np.linspace(0.0, duration, PREDICTION_POINTS),
                    "feed": build_feed(spec.get("feed"), where), "vessel": _vessel(spec, where),
                    "instrument": _instrument(spec, where)})
    return out


def _fitted_curves(twin: BioprocessTwin, deadline: _Deadline | None = None) -> list[dict[str, Any]]:
    """The fitted model on each run's own time points (a fit, not a prediction of a new run)."""
    if twin.result is None or twin.result.theta_hat is None:
        return []
    curves: list[dict[str, Any]] = []
    for run in twin.runs:
        if deadline is not None:
            deadline.check()  # outside the try below, which turns a failed integration into a gap
        try:
            sim = simulate(twin.system, twin.result.theta_hat, run.s0, run.t, run.u, kind="predicted",
                           method="LSODA", rtol=1e-7, atol=1e-9)
        except Exception:  # noqa: BLE001 - a run the fitted model cannot integrate has no curve
            curves.append({"label": run.label, "t": None, "fit": None})
            continue
        curves.append({"label": run.label, "t": run.t, "fit": sim.observations})
    return curves


def _over_bound(check: str, work: int, bound: int, n_runs: int, n_points: int) -> tuple[str, str]:
    """(reason, fix) for a check that was requested and not run because the request is too big."""
    return (
        f"requested and not run: {n_runs} run(s) x {n_points} time points = {work} ({CHECK_WORK_METRIC}), "
        f"above the bound of {bound} this route applies to '{check}'. The fit and the predictions in this "
        "response were computed in full; this check was not started, and no number here stands in for it.",
        "send fewer runs or fewer samples per run, or run the check through the Python API "
        f"(kalos.twins.bioprocess.BioprocessTwin.{'validate' if check == 'validate' else 'validate_scale_up'}), "
        "which has no bound",
    )


def _check_work(runs: Sequence[Any]) -> tuple[int, int]:
    """(work in `CHECK_WORK_METRIC`, total time points) of these runs."""
    n_points = int(sum(len(r.t) for r in runs))
    return len(runs) * n_points, n_points


def bioprocess_twin_report(request: Mapping[str, Any], *, budget: int = FIT_BUDGET,
                           n_samples: int = N_SAMPLES, bound_checks: bool = True,
                           time_budget_s: float | None = None,
                           clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Fit, predict and (optionally) validate. Raises `DataError` for input the model cannot use.

    `bound_checks=False` runs the two optional checks whatever their size. It is for offline
    callers (the demo export, a notebook); the HTTP route always keeps the bound.

    `time_budget_s` (seconds, read through `clock`) stops the work cooperatively once it is
    spent and raises `TwinTimeBudgetExceeded`; None (the default) never reads the clock.
    """
    s_feed = _num(request, "s_feed_g_l", "request")
    if s_feed <= 0:
        raise DataError("request: 's_feed_g_l' (substrate concentration of the feed, g/L) must be > 0")
    runs, summaries = _build_runs(request.get("runs") or [])
    candidates = _build_candidates(request.get("candidates") or [])
    work, n_points = _check_work(runs)
    if time_budget_s is None:
        return _report(request, s_feed, runs, summaries, candidates, work, n_points, budget=budget,
                       n_samples=n_samples, bound_checks=bound_checks, deadline=None)
    deadline = _Deadline(time_budget_s, clock)
    try:
        return _report(request, s_feed, runs, summaries, candidates, work, n_points, budget=budget,
                       n_samples=n_samples, bound_checks=bound_checks, deadline=deadline)
    except _OutOfTime:
        # Only the checks this request would run: one over its work bound costs nothing to leave in.
        checks = [c for c, bound in (("validate", MAX_WORK_VALIDATE), ("scale_up_check", MAX_WORK_SCALE_UP))
                  if request.get(c) and (not bound_checks or work <= bound)]
        raise _out_of_time(deadline, n_runs=len(runs), n_points=n_points, n_candidates=len(candidates),
                           checks=checks) from None


def _report(request: Mapping[str, Any], s_feed: float, runs: list[Any], summaries: list[dict[str, Any]],
            candidates: list[dict[str, Any]], work: int, n_points: int, *, budget: int, n_samples: int,
            bound_checks: bool, deadline: _Deadline | None) -> dict[str, Any]:
    def stage(name: str) -> None:
        if deadline is not None:
            deadline.enter(name)

    twin = BioprocessTwin(s_feed=s_feed, level=LEVEL, n_samples=n_samples, seed=SEED,
                          tick=None if deadline is None else deadline.check).fit(runs, budget=budget)
    # The fitted curves use no random draw, so computing them here, before the predictions,
    # leaves every number as it was; it lets the deadline say "the fit and predictions finished".
    stage("fitted curves")
    fitted = _fitted_curves(twin, deadline)
    stage("predictions")
    predictions = [p.to_dict() for p in twin.rank_candidates(candidates)] if candidates else []
    kinds = sorted({r.kind for r in runs})

    validation = None
    if request.get("validate"):
        if not bound_checks or work <= MAX_WORK_VALIDATE:
            stage("validate")
            validation = twin.validate().to_dict()
        else:
            reason, fix = _over_bound("validate", work, MAX_WORK_VALIDATE, len(runs), n_points)
            validation = TwinValidation("not_judged", reason=reason, fix=fix, n_runs=len(runs), level=LEVEL,
                                        data_kinds=kinds).to_dict()
    scale_up = None
    if request.get("scale_up_check"):
        if not bound_checks or work <= MAX_WORK_SCALE_UP:
            stage("scale_up_check")
            scale_up = twin.validate_scale_up().to_dict()
        else:
            reason, fix = _over_bound("scale_up_check", work, MAX_WORK_SCALE_UP, len(runs), n_points)
            scale_up = ScaleUpCheck("not_judged", reason=reason, fix=fix, level=LEVEL,
                                    data_kinds=kinds).to_dict()
    return json_safe({
        "twin": twin.status(),
        "model": {"name": twin.system.name, "note": MODEL_NOTE, "s_feed_g_l": s_feed, "level": LEVEL,
                  "seed": SEED, "n_samples": n_samples, "observation_names": list(OBSERVED),
                  "units": {"X": "g/L", "S": "g/L", "P": "g/L", "t": "h"}},
        "runs": summaries,
        "progression": _progression(summaries, candidates),
        "instruments": _instruments(summaries, candidates),
        "data_kinds": kinds,
        "fitted": fitted,
        "predictions": predictions,
        "ranked_by": "P",
        "validation": validation,
        "validation_requested": bool(request.get("validate")),
        "scale_up_check": scale_up,
        "scale_up_check_requested": bool(request.get("scale_up_check")),
        "check_work": {"metric": CHECK_WORK_METRIC, "n_runs": len(runs), "n_points": n_points, "work": work,
                       "bound_validate": MAX_WORK_VALIDATE, "bound_scale_up": MAX_WORK_SCALE_UP,
                       "bounds_applied": bool(bound_checks),
                       "validate_within_bound": work <= MAX_WORK_VALIDATE,
                       "scale_up_check_within_bound": work <= MAX_WORK_SCALE_UP,
                       "note": CHECK_WORK_NOTE},
    })
