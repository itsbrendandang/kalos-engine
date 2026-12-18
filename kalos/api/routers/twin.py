"""Kalos portal - `POST /api/twin/bioprocess`: the bioprocess digital twin.

A stateless JSON route, `write` scope like the stateless scale readout: send past
fed-batch runs (time courses of biomass, substrate and product, the starting
volume and the feed profile) plus proposed runs, get back what the fit supports,
a predicted time course and end-of-run values with a model band for each proposed
run (ordered by predicted final product), and, with `validate: true`, the
leave-one-run-out check. Each run and proposed run may state its `vessel` (6-well
plate, microbioreactor, shake flask, then bench, pilot and production bioreactor;
`kalos.twins.vessels`); the response's `progression`
lists every stage in order, ending in the Phase 1 clinical trial stage, which is not
modelled. `scale_up_check: true` predicts the runs in the latest vessel from the
runs in earlier vessels. A run or proposed run may also name its `instrument`
(`kalos.twins.instruments`): catalogue metadata about software access, never a driver;
nothing is sent to an instrument and no prediction changes. The work is `kalos.twins.service.bioprocess_twin_report`.

- Nothing is written: the runs are used for one response and discarded. The tenant
  is `principal.tenant` and is only used to charge the analysis slot.
- Every list in the request and the response is capped (`MAX_RUNS`,
  `MAX_POINTS_PER_RUN`, `MAX_CANDIDATES`, `PREDICTION_POINTS`).
- `kind` on a run has no default: the caller states `measured` or
  `synthetic_reference`. Predictions are `kind: "predicted"`,
  `wet_lab_verified: false`, and carry `level`, `method` and `caveat`.
- The two optional checks (`validate`, `scale_up_check`) refit the model, so their work
  is bounded: `kalos.twins.service.MAX_WORK_VALIDATE` and `MAX_WORK_SCALE_UP` on runs x
  total time points. Above the bound the fit and the predictions are still returned and
  the check answers `not_judged`, naming the bound, the request's size and a fix; the
  response's `check_work` states the metric, the request's value and both bounds. The
  bounds come from timings on the review machine (docs/digital_twins.md 3.6); they are
  not a lowered fit budget or sample count, which are unchanged.
- The report has a wall-clock budget, `kalos.twins.service.ROUTE_TIME_BUDGET_S`, checked
  between units of work (each model evaluation of a fit, each simulation of a band, each
  held-out run). Past it the work stops and the route answers 422
  `{"error", "fix", "code": "time_budget_exceeded", "stage", "elapsed_s", "budget_s"}`:
  the reason, the stage it stopped in, and the check to drop or the runs, time points or
  proposed runs to cut. Nothing partial is returned. A report that finishes in time is
  unchanged. The budget and the measured times are in docs/digital_twins.md 3.6, "Wall-clock budget".
- Data the model cannot use answers 422 `{"error", "code": "invalid_runs"}`; the
  message names the run by position, never by the caller's label or values. A fit
  that cannot support a prediction is a 200 whose predictions are `not_judged`
  with a reason and a fix.
- 503 `engine_busy` with `Retry-After` when no analysis slot is free.
"""
from __future__ import annotations

import functools
import logging
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import AllowInfNan, BaseModel, ConfigDict, Field, StringConstraints
from pydantic import Strict as _Strict

from kalos.api.auth import WRITE, Principal, require_scope
from kalos.runtime.busy import RETRY_AFTER_SECONDS, AnalysisBusy, run_in_slot
from kalos.twins.service import (
    MAX_CANDIDATES,
    MAX_POINTS_PER_RUN,
    MAX_RUNS,
    MIN_POINTS_PER_RUN,
    ROUTE_TIME_BUDGET_S,
    TwinTimeBudgetExceeded,
    bioprocess_twin_report,
)
from kalos.twins.systems import DataError, TwinError

log = logging.getLogger("kalos.portal")

router = APIRouter()

# The clock the route's time budget is read with (tests replace it; it is never the caller's).
_clock = time.monotonic

_Num = Annotated[float, _Strict(), AllowInfNan(False)]
_Label = Annotated[str, _Strict(), StringConstraints(min_length=1, max_length=80)]
_Series = Annotated[list[_Num], Field(min_length=MIN_POINTS_PER_RUN, max_length=MAX_POINTS_PER_RUN)]
# Must equal kalos.twins.vessels.VESSEL_KEYS (tests/twins/test_twins_vessels.py checks it).
_Vessel = Literal[
    "well_plate_6", "microbioreactor", "shake_flask", "bench_bioreactor", "pilot_bioreactor", "production_bioreactor"
]
# Must equal kalos.twins.instruments.INSTRUMENT_KEYS (tests/twins/test_twins_instruments.py checks it).
_Instrument = Literal[
    "beckman_coulter_biolector_xt", "sartorius_ambr_15_cell_culture", "getinge_micro_matrix",
    "pioreactor_pioreactor_20ml", "sartorius_ambr_250_high_throughput", "eppendorf_dasbox_mini_bioreactor_system",
]


class _Feed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: Literal["none", "constant", "exponential", "sampled"]
    rate_l_h: _Num | None = None
    start_h: _Num | None = None
    stop_h: _Num | None = None
    f0_l_h: _Num | None = None
    growth_per_h: _Num | None = None
    max_rate_l_h: _Num | None = None
    t_h: list[_Num] | None = Field(default=None, max_length=MAX_POINTS_PER_RUN)
    rates_l_h: list[_Num] | None = Field(default=None, max_length=MAX_POINTS_PER_RUN)


class _Run(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: _Label
    kind: Literal["measured", "synthetic_reference"]
    v0_l: _Num
    t_h: _Series
    biomass_g_l: _Series
    substrate_g_l: _Series
    product_g_l: _Series
    feed: _Feed
    vessel: _Vessel | None = None
    instrument: _Instrument | None = None


class _Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: _Label
    x0_g_l: _Num
    s0_g_l: _Num
    p0_g_l: _Num
    v0_l: _Num
    duration_h: _Num
    feed: _Feed
    vessel: _Vessel | None = None
    instrument: _Instrument | None = None


class _TwinBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    s_feed_g_l: _Num
    runs: list[_Run] = Field(min_length=1, max_length=MAX_RUNS)
    candidates: list[_Candidate] = Field(default_factory=list, max_length=MAX_CANDIDATES)
    validate_runs: Annotated[bool, _Strict()] = Field(default=False, alias="validate")
    scale_up_check: Annotated[bool, _Strict()] = False


def _invalid(message: str) -> JSONResponse:
    return JSONResponse({"error": message, "code": "invalid_runs"}, status_code=422)


@router.post("/api/twin/bioprocess")
async def bioprocess_twin(
    body: _TwinBody,
    principal: Principal = Depends(require_scope(WRITE)),
) -> JSONResponse:
    request = body.model_dump(by_alias=True, exclude_none=True)
    work = functools.partial(bioprocess_twin_report, request, time_budget_s=ROUTE_TIME_BUDGET_S, clock=_clock)
    try:
        report = await run_in_slot(work, tenant=principal.tenant)
    except AnalysisBusy as busy:
        return JSONResponse(
            {"error": str(busy), "code": "engine_busy"}, status_code=503,
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    except TwinTimeBudgetExceeded as exc:
        # Type only: the reason quotes the request's size.
        log.warning("bioprocess twin refused: %s", type(exc).__name__)
        return JSONResponse(
            {"error": exc.reason, "fix": exc.fix, "code": "time_budget_exceeded", "stage": exc.stage,
             "elapsed_s": round(exc.elapsed_s, 1), "budget_s": exc.budget_s},
            status_code=422,
        )
    except DataError as exc:
        return _invalid(str(exc))
    except TwinError as exc:
        # Type only: a solver message can quote the caller's numbers.
        log.warning("bioprocess twin failed: %s", type(exc).__name__)
        return _invalid("the model could not be fitted to these runs; check the units and the feed profile")
    return JSONResponse(report, status_code=200)
