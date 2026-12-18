"""Write `site/explorer.json`: three SYNTHETIC campaigns run through the real engine, for
the static demo's Explorer workspace (a point map of each campaign's design space).

    python scripts/export_site_explorer.py           # rewrite the file
    python scripts/export_site_explorer.py --check   # regenerate in memory, exit 1 if it differs

Every number in the file comes from the public `kalos.optimization` campaign API run
here, or from plain arithmetic on those rows (PCA by numpy SVD, distances):

- measured runs: each round is `Campaign.recommend` -> a seeded synthetic objective with
  Gaussian noise -> `Campaign.add_observations`. Settings are recorded to the stated
  decimals before they are "run", so the stored rows rebuild the same campaign.
- proposed runs: the campaign's next `recommend` batch, recorded to the same decimals.
- candidates: `SearchSpace.sample(n, "sobol", seed)`, recorded to the same decimals and
  scored by the surrogate the campaign's own strategy fits for that recommendation
  (`kalos.core.surrogate.Surrogate.posterior`) and by that strategy's own acquisition
  (`Strategy.score`, qLogNEI). No prediction is stored for measured runs: on them the
  model's value would be an in-sample fit.
- trust: `Campaign.evaluate()` (grouped cross-validation, then
  `kalos.reliability.assess_predictions`), mapped to the canonical outcome by
  `kalos.util.trust_vocabulary.canonical`.

When the engine's `auto` rule fits no model (too few runs), no candidate is scored and
every predicted and acquisition value is null, with the engine's own reason.

`engine.commit` is the checkout's HEAD (with `-dirty` when kalos/ has uncommitted
changes); `--check` ignores that one key, since committing the file moves HEAD.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("KALOS_TORCH_THREADS", "1")
os.environ.setdefault("KALOS_NO_PAID_CALLS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kalos.optimization import Campaign, Objective, SearchSpace  # noqa: E402
from kalos.optimization.campaign import _Z90, COVERAGE_LEVEL  # noqa: E402
from kalos.util.trust_vocabulary import canonical  # noqa: E402

OUT = ROOT / "site" / "explorer.json"
SEED = 20261218
SIG = 4  # significant digits for values
SIG_COORD = 3  # significant digits for map coordinates (a navigation aid, not a result)
Record = dict[str, Any]


# ----------------------------------------------------------------------- datasets
@dataclass(frozen=True)
class Param:
    key: str
    label: str
    unit: str
    low: float = 0.0
    high: float = 0.0
    decimals: int = 2
    levels: tuple[str, ...] = ()

    @property
    def categorical(self) -> bool:
        return bool(self.levels)


@dataclass(frozen=True)
class Spec:
    id: str
    title: str
    description: str
    objective: str
    objective_label: str
    unit: str
    direction: str
    params: tuple[Param, ...]
    rounds: tuple[int, ...]  # batch size of each measured round
    proposed: int
    candidates: int
    noise_sd: float
    seed: int
    notes: tuple[str, ...] = field(default=())


def _medium_truth(df: pd.DataFrame) -> np.ndarray:
    """Invented titre surface (g/L): a smooth optimum with a glucose x temperature interaction."""
    g = (df["glucose_g_l"] - 6.5) / 3.0
    q = (df["glutamine_mm"] - 4.5) / 2.5
    a = (df["asparagine_mm"] - 3.5) / 3.0
    p = (df["ph"] - 7.05) / 0.25
    t = (df["temperature_c"] - 35.0) / 1.8
    s = (df["seeding_e6_ml"] - 0.6) / 0.3
    core = g**2 + 0.7 * q**2 + 0.4 * a**2 + 1.2 * p**2 + 0.9 * t**2 + 0.5 * s**2 - 0.6 * g * t
    return (3.2 * np.exp(-0.6 * core) + 0.4).to_numpy(dtype=float)


def _mixed_truth(df: pd.DataFrame) -> np.ndarray:
    """Invented peak viable cell density (1e6 cells/mL) with medium- and feed-mode effects."""
    medium = df["basal_medium"].map({"medium_a": 0.0, "medium_b": 1.4, "medium_c": 0.6}).to_numpy(dtype=float)
    mode = df["feed_mode"].map({"bolus": 0.0, "continuous": 0.9}).to_numpy(dtype=float)
    f = ((df["feed_pct"] - 5.5) / 2.0).to_numpy(dtype=float)
    d = ((df["shift_day"] - 5.0) / 1.5).to_numpy(dtype=float)
    p = ((df["ph"] - 7.0) / 0.2).to_numpy(dtype=float)
    return np.asarray(14.0 + medium + mode * (1.0 - 0.3 * f) - 2.2 * f**2 - 1.4 * d**2 - 1.8 * p**2 + 0.5 * f * d,
                      dtype=float)


def _thin_truth(df: pd.DataFrame) -> np.ndarray:
    """Invented ammonium accumulation (mM), lower is better."""
    q = df["glutamine_mm"].to_numpy(dtype=float)
    t = df["temperature_c"].to_numpy(dtype=float)
    p = df["ph"].to_numpy(dtype=float)
    f = df["feed_pct"].to_numpy(dtype=float)
    return np.asarray(1.5 + 0.9 * q + 0.35 * (t - 33.0) + 3.0 * (p - 7.0) ** 2 + 0.08 * (f - 4.0) ** 2, dtype=float)


TRUTH = {"medium": _medium_truth, "mixed": _mixed_truth, "thin": _thin_truth}

SPECS: tuple[Spec, ...] = (
    Spec(
        id="medium", title="Medium screen, six settings",
        description=("A simulated fed-batch medium optimisation over six continuous settings: four rounds "
                     "of runs chosen by the engine, maximising titre."),
        objective="titre_g_l", objective_label="Titre", unit="g/L", direction="maximize",
        params=(
            Param("glucose_g_l", "Glucose", "g/L", 2.0, 10.0, 2),
            Param("glutamine_mm", "Glutamine", "mM", 2.0, 8.0, 2),
            Param("asparagine_mm", "Asparagine", "mM", 0.0, 6.0, 2),
            Param("ph", "pH setpoint", "pH", 6.8, 7.4, 3),
            Param("temperature_c", "Temperature", "°C", 33.0, 37.0, 2),
            Param("seeding_e6_ml", "Seeding density", "1e6 cells/mL", 0.3, 1.0, 3),
        ),
        rounds=(12, 4, 4, 4), proposed=4, candidates=4096, noise_sd=0.08, seed=SEED + 1,
    ),
    Spec(
        id="mixed", title="Basal medium and feed mode",
        description=("A simulated campaign with two categorical settings (basal medium, feed mode) and three "
                     "continuous ones: three rounds of runs chosen by the engine, maximising peak viable "
                     "cell density."),
        objective="peak_vcd_e6_ml", objective_label="Peak viable cell density", unit="1e6 cells/mL",
        direction="maximize",
        params=(
            Param("feed_pct", "Feed volume", "% of initial volume per day", 2.0, 9.0, 2),
            Param("shift_day", "Temperature shift day", "day", 3.0, 7.0, 2),
            Param("ph", "pH setpoint", "pH", 6.8, 7.3, 3),
            Param("basal_medium", "Basal medium", "", levels=("medium_a", "medium_b", "medium_c")),
            Param("feed_mode", "Feed mode", "", levels=("bolus", "continuous")),
        ),
        rounds=(10, 5, 5), proposed=4, candidates=3072, noise_sd=0.4, seed=SEED + 2,
    ),
    Spec(
        id="thin", title="Six runs only (not judged)",
        description=("A simulated campaign with only six runs over four settings, minimising ammonium. The "
                     "engine has too little data to fit a model, so nothing here is predicted."),
        objective="ammonium_mm", objective_label="Ammonium", unit="mM", direction="minimize",
        params=(
            Param("glutamine_mm", "Glutamine", "mM", 2.0, 8.0, 2),
            Param("temperature_c", "Temperature", "°C", 33.0, 37.0, 2),
            Param("ph", "pH setpoint", "pH", 6.8, 7.4, 3),
            Param("feed_pct", "Feed volume", "% of initial volume per day", 2.0, 8.0, 2),
        ),
        rounds=(6,), proposed=4, candidates=3072, noise_sd=0.25, seed=SEED + 3,
    ),
)
SPEC = {s.id: s for s in SPECS}


def space_of(spec: Spec) -> SearchSpace:
    return SearchSpace(
        continuous={p.key: (p.low, p.high) for p in spec.params if not p.categorical},
        categorical={p.key: list(p.levels) for p in spec.params if p.categorical} or None,
    )


def campaign_of(spec: Spec) -> Campaign:
    objective = Objective.maximize(spec.objective) if spec.direction == "maximize" else Objective.minimize(spec.objective)
    return Campaign(space_of(spec), objective, strategy="auto", seed=spec.seed)


def record(spec: Spec, df: pd.DataFrame) -> pd.DataFrame:
    """Settings as written in the run sheet: continuous values to the stated decimals."""
    out = pd.DataFrame({p.key: df[p.key] for p in spec.params})
    for p in spec.params:
        if not p.categorical:
            out[p.key] = out[p.key].astype(float).round(p.decimals).clip(p.low, p.high)
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------- engine run
@dataclass
class Run:
    spec: Spec
    campaign: Campaign
    measured: pd.DataFrame  # settings + objective + round
    proposed: pd.DataFrame  # settings
    info: Record  # last_recommendation_info of the proposal


def run_campaign(spec: Spec) -> Run:
    """The measured rounds and the proposal, through the public ask/tell API."""
    rng = np.random.default_rng(spec.seed)
    campaign = campaign_of(spec)
    frames = []
    for round_no, batch in enumerate(spec.rounds, start=1):
        rows = record(spec, campaign.recommend(batch_size=batch))
        # Recorded to SIG significant digits, exactly as stored, so `replay` rebuilds this campaign.
        rows[spec.objective] = column(TRUTH[spec.id](rows) + spec.noise_sd * rng.standard_normal(len(rows)))
        campaign.add_observations(rows)
        frames.append(rows.assign(round=round_no))
    proposed = record(spec, campaign.recommend(batch_size=spec.proposed))
    return Run(spec, campaign, pd.concat(frames, ignore_index=True), proposed,
               dict(campaign.last_recommendation_info))


def replay(spec: Spec, measured: pd.DataFrame) -> Campaign:
    """Rebuild the campaign from stored measured rows, one `add_observations` per round."""
    campaign = campaign_of(spec)
    for _, rows in measured.groupby("round", sort=True):
        campaign.add_observations(rows.drop(columns="round").reset_index(drop=True))
    return campaign


@dataclass
class Model:
    surrogate: Any
    strategy: Any
    state: Any


def fitted_model(campaign: Campaign) -> Model | None:
    """The surrogate and strategy the campaign uses for a recommendation with no pending
    runs (same state, seed and fit settings as `recommend`), or None when its strategy is
    model-free. Uses the campaign's own `_state` / `_strategy` resolution: the public API
    returns recommendations, not the fitted model."""
    state = campaign._state(np.empty((0, campaign.search_space.dim)))
    strategy = campaign._strategy(state)
    if not strategy.model_based:
        return None
    return Model(state.surrogate(), strategy, state)


def predict(model: Model, space: SearchSpace, settings: pd.DataFrame) -> dict[str, np.ndarray]:
    X = space.encode(settings)
    mean, std = model.surrogate.posterior(X, observation_noise=True)
    acq = model.strategy.score(model.state, X, np.empty((0, space.dim)))
    return {"pred_mean": mean, "pred_std": std, "pred_lo": mean - _Z90 * std, "pred_hi": mean + _Z90 * std,
            "acquisition": np.asarray(acq, dtype=float)}


# ----------------------------------------------------------------------- geometry
def encoded_matrix(spec: Spec, settings: pd.DataFrame) -> np.ndarray:
    """Numeric encoding for the map: continuous values, one-hot for categoricals."""
    cols: list[np.ndarray] = []
    for p in spec.params:
        if p.categorical:
            cols.extend((settings[p.key] == level).to_numpy(dtype=float) for level in p.levels)
        else:
            cols.append(settings[p.key].to_numpy(dtype=float))
    return np.column_stack(cols)


def standardise(M: np.ndarray) -> np.ndarray:
    sd = M.std(axis=0)
    return (M - M.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def pca(Z: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Scores on the first k components and each component's share of total variance."""
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    for i in range(k):  # fix the sign: the largest loading of each component is positive
        if Vt[i, int(np.argmax(np.abs(Vt[i])))] < 0:
            U[:, i], Vt[i] = -U[:, i], -Vt[i]
    var = s**2
    return U[:, :k] * s[:k], var[:k] / var.sum()


def nearest_distance(Z: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = np.empty(len(Z))
    for s in range(0, len(Z), 1024):
        block = Z[s:s + 1024]
        d2 = (block**2).sum(1)[:, None] - 2 * block @ ref.T + (ref**2).sum(1)[None, :]
        out[s:s + 1024] = np.sqrt(np.clip(d2.min(axis=1), 0.0, None))
    return out


# ----------------------------------------------------------------------- JSON
def sig(x: Any, digits: int = SIG) -> float | None:
    if x is None:
        return None
    f = float(x)
    if not math.isfinite(f):
        return None
    if f == 0.0:
        return 0.0
    r = float(f"{f:.{digits}g}")
    return int(r) if r.is_integer() and abs(r) < 1e15 else r


def column(values: np.ndarray | list[Any], digits: int = SIG) -> list[float | None]:
    return [sig(v, digits) for v in values]


def num_field(key: str, label: str, unit: str, source: str, values: list[float | None], *,
              scale: str = "sequential", caveat: str | None = None) -> Record:
    finite = [v for v in values if v is not None]
    return {"key": key, "label": label, "unit": unit, "source": source, "values": values,
            "min": min(finite) if finite else None, "max": max(finite) if finite else None,
            "n_finite": len(finite), "scale": scale, "caveat": caveat}


def group(key: str, label: str, levels: list[tuple[str, str]], codes: list[int]) -> Record:
    return {"key": key, "label": label,
            "levels": [{"key": k, "label": lab, "count": codes.count(i)} for i, (k, lab) in enumerate(levels)],
            "codes": codes}


def trust_of(campaign: Campaign, model: Model | None) -> tuple[Record, Record]:
    report = campaign.evaluate()
    rel = report.reliability
    # Checks that did not pass: failed (`passed` false, with the engine's fix) or not
    # judged (`passed` null; the engine's fix text describes a failure, so none is given).
    reasons = [{"code": r["code"], "plain": r["message"], "passed": r.get("passed"),
                "fix": (r.get("fix") or None) if r.get("passed") is False else None}
               for r in rel["reasons"] if r.get("passed") is not True]
    interval = None
    if model is not None:
        interval = {
            "level": COVERAGE_LEVEL,
            "method": (f"Gaussian predictive interval for a new measurement: mean ± {_Z90:.3f} sd from "
                       "kalos.core.surrogate.Surrogate.posterior(observation_noise=True), the interval whose "
                       "held-out coverage Campaign.evaluate() reports as coverage_90."),
            "caveat": None,
        }
    trust = {"outcome": canonical(rel["state"]).value, "engine_state": rel["state"], "source": rel.get("source"),
             "fix": rel.get("actionable_fix") or None, "reasons": reasons, "interval": interval}
    return trust, {"metrics": report.metrics, "cv": report.cv}


def dataset(spec: Spec) -> Record:
    run = run_campaign(spec)
    space = run.campaign.search_space
    candidates = record(spec, space.sample(spec.candidates, "sobol", seed=spec.seed + 1000))
    settings = pd.concat([run.measured[[p.key for p in spec.params]], run.proposed, candidates], ignore_index=True)
    n_meas, n_prop, n = len(run.measured), len(run.proposed), len(settings)
    kind = [0] * n_meas + [1] * n_prop + [2] * (n - n_meas - n_prop)

    model = fitted_model(run.campaign)
    if model is not None and model.strategy.name != run.info["strategy"]["name"]:
        raise RuntimeError("the refitted strategy is not the one that made the proposal")
    why = run.info["strategy"].get("why")
    preds: dict[str, list[float | None]] = {k: [None] * n for k in
                                            ("pred_mean", "pred_std", "pred_lo", "pred_hi", "acquisition")}
    if model is not None:
        scored = predict(model, space, settings.iloc[n_meas:].reset_index(drop=True))
        for k, v in scored.items():
            preds[k][n_meas:] = column(v)
    missing = None if model is not None else f"Not predicted: {why}."

    Z = standardise(encoded_matrix(spec, settings))
    scores, share = pca(Z)
    nearest = nearest_distance(Z, Z[:n_meas])
    nearest[:n_meas] = 0.0

    unit = spec.unit
    fields = [num_field(p.key, p.label, p.unit, "setting", column(settings[p.key].to_numpy()))
              for p in spec.params if not p.categorical]
    fields.append(num_field("measured", f"{spec.objective_label} (measured, synthetic)", unit, "measured",
                            column(list(run.measured[spec.objective]) + [None] * (n - n_meas))))
    fields += [
        num_field("pred_mean", f"{spec.objective_label} (predicted mean)", unit, "predicted", preds["pred_mean"],
                  caveat=missing),
        num_field("pred_std", f"{spec.objective_label} (predicted sd)", unit, "predicted", preds["pred_std"],
                  scale="uncertainty", caveat=missing),
        num_field("pred_lo", f"{spec.objective_label} (predicted {COVERAGE_LEVEL:.0%} interval, low)", unit,
                  "predicted", preds["pred_lo"], caveat=missing),
        num_field("pred_hi", f"{spec.objective_label} (predicted {COVERAGE_LEVEL:.0%} interval, high)", unit,
                  "predicted", preds["pred_hi"], caveat=missing),
        num_field("acquisition", "Acquisition value (log expected improvement, qLogNEI)", "log", "derived",
                  preds["acquisition"], caveat=missing),
        num_field("nearest_measured_distance", "Distance to nearest measured run", "standardised units",
                  "derived", column(nearest)),
    ]
    n_rounds = len(spec.rounds)
    rounds = [int(r) - 1 for r in run.measured["round"]] + [n_rounds] * (n - n_meas)
    groups = [
        group("kind", "Kind", [("measured", "Measured (synthetic)"), ("proposed", "Proposed by the engine"),
                               ("candidate", "Candidate (scored, not run)")], kind),
        group("round", "Round", [(f"round_{i}", f"Round {i}") for i in range(1, n_rounds + 1)]
              + [("not_run", "Not run")], rounds),
    ]
    for p in spec.params:
        if p.categorical:
            groups.append(group(p.key, p.label, [(lv, lv.replace("_", " ").capitalize()) for lv in p.levels],
                                [p.levels.index(v) for v in settings[p.key]]))

    ids = ([f"m{i + 1}" for i in range(n_meas)] + [f"p{i + 1}" for i in range(n_prop)]
           + [f"c{i + 1}" for i in range(n - n_meas - n_prop)])
    labels = ([f"Run {i + 1} (round {r})" for i, r in enumerate(run.measured["round"])]
              + [f"Proposal {i + 1}" for i in range(n_prop)]
              + [f"Candidate {i + 1}" for i in range(n - n_meas - n_prop)])

    trust, evidence = trust_of(run.campaign, model)
    notes = [
        "All runs are simulated from an invented formula with added noise; nothing here is a lab measurement "
        "(wet_lab_verified: false).",
        f"{n_meas} measured runs in {n_rounds} round(s), {n_prop} runs proposed by the engine "
        f"(strategy {run.info['strategy']['name']}: {why}), and {n - n_meas - n_prop} candidate recipes "
        "from a seeded Sobol design over the search space.",
    ]
    if model is not None:
        notes.append("Predicted values and the acquisition value are given for proposed and candidate recipes "
                     "only; on measured runs the model would be scoring its own training data.")
        cov = evidence["metrics"].get("coverage_90")
        if cov is not None:
            notes.append(f"In the engine's {evidence['cv'].get('method')} cross-validation, the "
                         f"{COVERAGE_LEVEL:.0%} interval contained {cov:.0%} of {evidence['metrics']['n']} "
                         "held-out runs. That is a measured coverage on this data, not a calibration claim.")
    else:
        notes.append(f"No model was fitted for the proposal ({why}), so no recipe is predicted or scored.")
    notes.append("Map positions are a linear projection of the settings only (never of outcomes); they help "
                 "navigation and are not a result.")

    return {
        "id": spec.id, "title": spec.title, "description": spec.description,
        "objective": {"name": spec.objective_label, "unit": unit, "direction": spec.direction},
        "n": n,
        "params": [{"key": p.key, "label": p.label, "unit": p.unit, "kind": "categorical",
                    "levels": list(p.levels)} if p.categorical else
                   {"key": p.key, "label": p.label, "unit": p.unit, "low": p.low, "high": p.high,
                    "kind": "continuous"} for p in spec.params],
        "coords": {"pca": {
            "label": "PCA of recipe settings",
            "method": ("Principal components by numpy SVD of the recipe settings (continuous values, one-hot "
                       "categoricals), each column standardised to zero mean and unit sd over all points of "
                       "this dataset; outcomes are not used."),
            "axes": [{"label": f"PC {i + 1}", "variance_share": sig(share[i])} for i in range(3)],
            "x": column(scores[:, 0], SIG_COORD), "y": column(scores[:, 1], SIG_COORD),
            "z": column(scores[:, 2], SIG_COORD),
        }},
        "fields": fields,
        "groups": groups,
        "rows": {"id": ids, "label": labels},
        "trust": trust,
        "notes": notes,
    }


def _commit() -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    try:
        head = subprocess.run([git, "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,  # noqa: S603
                              check=True).stdout.strip()
        dirty = subprocess.run([git, "status", "--porcelain", "--", "kalos"], cwd=ROOT, capture_output=True,  # noqa: S603
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def document(datasets: list[Record]) -> Record:
    return {"schema": 1, "generated_by": "scripts/export_site_explorer.py", "synthetic": True,
            "engine": {"commit": _commit(), "python": platform.python_version(), "seed": SEED},
            "datasets": datasets}


def encode(doc: Record) -> bytes:
    return (json.dumps(doc, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def comparable(doc: Record) -> Record:
    """The document without `engine.commit`, which committing the file itself changes."""
    return {**doc, "engine": {k: v for k, v in doc["engine"].items() if k != "commit"}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory and exit 1 if site/explorer.json differs")
    args = parser.parse_args(argv)
    start = perf_counter()
    doc = document([dataset(spec) for spec in SPECS])
    if args.check:
        stored = json.loads(OUT.read_bytes()) if OUT.exists() else None
        if stored is None or encode(comparable(stored)) != encode(comparable(doc)):
            print(f"{OUT.relative_to(ROOT)} is stale: rerun python scripts/export_site_explorer.py")
            return 1
        print(f"{OUT.relative_to(ROOT)} is up to date ({perf_counter() - start:.1f} s)")
        return 0
    OUT.write_bytes(encode(doc))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes) in {perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
