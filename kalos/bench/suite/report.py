"""Tables and figures from a tier's raw JSONL. Every number is computed here from
`benchmarks/results/kalos2/<tier>.jsonl`; nothing is typed in by hand.

`write_report(tier)` writes `<tier>_tables.md`, `<tier>_summary.json` and PNG figures
under `benchmarks/results/kalos2/`, and replaces the block between
`<!-- BEGIN GENERATED:<tier> -->` / `<!-- END GENERATED:<tier> -->` in
docs/benchmark_results.md (the hand-written reading around the block is preserved).

How failed units enter the statistics: a unit that crashed keeps the regret it had
reached at the crash (the initial-design regret if it crashed before round 1) and its
curve is padded with that value. Unavailable / unsupported units enter no statistic.
Seeds are included in a table only if EVERY method in that table has a record for
that (problem, seed), so all methods are compared on the same seeds.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import stats
from .runner import RESULTS_DIR, TARGET_FRACTION, latest_records, load_records

DOC = Path("docs/benchmark_results.md")
REFERENCES = ("kalos_baseline", "baybe_default")
METHOD_ORDER = ("kalos_baseline", "kalos_matern", "kalos_turbo_matern", "kalos_turbo_matern_fit1", "kalos_auto", "kalos_turbo",
                "kalos_thompson", "kalos_pareto", "baybe_default", "baybe_pareto",
                "baybe_tuned", "botorch_reference", "optuna_tpe", "random", "sobol", "lhs")
# Fixed colour per method (entity, not rank). Categorical slots validated with the dataviz
# palette validator on a white surface; grey shades are the model-free reference designs.
COLORS = {"kalos_baseline": "#257de0", "baybe_default": "#f47230", "botorch_reference": "#00b894",
          "optuna_tpe": "#f2a600", "kalos_auto": "#6a4ce2", "kalos_turbo": "#ee7fac",
          "kalos_thompson": "#008a17", "baybe_tuned": "#ec4647",
          "kalos_matern": "#0b3d91", "kalos_turbo_matern": "#a8327d", "kalos_turbo_matern_fit1": "#d98cc0",
          "kalos_pareto": "#257de0", "baybe_pareto": "#f47230",
          "random": "#666666", "sobol": "#9c9c9c", "lhs": "#bdbdbd"}
STYLES = {"random": ":", "sobol": "--", "lhs": "-."}


def _g(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}g}"


def _curve(r: dict[str, Any]) -> list[float] | None:
    """Regret curve padded to n_iter for crashed units; None for multi-objective / unusable."""
    if r.get("f_star") is None or r.get("init_best_true") is None:
        return None
    init = r["init_best_true"] - r["f_star"]
    c = [x for x in (r.get("regret") or []) if x is not None]
    last = c[-1] if c else init
    return c + [last] * (r["n_iter"] - len(c))


def analyse(records: list[dict[str, Any]]) -> dict[str, Any]:
    """All statistics for a tier, as a JSON-serialisable dict."""
    recs = latest_records(records)
    status = Counter((r["method"], r["status"]) for r in recs)
    usable = [r for r in recs if r["status"] in ("ok", "failed") and _curve(r) is not None]
    by: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for r in usable:
        by[r["problem"]][r["method"]][r["seed"]] = r
    problems = [p for p in dict.fromkeys(r["problem"] for r in recs) if p in by]
    methods = [m for m in METHOD_ORDER if any(m in by[p] for p in problems)]
    out: dict[str, Any] = {"problems": problems, "methods": methods, "target_fraction": TARGET_FRACTION,
                           "status": {f"{m}|{s}": n for (m, s), n in sorted(status.items())},
                           "per_problem": {}, "paired": {}}
    metrics: dict[str, dict[str, dict[str, dict[int, float]]]] = {"final_regret": {}, "log_auc": {}}
    for p in problems:
        seeds = sorted(set.intersection(*[set(by[p][m]) for m in methods if m in by[p]]))
        present = [m for m in methods if m in by[p]]
        ref = by[p][present[0]][seeds[0]] if seeds else None
        entry: dict[str, Any] = {"n_seeds": len(seeds), "seeds": seeds, "methods": {},
                                 "n_init": ref["n_init"] if ref else None, "n_iter": ref["n_iter"] if ref else None,
                                 "q": ref["q"] if ref else None, "dim": ref["dim"] if ref else None}
        metrics["final_regret"][p], metrics["log_auc"][p] = {}, {}
        for m in present:
            rs = [by[p][m][s] for s in seeds]
            curves = np.array([_curve(r) for r in rs], float) if rs else np.empty((0, 0))
            final = {s: float(c[-1]) for s, c in zip(seeds, curves, strict=True)}
            auc = {s: stats.log_regret_auc(c) for s, c in zip(seeds, curves, strict=True)}
            ett = [stats.evals_to_target(c, r["init_best_true"] - r["f_star"], TARGET_FRACTION, r["q"])
                   for r, c in zip(rs, curves, strict=True)]
            hit = [e for e in ett if e is not None]
            asks = [x for r in rs for x in r.get("ask_s") or []]
            fits = [x for r in rs for x in r.get("fit_s") or [] if x is not None]
            metrics["final_regret"][p][m], metrics["log_auc"][p][m] = final, auc
            entry["methods"][m] = {
                "final_regret": stats.describe(list(final.values())),
                "log_auc": stats.describe(list(auc.values())),
                "evals_to_target_median_of_successes": float(np.median(hit)) if hit else None,
                "success_prob": len(hit) / len(ett) if ett else None,
                "n_crashed": sum(r["status"] == "failed" for r in rs),
                "ask_s_median": float(np.median(asks)) if asks else None,
                "ask_s_p90": float(np.percentile(asks, 90)) if asks else None,
                "fit_s_median": float(np.median(fits)) if fits else None,
                "peak_rss_mb_median": float(np.median([r["peak_rss_mb"] for r in rs])) if rs else None,
                "violations": sum(r.get("n_constraint_violations", 0) for r in rs),
                "failed_evaluations": sum(r.get("n_failed_evaluations", 0) for r in rs),
                "curve_median": np.median(curves, 0).tolist() if len(curves) else [],
                "curve_q25": np.percentile(curves, 25, 0).tolist() if len(curves) else [],
                "curve_q75": np.percentile(curves, 75, 0).tolist() if len(curves) else [],
            }
        out["per_problem"][p] = entry
    # paired comparisons: every other method vs each reference, Holm across problems
    for ref_m in REFERENCES:
        for metric, table in metrics.items():
            for m in methods:
                if m == ref_m:
                    continue
                rows = {p: stats.paired(table[p][m], table[p][ref_m], boot_seed=17)
                        for p in problems if m in table[p] and ref_m in table[p] and table[p][m]}
                rows = {p: r for p, r in rows.items() if r.get("n", 0) > 0}
                adj = stats.holm({p: r["wilcoxon_p"] for p, r in rows.items()})
                for p, r in rows.items():
                    r["holm_p"] = adj[p]
                out["paired"][f"{metric}|{m}|vs|{ref_m}"] = rows
    hv: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["status"] == "ok" and r.get("final_hv") is not None:
            hv[r["problem"]][r["method"]].append(float(r["final_hv"]))
    out["hypervolume"] = {p: {m: {**stats.describe(v), "max_hv": next(
        (r.get("max_hv") for r in recs if r["problem"] == p), None)} for m, v in ms.items()} for p, ms in hv.items()}
    out["failures"] = [{"problem": r["problem"], "method": r["method"], "seed": r["seed"],
                        "rounds_completed": r.get("rounds_completed"), "error": r.get("error")}
                       for r in recs if r["status"] == "failed"]
    out["not_run"] = sorted({(r["method"], r["status"], (r.get("error") or "")[:160]) for r in recs
                             if r["status"] in ("unavailable", "unsupported")})
    out["env"] = next((r["env"] for r in recs if r.get("env")), None)
    out["git_shas"] = sorted({(r.get("env") or {}).get("git_sha") or "unknown" for r in recs})
    out["n_records_raw"] = len(records)
    out["n_units"] = len(recs)
    return out


def _tables(tier: str, a: dict[str, Any]) -> str:
    L: list[str] = []
    P, M = a["problems"], a["methods"]
    ns = [a["per_problem"][p]["n_seeds"] for p in P]
    L.append(f"Tier `{tier}`: {a['n_units']} units ({a['n_records_raw']} raw lines) in "
             f"`benchmarks/results/kalos2/{tier}.jsonl` (+ `{tier}.part-*.jsonl`). **Seeds per problem shared by every method: "
             f"min {min(ns) if ns else 0}, max {max(ns) if ns else 0}**"
             + (" - SHORT of the 30-seed target." if ns and min(ns) < 30 else " (30-seed target met).")
             + " All problems are SYNTHETIC test functions. Lower is better in every table.")
    L.append("")
    L.append("Unit status counts (method: status=n): "
             + "; ".join(f"{k.replace('|', ': ')}={v}" for k, v in a["status"].items()) + ".")
    L.append("")
    L.append("| problem | d | n_init | BO evals | seeds |")
    L.append("|---|---|---|---|---|")
    for p in P:
        e = a["per_problem"][p]
        L.append(f"| {p} | {e['dim']} | {e['n_init']} | {e['n_iter']} x q={e['q']} | {e['n_seeds']} |")

    def grid(title: str, cell: Any, bold: str | None = None) -> None:
        L.extend(["", f"**{title}**", "", "| problem | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)])
        for p in P:
            ms = a["per_problem"][p]["methods"]
            vals = {m: ms[m][bold]["median"] for m in M if m in ms} if bold else {}
            best = min(vals.values()) if vals else None
            cells = []
            for m in M:
                if m not in ms:
                    cells.append("not run")
                    continue
                txt = cell(ms[m])
                cells.append(f"**{txt}**" if best is not None and vals[m] == best else txt)
            L.append(f"| {p} | " + " | ".join(cells) + " |")

    grid("Final simple regret: median [q25, q75] (bold = lowest median in the row)",
         lambda s: f"{_g(s['final_regret']['median'])} [{_g(s['final_regret']['q25'])}, {_g(s['final_regret']['q75'])}]",
         "final_regret")
    grid("Final simple regret: mean +/- sd",
         lambda s: f"{_g(s['final_regret']['mean'])} +/- {_g(s['final_regret']['std'])}")
    grid("Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width]"
         " (bold = lowest median)",
         lambda s: f"{_g(s['log_auc']['median'])} [{_g(s['log_auc']['iqr'])}]", "log_auc")
    grid(f"Evaluations to target (regret <= {a['target_fraction']} x initial-design regret): "
         "median over successful seeds / success probability",
         lambda s: f"{_g(s['evals_to_target_median_of_successes'])} / {s['success_prob']:.2f}")
    grid("Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)",
         lambda s: f"{_g(s['ask_s_median'])} / {_g(s['ask_s_p90'])}")
    grid("Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)",
         lambda s: f"{s['peak_rss_mb_median']:.0f}")

    for ref_m in REFERENCES:
        for metric, label in (("final_regret", "final simple regret"), ("log_auc", "log10-regret AUC")):
            keys = [k for k in a["paired"] if k.startswith(f"{metric}|") and k.endswith(f"|vs|{ref_m}") and a["paired"][k]]
            if not keys:
                continue
            L.extend(["", f"**Paired on shared seeds: method minus `{ref_m}`, {label}** "
                          f"(negative difference = the method beats `{ref_m}`; W/T/L counted for the method; "
                          "Holm across problems within each method)", "",
                      "| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |",
                      "|---|---|---|---|---|---|---|---|---|"])
            for k in keys:
                m = k.split("|")[1]
                for p, r in a["paired"][k].items():
                    L.append(f"| {m} | {p} | {r['n']} | {_g(r['median_diff'])} [{_g(r['ci_low'])}, {_g(r['ci_high'])}] | "
                             f"{_g(r['wilcoxon_p'], 2)} | {_g(r['holm_p'], 2)} | {r['rank_biserial']:+.2f} | "
                             f"{r['cliffs_delta']:+.2f} | {r['win']}/{r['tie']}/{r['loss']} |")
    # win/tie/loss roll-up by Holm-significant direction
    L.extend(["", "**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**", "",
              "| method vs reference | significantly better on | significantly worse on | no significant difference |",
              "|---|---|---|---|"])
    for k, rows in a["paired"].items():
        metric, m, _, ref_m = k.split("|")
        if metric != "final_regret" or not rows:
            continue
        better = [p for p, r in rows.items() if r["holm_p"] < 0.05 and r["median_diff"] < 0]
        worse = [p for p, r in rows.items() if r["holm_p"] < 0.05 and r["median_diff"] > 0]
        rest = [p for p in rows if p not in better and p not in worse]
        L.append(f"| {m} vs {ref_m} | {', '.join(better) or '-'} | {', '.join(worse) or '-'} | {', '.join(rest) or '-'} |")

    if a.get("hypervolume"):
        L.extend(["", "**Multi-objective: final hypervolume against the fixed reference point (HIGHER is better); "
                      "only methods that support the problem class ran**", "",
                  "| problem | method | seeds | median HV [q25, q75] | max HV | median HV / max HV |", "|---|---|---|---|---|---|"])
        for p, ms in a["hypervolume"].items():
            for m, d in ms.items():
                frac = d["median"] / d["max_hv"] if d["max_hv"] else None
                L.append(f"| {p} | {m} | {d['n']} | {_g(d['median'], 5)} [{_g(d['q25'], 5)}, {_g(d['q75'], 5)}] | "
                         f"{_g(d['max_hv'], 6)} | {_g(frac, 4)} |")
    L.extend(["", "**Recorded failures (crashed units; exception text verbatim)**", ""])
    if a["failures"]:
        grouped = Counter((f["method"], f["problem"], (f["error"] or "")[:200]) for f in a["failures"])
        L.extend(["| method | problem | units | exception |", "|---|---|---|---|"])
        for (m, p, err), n in sorted(grouped.items()):
            L.append(f"| {m} | {p} | {n} | `{err.replace('|', '/')}` |")
    else:
        L.append("None: no unit crashed.")
    viol = [(p, m, s["violations"], s["failed_evaluations"]) for p in P
            for m, s in a["per_problem"][p]["methods"].items() if s["violations"] or s["failed_evaluations"]]
    if viol:
        L.extend(["", "**Constraint violations / failed evaluations (totals over seeds; failed evaluations "
                      "include those in the shared initial design)**", "",
                  "| problem | method | a-priori constraint violations | failed evaluations |", "|---|---|---|---|"])
        L.extend(f"| {p} | {m} | {v} | {f} |" for p, m, v, f in viol)
    if a["not_run"]:
        L.extend(["", "**Not run (status recorded in the raw file; nothing substituted)**", ""])
        L.extend(f"- `{m}`: {s} - {e}" for m, s, e in a["not_run"])
    env = a.get("env") or {}
    L.extend(["", f"Environment: {env.get('cpu')}, {env.get('cpu_count')} logical cores, Python {env.get('python')}, "
                  f"{env.get('platform')}; packages {json.dumps(env.get('packages'))}; "
                  f"git SHA(s) at launch: {', '.join(a['git_shas'])}."])
    return "\n".join(L)


def _figures(tier: str, a: dict[str, Any], fig_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "grid.color": "#e6e6e6", "text.color": "#191919"})
    fig_dir.mkdir(parents=True, exist_ok=True)
    P, M = a["problems"], a["methods"]
    out: list[Path] = []
    if not P:
        return out
    ncol = min(4, len(P))
    nrow = -(-len(P) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.1 * nrow), squeeze=False)
    for ax in axes.ravel()[len(P):]:
        ax.set_visible(False)
    for ax, p in zip(axes.ravel(), P, strict=False):
        e = a["per_problem"][p]
        for m in M:
            s = e["methods"].get(m)
            if not s or not s["curve_median"]:
                continue
            t = np.arange(1, len(s["curve_median"]) + 1) * (e["q"] or 1)
            floor = stats.REGRET_FLOOR
            ax.plot(t, np.maximum(s["curve_median"], floor), color=COLORS[m], lw=2, ls=STYLES.get(m, "-"), label=m)
            if m not in STYLES:
                ax.fill_between(t, np.maximum(s["curve_q25"], floor), np.maximum(s["curve_q75"], floor),
                                color=COLORS[m], alpha=0.13, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{p}\nd={e['dim']}, n_init={e['n_init']}, {e['n_seeds']} seeds", fontsize=9, loc="left")
        ax.set_xlabel("evaluations after the initial design")
        ax.set_ylabel("simple regret (true value)")
        ax.grid(True, which="major", lw=0.6)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), frameon=False)
    fig.suptitle(f"Tier {tier}: median simple regret, band = interquartile range over seeds (synthetic problems)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.06 if nrow > 1 else 0.14, 1, 0.96))
    path = fig_dir / f"{tier}_regret_curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    out.append(path)

    for key, label, fname in (("ask_s_median", "median ask latency per recommendation (s)", "latency"),
                              ("peak_rss_mb_median", "median peak RSS of the worker process (MB)", "memory")):
        fig, ax = plt.subplots(figsize=(max(7.0, 1.25 * len(P)), 3.6))
        width = 0.8 / max(len(M), 1)
        for i, m in enumerate(M):
            vals = [(a["per_problem"][p]["methods"].get(m) or {}).get(key) or 0.0 for p in P]
            ax.bar(np.arange(len(P)) + i * width, vals, width * 0.86, color=COLORS[m], label=m)
        ax.set_xticks(np.arange(len(P)) + 0.4 - width / 2)
        ax.set_xticklabels([p.replace("_", "\n", 1) for p in P], fontsize=7)
        ax.set_ylabel(label)
        if key == "ask_s_median":
            ax.set_yscale("log")
        ax.grid(True, axis="y", lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(ncol=min(len(M), 6), frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax.set_title(f"Tier {tier}: {label}", loc="left", fontsize=10)
        fig.tight_layout()
        path = fig_dir / f"{tier}_{fname}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        out.append(path)
    return out


def load_tier(tier: str, results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """Raw records of `<tier>.jsonl` plus any `<tier>.part-*.jsonl` written by `run --part NAME`
    (used so two pools never append to the same file)."""
    records = load_records(results_dir / f"{tier}.jsonl")
    for part in sorted(results_dir.glob(f"{tier}.part-*.jsonl")):
        records.extend(load_records(part))
    return records


def write_report(tier: str, update_doc: bool = True, results_dir: Path = RESULTS_DIR, doc: Path = DOC) -> list[Path]:
    """Compute tables + figures for a tier; returns the files written."""
    records = load_tier(tier, results_dir)
    if not records:
        raise FileNotFoundError(f"no results at {results_dir / (tier + '.jsonl')}; run the tier first")
    a = analyse(records)
    figs = _figures(tier, a, results_dir / "figures")
    tables = _tables(tier, a)
    rel = "../benchmarks/results/kalos2/figures"
    block = tables + "\n\n" + "\n\n".join(f"![{f.stem}]({rel}/{f.name})" for f in figs)
    (results_dir / f"{tier}_tables.md").write_text(tables + "\n")
    (results_dir / f"{tier}_summary.json").write_text(json.dumps(a, indent=1, default=str))
    written = [results_dir / f"{tier}_tables.md", results_dir / f"{tier}_summary.json", *figs]
    if update_doc:
        begin, end = f"<!-- BEGIN GENERATED:{tier} -->", f"<!-- END GENERATED:{tier} -->"
        text = doc.read_text() if doc.exists() else "# Kalos 2.0 benchmark results\n"
        new = f"{begin}\n{block}\n{end}"
        if begin in text and end in text:
            text = text[: text.index(begin)] + new + text[text.index(end) + len(end):]
        else:
            text = text.rstrip("\n") + f"\n\n## Generated tables: tier `{tier}`\n\n{new}\n"
        doc.write_text(text)
        written.append(doc)
    return written
