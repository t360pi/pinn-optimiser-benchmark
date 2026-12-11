"""Summary tables, statistical tests and figures from the run records, plus
summaries of the longer-budget and ablation runs when those records exist.

    python scripts/09_analysis.py

Writes results/benchmark_summary.csv, results/class_comparison.csv,
results/efe_to_threshold.csv and figures/benchmark.png, network_size.png and
statistics.png.
"""
import csv
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pinnbench import optim, runs, stats
from pinnbench.config import BUDGET
from pinnbench.paths import RESULTS, FIGURES

LABEL = {"Adam-L-BFGS": "Adam→L-BFGS"}
THRESHOLDS = (1.0, 1e-1, 1e-2, 5e-3)
PAIRS = (("L-BFGS", "Adam-L-BFGS"), ("L-BFGS", "Adam"),
         ("Adam-L-BFGS", "Adam"), ("L-BFGS", "PI-HPGO"))
COLOURS = {"gradient": "#1f5fa8", "hybrid": "#6a3d9a", "population": "#c0392b"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def label(name):
    return LABEL.get(name, name)


def sd(a):
    """Sample standard deviation; nan for fewer than two values."""
    return float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")


def write_csv(rows, name):
    if not rows:
        return
    with open(RESULTS / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def by_optimiser(records):
    out = {}
    for r in records:
        out.setdefault(r["optimiser"], []).append(r)
    for rs in out.values():
        rs.sort(key=lambda r: r["seed"])
    return out


# benchmark summary ------------------------------------------------------------

def summary_table(groups):
    rows = []
    for name, rs in groups.items():
        loss = np.array([r["loss"] for r in rs])
        err = np.array([r["err_T"] for r in rs])
        lo, hi = stats.bootstrap_ci(err)
        rows.append({"optimiser": name, "class": rs[0]["class"], "seeds": len(rs),
                     "loss_mean": loss.mean(), "loss_sd": sd(loss),
                     "err_mean": err.mean(), "err_sd": sd(err),
                     "ci_lo": lo, "ci_hi": hi,
                     "dec_per_1k": np.mean([stats.decades_per_1k(r["history"], BUDGET)
                                            for r in rs]),
                     "wall": np.mean([r["wall"] for r in rs])})
    rows.sort(key=lambda r: r["loss_mean"])
    write_csv(rows, "benchmark_summary.csv")
    print("benchmark summary over seeds: final loss mean, sd; error mean, sd, "
          "95 % CI; decades per 1000 EFE; wall time")
    for r in rows:
        print(f"  {label(r['optimiser']):14s} {r['class']:10s} {r['loss_mean']:.2e} "
              f"{r['loss_sd']:.1e}  {r['err_mean']:.4f} {r['err_sd']:.4f} "
              f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]  {r['dec_per_1k']:.3f}  {r['wall']:.0f} s")
    return [r["optimiser"] for r in rows]


# class comparison and seed-blocked tests --------------------------------------

def class_table(groups):
    pooled = {c: np.array([r["loss"] for rs in groups.values() for r in rs
                           if r["class"] == c]) for c in COLOURS}
    rows = []
    for a, b in (("gradient", "population"), ("gradient", "hybrid"),
                 ("hybrid", "population")):
        if len(pooled[a]) == 0 or len(pooled[b]) == 0:
            continue
        U, p, d = stats.mann_whitney(pooled[a], pooled[b])
        rows.append({"comparison": f"{a} vs {b}", "n_a": len(pooled[a]),
                     "n_b": len(pooled[b]), "U": U, "p": p, "cliffs_delta": d,
                     "magnitude": stats.magnitude(d),
                     "loss_ratio": pooled[b].mean() / pooled[a].mean()})
    write_csv(rows, "class_comparison.csv")
    print("class comparison of pooled final losses (Mann-Whitney U, Cliff's delta)")
    for r in rows:
        print(f"  {r['comparison']:24s} {r['n_a']}/{r['n_b']}  U={r['U']:.0f}  "
              f"p={r['p']:.1e}  delta={r['cliffs_delta']:+.3f} ({r['magnitude']})  "
              f"ratio {r['loss_ratio']:.1f}x")
    return pooled


def blocked_tests(groups, order):
    seeds = sorted(set.intersection(*[{r["seed"] for r in rs} for rs in groups.values()]))
    table = np.array([[next(r["loss"] for r in groups[n] if r["seed"] == s)
                       for n in order] for s in seeds])
    chi2, p, ranks = stats.friedman(table)
    first = np.sum(np.argmin(table, axis=1) == 0)
    print(f"Friedman over {len(seeds)} seeds: chi2 = {chi2:.1f}, p = {p:.1e}; "
          f"mean rank of {label(order[0])} {ranks[0]:.2f}, first on {first} seeds")
    pairs = [(a, b) for a, b in PAIRS if a in order and b in order]
    raw = []
    for a, b in pairs:
        la, lb = table[:, order.index(a)], table[:, order.index(b)]
        raw.append(stats.wilcoxon(la, lb))
        wins = np.sum(la < lb)
        print(f"  {label(a)} below {label(b)} on {wins}/{len(seeds)} seeds, "
              f"median ratio {np.median(lb / la):.1f}")
    for (a, b), p_adj in zip(pairs, stats.holm(raw) if raw else []):
        print(f"  Wilcoxon {label(a)} vs {label(b)}: Holm-adjusted p = {p_adj:.3f}")


# EFE to reach loss thresholds -------------------------------------------------

def threshold_table(groups, order):
    rows = []
    for name in order:
        row = {"optimiser": name}
        for th in THRESHOLDS:
            hits = [stats.budget_to(r["history"], th) for r in groups[name]]
            hits = [h for h in hits if h is not None]
            row[f"to_{th:g}"] = (f"{np.median(hits):.0f} ({len(hits)})" if hits
                                 else "never")
        rows.append(row)
    write_csv(rows, "efe_to_threshold.csv")
    print("median EFE to reach a loss of " + ", ".join(f"{t:g}" for t in THRESHOLDS)
          + " (number of seeds that reach it)")
    for r in rows:
        print(f"  {label(r['optimiser']):14s} " + "  ".join(
            f"{r[f'to_{th:g}']:>10s}" for th in THRESHOLDS))
    return rows


# figures -----------------------------------------------------------------------

def style(name):
    cls = optim.CLASS[name]
    return dict(color=COLOURS[cls], ls="-" if cls != "population" else "--")


def fig_benchmark(groups, order):
    grid = np.linspace(1, BUDGET, 300)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    cmap = plt.get_cmap("tab10")
    for i, name in enumerate(order):
        curves = np.array([stats.best_at(r["history"], grid) for r in groups[name]])
        ls = "-" if optim.CLASS[name] != "population" else "--"
        with warnings.catch_warnings():     # nan before the first evaluation
            warnings.simplefilter("ignore", RuntimeWarning)
            mid, lo, hi = (np.nanmedian(curves, 0), np.nanmin(curves, 0),
                           np.nanmax(curves, 0))
        ax[0].plot(grid, mid, ls, color=cmap(i), label=label(name))
        ax[0].fill_between(grid, lo, hi, color=cmap(i), alpha=0.12, lw=0)
    ax[0].set(yscale="log", xlabel="equivalent forward evaluations", ylabel="best loss")
    ax[0].legend(fontsize=7, ncol=2, frameon=False)

    data = [[r["err_T"] for r in groups[n]] for n in order]
    ax[1].boxplot(data, orientation="horizontal", widths=0.6)
    ax[1].set(xscale="log", xlabel="relative $L_2$ error in temperature",
              yticks=range(1, len(order) + 1), yticklabels=[label(n) for n in order])
    ax[1].invert_yaxis()

    for i, name in enumerate(order):
        hits = [stats.budget_to(r["history"], 1e-1) for r in groups[name]]
        hits = [h for h in hits if h is not None]
        if hits:
            ax[2].barh(i, np.median(hits), color=COLOURS[optim.CLASS[name]])
            ax[2].text(np.median(hits) * 1.1, i, f"{len(hits)}", va="center", fontsize=7)
        else:
            ax[2].barh(i, BUDGET, color="none", edgecolor="grey", hatch="///")
    ax[2].set(xscale="log", xlabel="median EFE to reach a loss of $10^{-1}$",
              yticks=range(len(order)), yticklabels=[label(n) for n in order])
    ax[2].invert_yaxis()
    for a, letter in zip(ax, "abc"):
        a.set_title(f"({letter})", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "benchmark.png", dpi=300)
    plt.close(fig)


def fig_network_size(records):
    if not records:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for name in ("L-BFGS", "Adam", "PSO", "DE", "sep-CMA-ES", "CMA-ES"):
        rs = [r for r in records if r["optimiser"] == name]
        if not rs:
            continue
        ns = sorted({r["n_params"] for r in rs})
        loss = [[r["loss"] for r in rs if r["n_params"] == n] for n in ns]
        err = [np.median([r["err_T"] for r in rs if r["n_params"] == n]) for n in ns]
        st = style(name)
        line, = ax[0].plot(ns, [np.median(v) for v in loss], ls=st["ls"], marker="o",
                           ms=3, label=label(name))
        ax[0].fill_between(ns, [min(v) for v in loss], [max(v) for v in loss],
                           color=line.get_color(), alpha=0.12, lw=0)
        ax[1].plot(ns, err, ls=st["ls"], marker="o", ms=3, color=line.get_color())
    ax[0].set(xscale="log", yscale="log", xlabel="network parameters n", ylabel="final loss")
    ax[1].set(xscale="log", yscale="log", xlabel="network parameters n",
              ylabel="relative $L_2$ error in temperature")
    ax[0].legend(fontsize=7, frameon=False)
    for a, letter in zip(ax, "ab"):
        a.set_title(f"({letter})", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "network_size.png", dpi=300)
    plt.close(fig)


def fig_statistics(groups, order, reach, pooled):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    M = np.full((len(order), len(THRESHOLDS)), np.nan)
    for i, row in enumerate(reach):
        for j, th in enumerate(THRESHOLDS):
            cell = row[f"to_{th:g}"]
            if cell != "never":
                M[i, j] = float(cell.split()[0])
            ax[0].text(j, i, cell, ha="center", va="center", fontsize=6.5)
    ax[0].imshow(np.log10(M), cmap="Blues", aspect="auto")
    ax[0].set(xticks=range(len(THRESHOLDS)), xticklabels=[f"{t:g}" for t in THRESHOLDS],
              yticks=range(len(order)), yticklabels=[label(n) for n in order],
              xlabel="loss threshold")

    wall = [np.mean([r["wall"] for r in groups[n]]) for n in order]
    err = [np.mean([r["err_T"] for r in groups[n]]) for n in order]
    for n, w, e in zip(order, wall, err):
        ax[1].scatter(w, e, color=COLOURS[optim.CLASS[n]], s=18)
        ax[1].annotate(label(n), (w, e), fontsize=6.5, xytext=(3, 2),
                       textcoords="offset points")
    pts = sorted(zip(wall, err))
    front, best = [], np.inf
    for w, e in pts:
        if e < best:
            front.append((w, e))
            best = e
    ax[1].plot(*zip(*front), "k--", lw=0.8)
    ax[1].set(yscale="log", xlabel="mean wall time (s)", ylabel="mean error")

    rng = np.random.default_rng(0)
    for i, c in enumerate(("gradient", "hybrid", "population")):
        v = pooled[c]
        ax[2].scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=8,
                      color=COLOURS[c], alpha=0.7)
    ax[2].set(yscale="log", xticks=range(3), xticklabels=["gradient", "hybrid", "population"],
              ylabel="final loss")
    if len(pooled["gradient"]) and len(pooled["population"]):
        U, p, d = stats.mann_whitney(pooled["gradient"], pooled["population"])
        ax[2].set_title(f"gradient vs population: U = {U:.0f}, p = {p:.1e}, "
                        f"$\\delta$ = {d:.2f}")
    ax[2].title.set_fontsize(8)
    for a, letter in zip(ax, "abc"):
        a.text(0, 1.04, f"({letter})", transform=a.transAxes)
    fig.tight_layout()
    fig.savefig(FIGURES / "statistics.png", dpi=300)
    plt.close(fig)


# other experiments -------------------------------------------------------------

def summaries():
    rs = runs.done(RESULTS / "budget_90000.jsonl")
    if rs:
        print("90 000 EFE (median final loss over seeds)")
        for name, g in by_optimiser(rs).items():
            print(f"  {name:8s} {np.median([r['loss'] for r in g]):.3e}")
    rs = runs.done(RESULTS / "budget_27000.jsonl")
    if rs:
        err = np.array([[r["err_by_time"][t] for t in ("6", "20", "60")] for r in rs])
        print(f"27 000 EFE, L-BFGS: mean error {err.mean():.4f}; by probe time "
              + ", ".join(f"{e:.4f}" for e in err.mean(axis=0)))
    rs = runs.done(RESULTS / "ablation.jsonl")
    if rs:
        groups = {}
        for r in rs:
            groups.setdefault(r["tag"], []).append(r)
        full = np.mean([r["err_T"] for r in groups.get("full", rs)])
        print("PI-HPGO ablation (means over seeds; error change against the full method)")
        for tag, g in groups.items():
            e = np.mean([r["err_T"] for r in g])
            print(f"  {tag:22s} loss {np.mean([r['loss'] for r in g]):.2e}  "
                  f"err {e:.4f}  change {100 * (e / full - 1):+.1f} %")


if __name__ == "__main__":
    bench = runs.done(RESULTS / "benchmark.jsonl")
    if bench:
        groups = by_optimiser(bench)
        order = summary_table(groups)
        pooled = class_table(groups)
        if len(groups) > 2:
            blocked_tests(groups, order)
        reach = threshold_table(groups, order)
        fig_benchmark(groups, order)
        fig_statistics(groups, order, reach, pooled)
    sweep = runs.done(RESULTS / "sweep.jsonl")
    sweep += [r for r in bench if r["seed"] in (1, 2, 3)
              and r["optimiser"] in ("L-BFGS", "Adam", "PSO", "DE", "sep-CMA-ES")]
    fig_network_size(sweep)
    summaries()
