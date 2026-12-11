"""Statistical tests and convergence measures for the run records."""
import numpy as np
from scipy import stats


def mann_whitney(a, b):
    """U of a against b (pairs with a > b), two-sided p (normal approximation
    with continuity correction) and Cliff's delta = 2U / (na nb) - 1."""
    res = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic",
                             use_continuity=True)
    U = float(res.statistic)
    return U, float(res.pvalue), 2 * U / (len(a) * len(b)) - 1


def magnitude(delta):
    d = abs(delta)
    for limit, name in ((0.147, "negligible"), (0.33, "small"), (0.474, "medium")):
        if d < limit:
            return name
    return "large"


def friedman(table):
    """table: seeds x optimisers. Returns chi2, p and the mean rank of each column."""
    chi2, p = stats.friedmanchisquare(*table.T)
    ranks = np.apply_along_axis(stats.rankdata, 1, table).mean(axis=0)
    return float(chi2), float(p), ranks


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def wilcoxon(a, b):
    return float(stats.wilcoxon(a, b, alternative="two-sided", method="exact").pvalue)


def bootstrap_ci(x, n=10000, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [(1 - level) / 2, (1 + level) / 2]))


def best_at(history, efe):
    """Best-so-far loss after `efe` evaluations (nan before the first one)."""
    h = np.asarray(history, float)
    idx = np.searchsorted(h[:, 0], efe, side="right") - 1
    out = np.where(idx >= 0, h[np.maximum(idx, 0), 1], np.nan)
    return out


def budget_to(history, threshold):
    """First EFE at which the best-so-far loss is below the threshold."""
    for efe, loss in history:
        if loss < threshold:
            return efe
    return None


def decades_per_1k(history, budget):
    """Convergence rate over the last third of the budget."""
    a = best_at(history, 2 * budget / 3)
    b = best_at(history, budget)
    return float((np.log10(a) - np.log10(b)) / (budget / 3) * 1000)
