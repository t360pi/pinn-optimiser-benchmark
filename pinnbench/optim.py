"""The optimisers, all charged against the same budget.

Budget unit: one equivalent forward evaluation (EFE). A loss evaluation costs
1 EFE and a loss-and-gradient evaluation 3 EFE (Section 2.7). Every method
reports the best loss seen, always evaluated with the fixed unit weights, even
when (as in PI-HPGO) the method optimises an internally reweighted loss.

Each optimiser is a function f(problem, budget, rng, **settings). It runs until
the budget raises Exhausted; the caller then reads budget.best_x.
"""
import time

import numpy as np
from scipy.optimize import minimize

from .config import BOX


class Exhausted(Exception):
    pass


class Budget:
    def __init__(self, problem, total):
        self.problem = problem
        self.total = total
        self.used = 0
        self.lam0 = np.ones(2, np.float32)
        self.best = np.inf
        self.best_x = np.array(problem.x0)
        self.history = []          # (EFE, best loss) at every improvement
        self.start = time.perf_counter()

    def left(self):
        return self.total - self.used

    def charge(self, cost):
        if self.used + cost > self.total:
            raise Exhausted
        self.used += cost

    def _record(self, x, terms):
        loss = float(np.dot(self.lam0, terms))
        if not np.isfinite(loss):
            loss = np.inf
        if loss < self.best:
            self.best = loss
            self.best_x = np.array(x, np.float32)
            self.history.append((self.used, loss))

    def f(self, x, lam=None):
        self.charge(1)
        x = np.asarray(x, np.float32)
        t = np.asarray(self.problem.terms(x))
        self._record(x, t)
        v = float(np.dot(self.lam0 if lam is None else lam, t))
        return v if np.isfinite(v) else 1e30

    def fg(self, x, lam=None):
        self.charge(3)
        x = np.asarray(x, np.float32)
        v, g, t = self.problem.loss_grad(x, self.lam0 if lam is None else
                                         np.asarray(lam, np.float32))
        t = np.asarray(t)
        self._record(x, t)
        v = float(v)
        return (v, np.asarray(g)) if np.isfinite(v) else (1e30, np.zeros_like(x))

    def wall(self):
        return time.perf_counter() - self.start


def _clip(x):
    return np.clip(x, -BOX, BOX)


def _population(problem, size, rng_seed):
    """Independent network initialisations, drawn like the gradient methods' x0."""
    return np.array([problem.init(rng_seed * 1000 + i) for i in range(size)])


# gradient-based -------------------------------------------------------------

def adam(problem, bud, rng, lr=3e-3, steps=None, x0=None, b1=0.9, b2=0.999):
    """Adam with a cosine-decaying learning rate over `steps` iterations."""
    x = np.array(problem.x0 if x0 is None else x0, np.float32)
    steps = steps or bud.left() // 3
    m, v = np.zeros_like(x), np.zeros_like(x)
    for t in range(1, steps + 1):
        _, g = bud.fg(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        rate = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        x = _clip(x - rate * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + 1e-8))
    return x


def lbfgs(problem, bud, rng, m=25, x0=None):
    """SciPy L-BFGS-B (More-Thuente line search), restarted from the incumbent
    whenever it stops before the budget is spent."""
    x = np.array(problem.x0 if x0 is None else x0, np.float64)
    bounds = [(-BOX, BOX)] * x.size

    def fun(z):
        v, g = bud.fg(z)
        return v, g.astype(np.float64)

    while True:
        minimize(fun, x, jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxcor=m, maxiter=10**7, maxfun=10**7,
                              ftol=0.0, gtol=0.0))
        x = np.array(bud.best_x, np.float64)


def adam_lbfgs(problem, bud, rng, lr=3e-3, switch=0.55, m=25):
    """Adam for a fraction `switch` of the budget, then L-BFGS (history m=25,
    fixed) from the last Adam iterate."""
    x = adam(problem, bud, rng, lr=lr, steps=int(switch * bud.total) // 3)
    lbfgs(problem, bud, rng, m=m, x0=x)


# population-based and stochastic --------------------------------------------

def pso(problem, bud, rng, P=30, w=0.72, c=1.5, vmax=0.5):
    X = _population(problem, P, problem.seed)
    V = rng.normal(0, 0.05, X.shape)
    pbest, pf = X.copy(), np.array([bud.f(x) for x in X])
    g = pbest[np.argmin(pf)].copy()
    while True:
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c * r1 * (pbest - X) + c * r2 * (g - X), -vmax, vmax)
        X = _clip(X + V)
        for i in range(P):
            fi = bud.f(X[i])
            if fi < pf[i]:
                pf[i], pbest[i] = fi, X[i].copy()
        g = pbest[np.argmin(pf)].copy()


def de(problem, bud, rng, P=30, F=0.6, CR=0.9):
    """DE/rand/1/bin."""
    X = _population(problem, P, problem.seed)
    fx = np.array([bud.f(x) for x in X])
    n = X.shape[1]
    while True:
        for i in range(P):
            a, b, c = rng.choice(np.delete(np.arange(P), i), 3, replace=False)
            mutant = _clip(X[a] + F * (X[b] - X[c]))
            cross = rng.random(n) < CR
            cross[rng.integers(n)] = True
            trial = np.where(cross, mutant, X[i])
            ft = bud.f(trial)
            if ft < fx[i]:
                X[i], fx[i] = trial, ft


def gwo(problem, bud, rng, P=30, a0=2.0):
    X = _population(problem, P, problem.seed)
    fx = np.array([bud.f(x) for x in X])
    n_iter = max(1, bud.left() // P)
    it = 0
    while True:
        a = a0 * (1 - it / n_iter)
        leaders = X[np.argsort(fx)[:3]].copy()
        for i in range(P):
            new = np.zeros_like(X[i])
            for lead in leaders:
                A = 2 * a * rng.random(X.shape[1]) - a
                C = 2 * rng.random(X.shape[1])
                new += lead - A * np.abs(C * lead - X[i])
            new = _clip(new / 3)
            fn = bud.f(new)
            if fn < fx[i]:
                X[i], fx[i] = new, fn
        it += 1


def sa(problem, bud, rng, T0_ratio=1.0, step=0.05):
    """Simulated annealing. Initial temperature T0_ratio times the initial loss,
    geometric cooling to 1e-4 T0 over the budget; the Gaussian step shrinks with
    the temperature to 10 % of its initial size."""
    x = np.array(problem.x0)
    fx = bud.f(x)
    T0 = T0_ratio * fx
    n = bud.left()
    for k in range(1, n + 1):
        T = T0 * 1e-4 ** (k / n)
        s = step * (0.1 + 0.9 * T / T0)
        y = _clip(x + rng.normal(0, s, x.shape))
        fy = bud.f(y)
        if fy < fx or rng.random() < np.exp(-(fy - fx) / T):
            x, fx = y, fy


def _cma_constants(n, lam):
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w**2)
    cs = (mueff + 2) / (n + mueff + 5)
    ds = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
    return mu, w, mueff, cs, ds, cc, c1, cmu, chi


def sep_cmaes(problem, bud, rng, sigma0=0.15, lam_mult=1):
    """Separable CMA-ES (Ros & Hansen 2008): diagonal covariance, learning
    rates scaled by (n + 2) / 3."""
    n = problem.dim
    lam = int(lam_mult) * (4 + int(3 * np.log(n)))
    mu, w, mueff, cs, ds, cc, c1, cmu, chi = _cma_constants(n, lam)
    c1, cmu = min(1.0, c1 * (n + 2) / 3), min(1.0, cmu * (n + 2) / 3)
    if c1 + cmu > 1:
        c1, cmu = c1 / (c1 + cmu), cmu / (c1 + cmu)
    mean, sigma = np.array(problem.x0, np.float64), sigma0
    d2, pc, ps, gen = np.ones(n), np.zeros(n), np.zeros(n), 0
    while True:
        Z = rng.standard_normal((lam, n))
        Y = Z * np.sqrt(d2)
        X = _clip(mean + sigma * Y)
        fx = np.array([bud.f(x) for x in X])
        idx = np.argsort(fx)[:mu]
        yw, zw = w @ Y[idx], w @ Z[idx]
        mean = _clip(mean + sigma * yw)
        gen += 1
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * zw
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        d2 = ((1 - c1 - cmu) * d2 + c1 * (pc**2 + (1 - hs) * cc * (2 - cc) * d2)
              + cmu * (w @ Y[idx] ** 2))
        sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))


def cmaes(problem, bud, rng, sigma0=0.15, lam_mult=1):
    """Full-covariance CMA-ES (Hansen & Ostermeier 2001); used only in the
    network-size sweep for n <= 1211."""
    n = problem.dim
    lam = int(lam_mult) * (4 + int(3 * np.log(n)))
    mu, w, mueff, cs, ds, cc, c1, cmu, chi = _cma_constants(n, lam)
    mean, sigma = np.array(problem.x0, np.float64), sigma0
    C, B, D = np.eye(n), np.eye(n), np.ones(n)
    pc, ps, gen, last_eig = np.zeros(n), np.zeros(n), 0, 0
    while True:
        Z = rng.standard_normal((lam, n))
        Y = (Z * D) @ B.T
        X = _clip(mean + sigma * Y)
        fx = np.array([bud.f(x) for x in X])
        idx = np.argsort(fx)[:mu]
        yw = w @ Y[idx]
        mean = _clip(mean + sigma * yw)
        gen += 1
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ yw) / D))
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        Yw = Y[idx] * np.sqrt(w)[:, None]
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
             + cmu * Yw.T @ Yw)
        sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))
        if gen - last_eig > lam / ((c1 + cmu) * n * 10):
            C = np.triu(C) + np.triu(C, 1).T
            ev, B = np.linalg.eigh(C)
            D = np.sqrt(np.maximum(ev, 1e-20))
            last_eig = gen


# hybrid ---------------------------------------------------------------------

def pi_hpgo(problem, bud, rng, lr=3e-3, P=4, K=45, F=0.6, n_trial=10, m=6,
            eta=0.15, T0=1.0, s_p=0.05, adaptive=True, subspace=True, restart=True):
    """PI-HPGO (Section 2.6, Algorithm 1).

    Members take K Adam steps each per cycle and keep their last m gradients.
    The worst member is replaced by DE-style recombination inside the span of
    the incumbent's stored gradients when that improves it. Loss weights are
    relaxed towards gradient-norm balance (Eq. 12); they only steer the search,
    the budget always records the loss with fixed weights.
    """
    n = problem.dim
    X = _population(problem, P, problem.seed)
    X[0] = problem.x0
    lam0 = np.ones(2, np.float32)
    lam = lam0.copy()
    M, V = np.zeros_like(X), np.zeros_like(X)
    steps = np.zeros(P, int)
    grads = [[] for _ in range(P)]
    fx = np.array([bud.f(x, lam) for x in X])
    T, stall, prev = T0, 0, np.inf

    while True:
        for i in range(P):
            for _ in range(K):
                _, g = bud.fg(X[i], lam)
                steps[i] += 1
                t = steps[i]
                M[i] = 0.9 * M[i] + 0.1 * g
                V[i] = 0.999 * V[i] + 0.001 * g * g
                rate = lr * 0.5 * (1 + np.cos(np.pi * min(1.0, bud.used / bud.total)))
                X[i] = _clip(X[i] - rate * (M[i] / (1 - 0.9**t))
                             / (np.sqrt(V[i] / (1 - 0.999**t)) + 1e-8))
                grads[i] = (grads[i] + [g])[-m:]
            fx[i] = bud.f(X[i], lam)
        best = int(np.argmin(fx))

        if adaptive:
            bud.charge(3 * len(lam))
            gn = np.maximum(np.asarray(problem.group_grad_norms(X[best])), 1e-30)
            target = gn.sum() / (len(gn) * gn)
            total = lam.sum()
            lam = np.clip((1 - eta) * lam + eta * target, 1e-3, 1e3)
            lam = (lam * total / lam.sum()).astype(np.float32)

        if subspace and P > 1 and len(grads[best]) >= 2:
            Q, _ = np.linalg.qr(np.stack(grads[best], axis=1))
            A = (X - X[best]) @ Q
            size = np.linalg.norm(X[best]) / np.sqrt(n)
            for _ in range(n_trial):
                r1, r2 = rng.choice(P, 2, replace=False)
                c = F * (A[r1] - A[r2]) + 0.5 * T * size * rng.standard_normal(Q.shape[1])
                trial = _clip(X[best] + Q @ c)
                ft = bud.f(trial, lam)
                worst = int(np.argmax(fx))
                if ft < fx[worst]:
                    X[worst], fx[worst] = trial, ft
                    M[worst], V[worst], steps[worst] = 0, 0, 0

        if restart:
            cur = fx.min()
            stall = stall + 1 if prev - cur < 1e-3 * abs(prev) else 0
            prev = cur
            if stall >= 2:
                order = np.argsort(fx)
                for i in order[(P + 1) // 2:]:
                    X[i] = _clip(X[order[0]] + T * s_p * rng.standard_normal(n))
                    M[i], V[i], steps[i] = 0, 0, 0
                T *= 0.6
                stall = 0


OPTIMISERS = {
    "L-BFGS": lbfgs,
    "Adam-L-BFGS": adam_lbfgs,
    "Adam": adam,
    "PI-HPGO": pi_hpgo,
    "SA": sa,
    "PSO": pso,
    "sep-CMA-ES": sep_cmaes,
    "GWO": gwo,
    "DE": de,
    "CMA-ES": cmaes,
}

CLASS = {"L-BFGS": "gradient", "Adam-L-BFGS": "gradient", "Adam": "gradient",
         "PI-HPGO": "hybrid", "SA": "population", "PSO": "population",
         "sep-CMA-ES": "population", "GWO": "population", "DE": "population",
         "CMA-ES": "population"}


def run(problem, name, budget, settings=None, seed=None):
    """Run one optimiser to the end of the budget; returns the Budget."""
    seed = problem.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    bud = Budget(problem, budget)
    try:
        OPTIMISERS[name](problem, bud, rng, **(settings or {}))
    except Exhausted:
        pass
    return bud
