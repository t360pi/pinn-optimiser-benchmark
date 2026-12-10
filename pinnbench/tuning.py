"""Tuning protocol of Section 2.5.

Every optimiser except standalone L-BFGS is run at 16 configurations: its
default and 15 points of a scrambled Sobol sequence over the ranges below
(fixed before tuning; they contain the defaults). Standalone L-BFGS has one
discrete hyper-parameter and is run at its five history sizes. All runs use
the tuning seed and the full budget; the lowest final loss wins.
"""
import numpy as np
from scipy.stats import qmc

# kind, then (low, high) or the list of choices
SPACES = {
    "Adam": {"lr": ("log", 1e-4, 3e-2)},
    "Adam-L-BFGS": {"lr": ("log", 1e-4, 3e-2), "switch": ("choice", [0.1, 0.25, 0.55])},
    "PSO": {"P": ("choice", [10, 30, 100]), "w": ("lin", 0.4, 0.9), "c": ("lin", 1.0, 2.0)},
    "DE": {"P": ("choice", [10, 30, 100]), "F": ("lin", 0.3, 0.9), "CR": ("lin", 0.1, 0.9)},
    "GWO": {"P": ("choice", [10, 30, 100]), "a0": ("lin", 0.5, 2.0)},
    "SA": {"T0_ratio": ("log", 1e-3, 1.0), "step": ("log", 1e-3, 1e-1)},
    "sep-CMA-ES": {"sigma0": ("log", 1e-3, 1.0), "lam_mult": ("choice", [1, 2])},
    "PI-HPGO": {"lr": ("log", 1e-4, 3e-2), "P": ("choice", [2, 4, 8]),
                "K": ("choice", [15, 45, 135]), "F": ("lin", 0.3, 0.9),
                "n_trial": ("choice", [5, 10, 20])},
}

# settings of the original submission
DEFAULTS = {
    "Adam": {"lr": 3e-3},
    "Adam-L-BFGS": {"lr": 3e-3, "switch": 0.55},
    "PSO": {"P": 30, "w": 0.72, "c": 1.5},
    "DE": {"P": 30, "F": 0.6, "CR": 0.9},
    "GWO": {"P": 30, "a0": 2.0},
    "SA": {"T0_ratio": 1.0, "step": 0.05},
    "sep-CMA-ES": {"sigma0": 0.15, "lam_mult": 1},
    "PI-HPGO": {"lr": 3e-3, "P": 4, "K": 45, "F": 0.6, "n_trial": 10},
}

LBFGS_HISTORY = (5, 10, 25, 50, 100)
SOBOL_SEED = 2026


def _value(spec, u):
    kind = spec[0]
    if kind == "lin":
        return float(spec[1] + u * (spec[2] - spec[1]))
    if kind == "log":
        return float(np.exp(np.log(spec[1]) + u * (np.log(spec[2]) - np.log(spec[1]))))
    choices = spec[1]
    return choices[min(int(u * len(choices)), len(choices) - 1)]


def configurations(name):
    """The configurations evaluated for one optimiser, default first."""
    if name == "L-BFGS":
        return [{"m": m} for m in LBFGS_HISTORY]
    space = SPACES[name]
    keys = list(space)
    U = qmc.Sobol(len(keys), scramble=True, seed=SOBOL_SEED).random(16)[:15]
    configs = [dict(DEFAULTS[name])]
    configs += [{k: _value(space[k], u[j]) for j, k in enumerate(keys)} for u in U]
    if name == "Adam-L-BFGS":
        for c in configs:
            c["m"] = 25          # fixed, not tuned
    return configs
