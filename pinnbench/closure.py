"""Quintic closure H(v_f) fitted to the cell-problem results (Eq. 7).

build() solves the cell problems at the 14 fitting volume fractions and caches
the coefficients in results/closure.json; later calls read the cache.
"""
import json
import time

import numpy as np

from . import micro
from .config import VF_FIT, N_COND, N_ELAST, FIT_DEGREE
from .paths import RESULTS

CACHE = RESULTS / "closure.json"
NAMES = ("k", "C11", "C12", "C22", "C66", "a1", "a2")

_coeffs = None


def cell_values(vf, n_cond=N_COND, n_elast=N_ELAST):
    k, _ = micro.conductivity(vf, n_cond)
    C, a = micro.elasticity(vf, n_elast)
    return [k, C[0, 0], C[0, 1], C[1, 1], C[2, 2], a[0], a[1]]


def build(n_cond=N_COND, n_elast=N_ELAST, path=CACHE, verbose=True):
    rows = []
    for vf in VF_FIT:
        t = time.time()
        rows.append(cell_values(vf, n_cond, n_elast))
        if verbose:
            print(f"  vf = {vf:.2f}  k = {rows[-1][0]:.5f}  "
                  f"({time.time() - t:.0f} s)", flush=True)
    rows = np.array(rows)
    out = {name: np.polyfit(VF_FIT, rows[:, i], FIT_DEGREE).tolist()
           for i, name in enumerate(NAMES)}
    out["vf"] = VF_FIT.tolist()
    out["values"] = rows.tolist()
    out["grid"] = [n_cond, n_elast]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def coefficients():
    global _coeffs
    if _coeffs is None:
        if not CACHE.exists():
            raise FileNotFoundError(
                f"{CACHE} not found; run scripts/01_closure.py first")
        _coeffs = json.loads(CACHE.read_text())
    return _coeffs


def horner(c, v):
    """Polynomial in numpy order (highest power first); works on jax arrays."""
    out = 0.0
    for ci in c:
        out = out * v + ci
    return out


def evaluate(name, vf):
    return horner(coefficients()[name], vf)


def max_fit_residual():
    c = coefficients()
    vf, vals = np.array(c["vf"]), np.array(c["values"])
    return {name: float(np.max(np.abs(horner(c[name], vf) / vals[:, i] - 1)))
            for i, name in enumerate(NAMES)}
