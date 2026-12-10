"""Graded properties and the heat source as functions of yh = y/H.

The same functions are used by the finite-element solver and by the networks,
so both solve the same boundary-value problem. Pass xp=jax.numpy to get
differentiable versions (needed only by the primal network).
"""
import numpy as np

from . import closure
from .config import (FIBRE, MATRIX, PZT, YP, VF0, VF1, W_INT, Q0, YQ, WQ,
                     TAU, TF, lame)


def volume_fraction(yh, xp=np):
    return VF0 + (VF1 - VF0) * xp.clip(yh / YP, 0.0, 1.0)


def blend(yh, xp=np):
    """0 in the substrate, 1 in the PZT layer (Eq. 8)."""
    return 0.5 * (1.0 + xp.tanh((yh - YP) / W_INT))


def thermal(yh, xp=np):
    """Conductivity and volumetric heat capacity."""
    vf = volume_fraction(yh, xp)
    s = blend(yh, xp)
    k_sub = closure.evaluate("k", vf)
    rc_sub = vf * FIBRE["rho"] * FIBRE["cp"] + (1 - vf) * MATRIX["rho"] * MATRIX["cp"]
    k = (1 - s) * k_sub + s * PZT["k"]
    rc = (1 - s) * rc_sub + s * PZT["rho"] * PZT["cp"]
    return k, rc


def elastic(yh, xp=np):
    """Plane-strain stiffness and thermal moduli (coupled problem only)."""
    vf = volume_fraction(yh, xp)
    s = blend(yh, xp)
    lam, mu = lame(PZT["E"], PZT["nu"])
    pzt = dict(C11=lam + 2 * mu, C12=lam, C22=lam + 2 * mu, C66=mu,
               a1=(1 + PZT["nu"]) * PZT["alpha"], a2=(1 + PZT["nu"]) * PZT["alpha"])
    P = {name: (1 - s) * closure.evaluate(name, vf) + s * pzt[name] for name in pzt}
    P["b1"] = P["C11"] * P["a1"] + P["C12"] * P["a2"]
    P["b2"] = P["C12"] * P["a1"] + P["C22"] * P["a2"]
    return P


def source(xh, yh, th, xp=np):
    """Volumetric heat source Q (Eq. 1) at non-dimensional (x, y, t)."""
    return (Q0 * xp.exp(-((yh - YQ) / WQ) ** 2)
            * (1 + 0.5 * xp.sin(np.pi * xh))
            * (1 - xp.exp(-th * TF / TAU))
            * blend(yh, xp))
