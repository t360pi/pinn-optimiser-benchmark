"""Physics-informed networks for the thermal benchmark.

mixed  : (xh, yh, th) -> (theta, qx, qy). First-order residuals, so
         only first derivatives of the network are needed and the graded
         conductivity is evaluated, never differentiated. Used in the benchmark.
primal : (xh, yh, th) -> theta. Second-order residual; k(y) is differentiated
         through the closure and the blend. Used in scripts/08_primal_vs_mixed.py.

The initial condition and the base temperature are imposed exactly by
theta = th * yh * (network output). The loss has two groups, PDE-T and BC-T,
both with unit weight.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from scipy.stats import qmc

from . import props, scales
from .config import (L, H, YP, T0, TINF, HCONV, TF, WIDTH, DEPTH, N_FOURIER,
                     OUT_SCALE, N_PDE, N_PZT, N_FACE)

TERMS = ("PDE-T", "BC-T")


def init_params(key, width=WIDTH, depth=DEPTH, n_out=3, n_fourier=N_FOURIER):
    kB, kW = jax.random.split(key)
    dims = [3 + 2 * n_fourier] + [width] * depth + [n_out]
    keys = jax.random.split(kW, len(dims) - 1)
    W, b = [], []
    for i, (a, c) in enumerate(zip(dims[:-1], dims[1:])):
        std = np.sqrt(2.0 / (a + c)) * (OUT_SCALE if i == len(dims) - 2 else 1.0)
        W.append(jax.random.normal(keys[i], (a, c)) * std)
        b.append(jnp.zeros(c))
    return {"B": jax.random.normal(kB, (3, n_fourier)), "W": W, "b": b}


def forward(p, X):
    z = 2 * jnp.pi * X @ p["B"]
    h = jnp.concatenate([X, jnp.cos(z), jnp.sin(z)], axis=1)
    for W, b in zip(p["W"][:-1], p["b"][:-1]):
        h = jnp.tanh(h @ W + b)
    return h @ p["W"][-1] + p["b"][-1]


def collocation(seed):
    """Scrambled Sobol points; the scrambling changes with the run seed."""
    def sobol(n, d, j):
        return qmc.Sobol(d, scramble=True, seed=1000 * seed + j).random(n)

    pde = sobol(N_PDE, 3, 0)
    pzt = sobol(N_PZT, 3, 1)
    pzt[:, 1] = YP + (1 - YP) * pzt[:, 1]

    def face(axis, value, j):
        u = sobol(N_FACE, 2, j)
        X = np.empty((N_FACE, 3))
        X[:, [c for c in range(3) if c != axis]] = u
        X[:, axis] = value
        return X

    return {"pde": np.vstack([pde, pzt]), "top": face(1, 1.0, 2),
            "left": face(0, 0.0, 3), "right": face(0, 1.0, 4)}


def _with_props(X):
    k, rc = props.thermal(X[:, 1])
    q = props.source(X[:, 0], X[:, 1], X[:, 2])
    f32 = lambda a: jnp.asarray(np.asarray(a, np.float32))
    return f32(X), f32(k), f32(rc), f32(q)


def _directional(f, X):
    """f(X) and its derivatives along x, y and t."""
    eye = jnp.eye(3, dtype=X.dtype)
    val, dx = jax.jvp(f, (X,), (jnp.broadcast_to(eye[0], X.shape),))
    dy = jax.jvp(f, (X,), (jnp.broadcast_to(eye[1], X.shape),))[1]
    dt = jax.jvp(f, (X,), (jnp.broadcast_to(eye[2], X.shape),))[1]
    return val, dx, dy, dt


def _mixed_terms(S, pts):
    def fields(p):
        def f(X):
            r = forward(p, X)
            return jnp.stack([X[:, 2] * X[:, 1] * r[:, 0], r[:, 1], r[:, 2]], axis=1)
        return f

    def terms(p):
        X, k, rc, q = pts["pde"]
        v, dx, dy, dt = _directional(fields(p), X)
        rqx = (S["S_QX"] * v[:, 1] + k * S["DT_REF"] * dx[:, 0] / L) / S["N_QX"]
        rqy = (S["S_QY"] * v[:, 2] + k * S["DT_REF"] * dy[:, 0] / H) / S["N_QY"]
        ren = (rc * S["DT_REF"] / TF * dt[:, 0] + S["S_QX"] * dx[:, 1] / L
               + S["S_QY"] * dy[:, 2] / H - q) / S["N_T"]
        pde = jnp.mean(rqx**2 + rqy**2 + ren**2)

        Xt = pts["top"][0]
        v = fields(p)(Xt)
        conv = S["S_QY"] * v[:, 2] - HCONV * (T0 + S["DT_REF"] * v[:, 0] - TINF)
        bc = jnp.mean((conv / S["N_TB"]) ** 2)
        for side in ("left", "right"):
            v = fields(p)(pts[side][0])
            bc = bc + jnp.mean((S["S_QX"] * v[:, 1] / S["N_TQX"]) ** 2)
        return jnp.stack([pde, bc])
    return terms


def _primal_terms(S, pts):
    kfun = lambda yh: props.thermal(yh, jnp)[0]

    def theta(p):
        return lambda X: X[:, 2] * X[:, 1] * forward(p, X)[:, 0]

    def terms(p):
        X, _, rc, q = pts["pde"]
        th = theta(p)
        ex = jnp.broadcast_to(jnp.array([1.0, 0, 0], X.dtype), X.shape)
        ey = jnp.broadcast_to(jnp.array([0, 1.0, 0], X.dtype), X.shape)
        et = jnp.broadcast_to(jnp.array([0, 0, 1.0], X.dtype), X.shape)
        # k * dtheta/dx and k * dtheta/dy as functions of X, then their divergence
        kgx = lambda Y: kfun(Y[:, 1]) * jax.jvp(th, (Y,), (ex,))[1]
        kgy = lambda Y: kfun(Y[:, 1]) * jax.jvp(th, (Y,), (ey,))[1]
        div = (jax.jvp(kgx, (X,), (ex,))[1] / L**2
               + jax.jvp(kgy, (X,), (ey,))[1] / H**2) * S["DT_REF"]
        dt = jax.jvp(th, (X,), (et,))[1]
        pde = jnp.mean(((rc * S["DT_REF"] / TF * dt - div - q) / S["N_T"]) ** 2)

        Xt, kt = pts["top"][0], pts["top"][1]
        val, dy = jax.jvp(th, (Xt,), (ey[:len(Xt)],))
        qy = -kt * S["DT_REF"] * dy / H
        bc = jnp.mean(((qy - HCONV * (T0 + S["DT_REF"] * val - TINF)) / S["N_TB"]) ** 2)
        for side in ("left", "right"):
            Xs, ks = pts[side][0], pts[side][1]
            dx = jax.jvp(th, (Xs,), (ex[:len(Xs)],))[1]
            bc = bc + jnp.mean((ks * S["DT_REF"] * dx / L / S["N_TQX"]) ** 2)
        return jnp.stack([pde, bc])
    return terms


@dataclass
class Problem:
    """Everything an optimiser needs: a flat parameter vector and the loss."""
    x0: np.ndarray
    dim: int
    width: int
    form: str
    seed: int
    terms: Callable          # x -> loss groups
    loss_grad: Callable      # (x, lam) -> (lam . terms, grad, terms)
    group_grad_norms: Callable
    unravel: Callable
    n_out: int

    def init(self, key_seed):
        """An independent initialisation drawn like x0 (for populations)."""
        p = init_params(jax.random.PRNGKey(key_seed), self.width, DEPTH, self.n_out)
        return np.asarray(ravel_pytree(p)[0])

    def temperature(self, x, X):
        p = self.unravel(jnp.asarray(x, jnp.float32))
        X = jnp.asarray(X, jnp.float32)
        r = forward(p, X)
        S = scales.load()
        return T0 + S["DT_REF"] * np.asarray(X[:, 2] * X[:, 1] * r[:, 0])


def build(seed, width=WIDTH, form="mixed"):
    S = scales.load()
    n_out = 3 if form == "mixed" else 1
    p0 = init_params(jax.random.PRNGKey(seed), width, DEPTH, n_out)
    x0, unravel = ravel_pytree(p0)
    pts = {k: _with_props(v) for k, v in collocation(seed).items()}
    group_terms = (_mixed_terms if form == "mixed" else _primal_terms)(S, pts)

    def terms(x):
        return group_terms(unravel(x))

    def weighted(x, lam):
        t = terms(x)
        return jnp.dot(lam, t), t

    vg = jax.value_and_grad(weighted, has_aux=True)

    @jax.jit
    def loss_grad(x, lam):
        (v, t), g = vg(x, lam)
        return v, g, t

    @jax.jit
    def group_grad_norms(x):
        J = jax.jacrev(terms)(x)
        return jnp.linalg.norm(J, axis=1)

    return Problem(x0=np.asarray(x0), dim=int(x0.size), width=width, form=form,
                   seed=seed, terms=jax.jit(terms), loss_grad=loss_grad,
                   group_grad_norms=group_grad_norms, unravel=unravel, n_out=n_out)
