"""Finite-element reference: bilinear quadrilaterals on a uniform mesh.

Transient heat conduction, backward Euler in time, Robin condition on the top
face, fixed temperature on the base, insulated sides.

Because the mesh is uniform, every element matrix is a property-weighted
combination of a few fixed unit matrices, so assembly is fully vectorised.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from . import props
from .config import L, H, T0, TINF, HCONV, TF, DT, Q0, YQ, WQ, TAU, MESH

GAUSS = np.array([-1.0, 1.0]) / np.sqrt(3.0)


def _shape(xi, eta):
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                         (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dN = 0.25 * np.array([[-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)],
                          [-(1 - xi), -(1 + xi), 1 + xi, 1 - xi]])
    return N, dN


class Mesh:
    def __init__(self, nx, ny):
        self.nx, self.ny = nx, ny
        xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, H, ny + 1)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.nodes = np.column_stack([X.ravel(), Y.ravel()])
        self.nn = len(self.nodes)
        i, j = np.repeat(np.arange(nx), ny), np.tile(np.arange(ny), nx)
        node = lambda a, b: a * (ny + 1) + b
        self.elems = np.column_stack([node(i, j), node(i + 1, j),
                                      node(i + 1, j + 1), node(i, j + 1)])
        self.hx, self.hy = L / nx, H / ny
        self.yc = self.nodes[self.elems, 1].mean(axis=1)
        self._unit_matrices()

    def _unit_matrices(self):
        self.detJ = 0.25 * self.hx * self.hy
        Jinv = np.diag([2 / self.hx, 2 / self.hy])
        self.N = []
        Kxx, Kyy, M = np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4))
        for xi in GAUSS:
            for eta in GAUSS:
                N, dN = _shape(xi, eta)
                B = Jinv @ dN
                self.N.append(N)
                Kxx += np.outer(B[0], B[0]) * self.detJ
                Kyy += np.outer(B[1], B[1]) * self.detJ
                M += np.outer(N, N) * self.detJ
        self.Kxx, self.Kyy, self.M = Kxx, Kyy, M

    def boundary(self, axis, value):
        idx = np.where(np.isclose(self.nodes[:, axis], value))[0]
        return idx[np.argsort(self.nodes[idx, 1 - axis])]


def _assemble(conn, ke, n):
    m = conn.shape[1]
    rows = np.repeat(conn, m, axis=1).ravel()
    cols = np.tile(conn, (1, m)).ravel()
    return sp.coo_matrix((np.asarray(ke).ravel(), (rows, cols)), shape=(n, n)).tocsr()


def _source_space(x, y):
    yh = y / H
    return (Q0 * np.exp(-((yh - YQ) / WQ) ** 2)
            * (1 + 0.5 * np.sin(np.pi * x / L)) * props.blend(yh))


def solve_thermal(mesh, times, dt=DT):
    """Temperature at the requested times (dict time -> nodal array)."""
    nn = mesh.nn
    k, rc = props.thermal(mesh.yc / H)
    K = _assemble(mesh.elems, k[:, None, None] * (mesh.Kxx + mesh.Kyy), nn)
    M = _assemble(mesh.elems, rc[:, None, None] * mesh.M, nn)

    top = mesh.boundary(1, H)
    seg = np.column_stack([top[:-1], top[1:]])
    le = np.diff(mesh.nodes[top, 0])
    K = K + _assemble(seg, HCONV * le[:, None, None] / 6 * np.array([[2, 1], [1, 2]]), nn)
    f_conv = np.zeros(nn)
    np.add.at(f_conv, seg, (HCONV * TINF * le / 2)[:, None])

    f_src = np.zeros(nn)
    xy = mesh.nodes[mesh.elems]
    for N in mesh.N:
        p = np.einsum("enk,n->ek", xy, N)
        q = _source_space(p[:, 0], p[:, 1]) * mesh.detJ
        np.add.at(f_src, mesh.elems, q[:, None] * N[None, :])

    base = mesh.boundary(1, 0.0)
    free = np.setdiff1d(np.arange(nn), base)
    A = (M / dt + K).tocsc()
    lu = spl.splu(A[free][:, free].tocsc())
    T_base = np.zeros(nn)
    T_base[base] = T0
    lift = A @ T_base                  # moves the fixed base temperature to the rhs
    T = np.full(nn, T0)
    out = {}
    nsteps = int(round(TF / dt))
    for step in range(1, nsteps + 1):
        t = step * dt
        b = M @ T / dt + f_conv + f_src * (1 - np.exp(-t / TAU)) - lift
        T = np.full(nn, T0)
        T[free] = lu.solve(b[free])
        for tt in times:
            if abs(t - tt) < 0.5 * dt:
                out[float(tt)] = T.copy()
    return out


def reference(nx=MESH[0], ny=MESH[1], times=(6.0, 20.0, 60.0), dt=DT):
    """Solve on an nx x ny mesh; returns the mesh and the temperature fields."""
    mesh = Mesh(nx, ny)
    return mesh, {"nx": nx, "ny": ny, "times": list(times),
                  "T": solve_thermal(mesh, times, dt)}
