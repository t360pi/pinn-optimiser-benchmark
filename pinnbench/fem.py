"""Finite-element reference: bilinear quadrilaterals on a uniform mesh.

thermal : transient conduction, backward Euler, Robin condition on the top
          face, fixed temperature on the base, insulated sides.
coupled : quasi-static plane-strain thermoelasticity (selective reduced
          integration of the shear term) and electrostatics in the PZT layer,
          one-way coupled. Used only in Appendix A of the paper.

Because the mesh is uniform, every element matrix is a property-weighted
combination of a few fixed unit matrices, so assembly is fully vectorised.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from . import props
from .config import (L, H, HC, T0, TINF, HCONV, TF, DT, P0, PZT, Q0, YQ,
                     WQ, TAU, MESH)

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
        self.dofs = np.stack([2 * self.elems, 2 * self.elems + 1], 2).reshape(-1, 8)
        self._unit_matrices()

    def _unit_matrices(self):
        self.detJ = 0.25 * self.hx * self.hy
        Jinv = np.diag([2 / self.hx, 2 / self.hy])
        self.N, self.B = [], []
        Kxx, Kyy, M = np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4))
        K11, K12, K22 = np.zeros((8, 8)), np.zeros((8, 8)), np.zeros((8, 8))
        for xi in GAUSS:
            for eta in GAUSS:
                N, dN = _shape(xi, eta)
                B = Jinv @ dN
                self.N.append(N)
                self.B.append(B)
                Kxx += np.outer(B[0], B[0]) * self.detJ
                Kyy += np.outer(B[1], B[1]) * self.detJ
                M += np.outer(N, N) * self.detJ
                e = self._strain_matrix(B)
                K11 += np.outer(e[0], e[0]) * self.detJ
                K22 += np.outer(e[1], e[1]) * self.detJ
                K12 += (np.outer(e[0], e[1]) + np.outer(e[1], e[0])) * self.detJ
        # shear term with one-point quadrature (selective reduced integration)
        self.Bc = self._strain_matrix(Jinv @ _shape(0.0, 0.0)[1])
        K66 = np.outer(self.Bc[2], self.Bc[2]) * self.hx * self.hy
        self.Kxx, self.Kyy, self.M = Kxx, Kyy, M
        self.K11, self.K12, self.K22, self.K66 = K11, K12, K22, K66

    @staticmethod
    def _strain_matrix(B):
        e = np.zeros((3, 8))
        e[0, 0::2], e[1, 1::2] = B[0], B[1]
        e[2, 0::2], e[2, 1::2] = B[1], B[0]
        return e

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


# coupled problem (Appendix A) ------------------------------------------------

def solve_mechanical(mesh, T, cache=None):
    nn = mesh.nn
    P = props.elastic(mesh.yc / H)
    if cache is None:
        ke = (P["C11"][:, None, None] * mesh.K11 + P["C12"][:, None, None] * mesh.K12
              + P["C22"][:, None, None] * mesh.K22 + P["C66"][:, None, None] * mesh.K66)
        K = _assemble(mesh.dofs, ke, 2 * nn)
        left = mesh.boundary(0, 0.0)
        free = np.setdiff1d(np.arange(2 * nn), np.concatenate([2 * left, 2 * left + 1]))
        cache = (spl.splu(K[free][:, free].tocsc()), free)
    lu, free = cache

    dT = T - T0
    f = np.zeros(2 * nn)
    for N, B in zip(mesh.N, mesh.B):
        s = (dT[mesh.elems] @ N) * mesh.detJ
        rx, ry = np.zeros(8), np.zeros(8)
        rx[0::2], ry[1::2] = B[0], B[1]
        fe = (P["b1"][:, None] * rx + P["b2"][:, None] * ry) * s[:, None]
        np.add.at(f, mesh.dofs, fe)
    top = mesh.boundary(1, H)
    le = np.diff(mesh.nodes[top, 0])
    np.add.at(f, 2 * top[:-1] + 1, -P0 * le / 2)
    np.add.at(f, 2 * top[1:] + 1, -P0 * le / 2)

    u = np.zeros(2 * nn)
    u[free] = lu.solve(f[free])
    return u, cache


def nodal_strain(mesh, u):
    eps = u[mesh.dofs] @ mesh.Bc.T
    acc, cnt = np.zeros((mesh.nn, 3)), np.zeros(mesh.nn)
    np.add.at(acc, mesh.elems, np.repeat(eps[:, None, :], 4, axis=1))
    np.add.at(cnt, mesh.elems, 1.0)
    return acc / cnt[:, None]


def solve_electric(mesh, eps, cache=None):
    if cache is None:
        els = mesh.elems[mesh.yc >= HC]
        nodes = np.unique(els)
        local = -np.ones(mesh.nn, int)
        local[nodes] = np.arange(len(nodes))
        conn = local[els]
        ke = np.broadcast_to(PZT["kappa33"] * (mesh.Kxx + mesh.Kyy), (len(els), 4, 4))
        K = _assemble(conn, ke, len(nodes))
        grounded = np.where(np.isclose(mesh.nodes[nodes, 1], HC))[0]
        free = np.setdiff1d(np.arange(len(nodes)), grounded)
        cache = (spl.splu(K[free][:, free].tocsc()), free, nodes, conn, els)
    lu, free, nodes, conn, els = cache
    f = np.zeros(len(nodes))
    for N, B in zip(mesh.N, mesh.B):
        exx = eps[els, 0] @ N
        np.add.at(f, conn, B[1][None, :] * (PZT["e31"] * exx * mesh.detJ)[:, None])
    phi = np.zeros(mesh.nn)
    sol = np.zeros(len(nodes))
    sol[free] = lu.solve(f[free])
    phi[nodes] = sol
    return phi, cache


def stored_energy(mesh, phi):
    els = mesh.elems[mesh.yc >= HC]
    return sum(0.5 * PZT["kappa33"] * np.sum((phi[els] @ B.T) ** 2) * mesh.detJ
               for B in mesh.B)


def reference(nx=MESH[0], ny=MESH[1], times=(6.0, 20.0, 60.0), coupled=False, dt=DT):
    mesh = Mesh(nx, ny)
    out = {"nx": nx, "ny": ny, "times": list(times), "T": solve_thermal(mesh, times, dt)}
    if coupled:
        out.update(u={}, phi={}, W={})
        mc = ec = None
        for t in times:
            u, mc = solve_mechanical(mesh, out["T"][t], mc)
            phi, ec = solve_electric(mesh, nodal_strain(mesh, u), ec)
            out["u"][t], out["phi"][t], out["W"][t] = u, phi, stored_energy(mesh, phi)
    return mesh, out
