"""FFT cell problems for a square array of circular fibres (transverse plane).

conductivity : Galerkin form G[k (E + e)] = 0 solved by conjugate gradients
               (Zeman et al. 2010), Nyquist modes removed.
elasticity   : Moulinec-Suquet basic scheme in plane strain, reference medium
               with the mean Lame constants of the two phases.
expansion    : same scheme with the plane-strain eigenstrain (1 + nu) alpha dT
               in each phase, at zero mean strain.

The analytical estimates used for verification (Hashin-Shtrikman, Rayleigh,
Halpin-Tsai, Schapery) are at the bottom of the file.
"""
import numpy as np

from .config import FIBRE, MATRIX, lame, CG_TOL, MS_TOL


def fibre_indicator(vf, n, smooth=None):
    """Fibre indicator on an n x n grid of pixel centres.

    smooth=None gives a sharp interface. A number gives the tanh transition of
    the original computations, with that half-width as a fraction of the cell
    edge (1/64 in the original submission).
    """
    R = np.sqrt(vf / np.pi)
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    r = np.hypot(X - 0.5, Y - 0.5)
    if smooth is None:
        return (r < R).astype(float)
    return 0.5 * (1.0 - np.tanh((r - R) / smooth))


def _mix(chi, key):
    return MATRIX[key] + (FIBRE[key] - MATRIX[key]) * chi


def _wavevectors(n):
    k1 = np.fft.fftfreq(n, 1.0 / n)
    k2 = np.fft.rfftfreq(n, 1.0 / n)
    K1, K2 = np.meshgrid(k1, k2, indexing="ij")
    nyq = np.zeros(K1.shape, bool)
    if n % 2 == 0:
        nyq |= np.abs(K1) == n // 2
        nyq |= K2 == n // 2
    return K1, K2, nyq


# conductivity ---------------------------------------------------------------

def conductivity(vf, n, smooth=None, tol=CG_TOL, maxit=2000):
    """Effective transverse conductivity of the cell (isotropic by symmetry).

    Returns (k_eff, number of CG iterations).
    """
    k = _mix(fibre_indicator(vf, n, smooth), "k")
    K1, K2, nyq = _wavevectors(n)
    k2 = K1**2 + K2**2
    k2[0, 0] = 1.0
    g11, g12, g22 = K1 * K1 / k2, K1 * K2 / k2, K2 * K2 / k2
    for g in (g11, g12, g22):
        g[0, 0] = 0.0
        g[nyq] = 0.0

    def project(f1, f2):
        a, b = np.fft.rfft2(f1), np.fft.rfft2(f2)
        return (np.fft.irfft2(g11 * a + g12 * b, s=(n, n)),
                np.fft.irfft2(g12 * a + g22 * b, s=(n, n)))

    # unit macroscopic gradient along x; solve G[k e] = -G[k E] for e
    b1, b2 = project(-k, np.zeros_like(k))
    e1, e2 = np.zeros_like(k), np.zeros_like(k)
    r1, r2 = b1.copy(), b2.copy()
    p1, p2 = r1.copy(), r2.copy()
    rr = np.vdot(r1, r1) + np.vdot(r2, r2)
    bnorm = np.sqrt(rr)
    it = 0
    while it < maxit and np.sqrt(rr) > tol * bnorm:
        q1, q2 = project(k * p1, k * p2)
        a = rr / (np.vdot(p1, q1) + np.vdot(p2, q2))
        e1 += a * p1
        e2 += a * p2
        r1 -= a * q1
        r2 -= a * q2
        rr_new = np.vdot(r1, r1) + np.vdot(r2, r2)
        p1 = r1 + (rr_new / rr) * p1
        p2 = r2 + (rr_new / rr) * p2
        rr = rr_new
        it += 1
    return float(np.mean(k * (1.0 + e1))), it


# elasticity and expansion ---------------------------------------------------

class _Elastic:
    """Basic Moulinec-Suquet scheme, strains stored as (xx, yy, xy)."""

    def __init__(self, vf, n, smooth=None):
        chi = fibre_indicator(vf, n, smooth)
        self.n = n
        lf, mf = lame(FIBRE["E"], FIBRE["nu"])
        lm, mm = lame(MATRIX["E"], MATRIX["nu"])
        self.lam = lm + (lf - lm) * chi
        self.mu = mm + (mf - mm) * chi
        # in-plane stress-free strain under eps_zz = 0
        self.eig = (1 + FIBRE["nu"]) * FIBRE["alpha"] * chi \
            + (1 + MATRIX["nu"]) * MATRIX["alpha"] * (1 - chi)
        self.l0, self.m0 = 0.5 * (lf + lm), 0.5 * (mf + mm)
        K1, K2, nyq = _wavevectors(n)
        k2 = K1**2 + K2**2
        k2[0, 0] = 1.0
        self.x1, self.x2, self.k2 = K1, K2, k2
        self.zero = nyq.copy()
        self.zero[0, 0] = True

    def stress(self, exx, eyy, exy, dT=0.0):
        a, b = exx - self.eig * dT, eyy - self.eig * dT
        tr = a + b
        return (self.lam * tr + 2 * self.mu * a,
                self.lam * tr + 2 * self.mu * b,
                2 * self.mu * exy)

    def gamma(self, txx, tyy, txy):
        """Apply the Green operator of the reference medium to a polarisation."""
        a, b, c = (np.fft.rfft2(t) for t in (txx, tyy, txy))
        x1, x2, k2 = self.x1, self.x2, self.k2
        t1 = a * x1 + c * x2          # (tau xi)_x
        t2 = c * x1 + b * x2          # (tau xi)_y
        xtx = x1 * t1 + x2 * t2
        c0 = (self.l0 + self.m0) / (self.m0 * (self.l0 + 2 * self.m0))
        g = 1.0 / (2 * self.m0 * k2)
        out = []
        for i, j in ((0, 0), (1, 1), (0, 1)):
            xi_i, xi_j = (x1, x2)[i], (x1, x2)[j]
            ti, tj = (t1, t2)[i], (t1, t2)[j]
            v = g * (ti * xi_j + xi_i * tj) - c0 * xi_i * xi_j * xtx / k2**2
            v[self.zero] = 0.0
            out.append(np.fft.irfft2(v, s=(self.n, self.n)))
        return out

    def solve(self, Exx, Eyy, Exy, dT=0.0, tol=MS_TOL, maxit=5000):
        n = self.n
        e = [np.full((n, n), Exx), np.full((n, n), Eyy), np.full((n, n), Exy)]
        for it in range(maxit):
            s = self.stress(*e, dT=dT)
            tr = e[0] + e[1]
            s0 = (self.l0 * tr + 2 * self.m0 * e[0],
                  self.l0 * tr + 2 * self.m0 * e[1],
                  2 * self.m0 * e[2])
            g = self.gamma(*(si - s0i for si, s0i in zip(s, s0)))
            new = [E - gi for E, gi in zip((Exx, Eyy, Exy), g)]
            change = np.sqrt(sum(np.sum((a - b)**2) for a, b in zip(new, e)))
            size = np.sqrt(sum(np.sum(a**2) for a in new))
            e = new
            if change < tol * max(size, 1e-300):
                break
        return [float(np.mean(si)) for si in self.stress(*e, dT=dT)], it + 1


def elasticity(vf, n, smooth=None):
    """Plane-strain effective stiffness (Voigt 11, 22, 12, engineering shear)
    and in-plane expansion coefficients (alpha_1, alpha_2).
    """
    cell = _Elastic(vf, n, smooth)
    C = np.zeros((3, 3))
    for col, E in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 0.5))):
        C[:, col], _ = cell.solve(*E)
    s, _ = cell.solve(0.0, 0.0, 0.0, dT=1.0)
    alpha = -np.linalg.solve(C, s)
    return C, alpha[:2]


def plane_strain_modulus(C):
    return C[0, 0] - C[0, 1]**2 / C[1, 1]


# analytical estimates --------------------------------------------------------

def hashin_shtrikman(vf):
    km, kf = MATRIX["k"], FIBRE["k"]
    lo = km + vf / (1 / (kf - km) + (1 - vf) / (2 * km))
    hi = kf + (1 - vf) / (1 / (km - kf) + vf / (2 * kf))
    return lo, hi


def rayleigh(vf):
    """Rayleigh's square-array conductivity (terms up to f^4)."""
    km, kf = MATRIX["k"], FIBRE["k"]
    beta = (kf - km) / (kf + km)
    return km * (1 + 2 * vf / (1 / beta - vf - 0.305827 * beta * vf**4))


def _longitudinal(vf):
    Ef, Em = FIBRE["E"], MATRIX["E"]
    EL = vf * Ef + (1 - vf) * Em
    nuLT = vf * FIBRE["nu"] + (1 - vf) * MATRIX["nu"]
    aL = (vf * Ef * FIBRE["alpha"] + (1 - vf) * Em * MATRIX["alpha"]) / EL
    return EL, nuLT, aL


def halpin_tsai(vf, xi=2.0, plane_strain=True):
    r = FIBRE["E"] / MATRIX["E"]
    eta = (r - 1) / (r + xi)
    ET = MATRIX["E"] * (1 + xi * eta * vf) / (1 - eta * vf)
    if not plane_strain:
        return ET
    EL, nuLT, _ = _longitudinal(vf)
    nuTL = nuLT * ET / EL
    return ET / (1 - nuLT * nuTL)


def schapery(vf, plane_strain=True):
    EL, nuLT, aL = _longitudinal(vf)
    aT = ((1 + FIBRE["nu"]) * FIBRE["alpha"] * vf
          + (1 + MATRIX["nu"]) * MATRIX["alpha"] * (1 - vf) - aL * nuLT)
    return aT + nuLT * aL if plane_strain else aT
