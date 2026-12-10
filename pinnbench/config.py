"""Problem data for the benchmark (SI units).

Everything here is listed in Supplementary Table S1 of the paper. If you change
a value, delete results/closure.json and results/scales.json so that the
closure and the non-dimensionalisation are rebuilt.
"""
import numpy as np

# Constituents. Both phases are isotropic; the fibre carries the transverse
# properties of a carbon fibre.
FIBRE = dict(E=15.0e9, nu=0.20, k=5.00, alpha=10.0e-6, rho=1790.0, cp=800.0)
MATRIX = dict(E=3.50e9, nu=0.35, k=0.25, alpha=60.0e-6, rho=1200.0, cp=1050.0)

# PZT-5H, isotropic approximation for the elastic part.
PZT = dict(E=62.0e9, nu=0.31, k=1.10, alpha=4.0e-6, rho=7500.0, cp=350.0,
           e31=-6.50, kappa33=1.30e-8)

# Geometry: strip of span L and thickness H, substrate below y = HC.
L = 0.040
H = 0.008
HC = 0.006
YP = HC / H           # interface in y/H
VF0, VF1 = 0.30, 0.65  # fibre volume fraction at y = 0 and y = HC
W_INT = 0.02          # half-width of the bond-line blend, in y/H (0.16 mm)

# Loading
T0 = 293.15      # base temperature
TINF = 298.15    # ambient
HCONV = 25.0     # convection coefficient on the top face
Q0 = 1.0e6       # peak volumetric loss in the PZT layer
YQ = 0.875       # centre of the Gaussian source, in y/H
WQ = 0.075       # width of the Gaussian source, in y/H
TAU = 12.0       # rise time of the source
TF = 60.0        # final time
P0 = 1.0e5       # pressure on the top face (coupled problem only)
PROBE_TIMES = (6.0, 20.0, 60.0)

# Cell problems
VF_FIT = np.round(np.arange(0.28, 0.6701, 0.03), 2)        # 14 fitting points
VF_CHECK = np.round(np.arange(0.30, 0.6501, 0.05), 2)      # 8 check points
N_COND = 2048          # grid of the conductivity cell problem
N_ELAST = 512          # grid of the elastic cell problems
CG_TOL = 1e-7
MS_TOL = 1e-10
FIT_DEGREE = 5

# Finite-element reference
MESH = (160, 64)
PILOT_MESH = (60, 24)
DT = 0.25

# Network and training
WIDTH = 32
DEPTH = 4
N_FOURIER = 8
OUT_SCALE = 0.1        # extra scaling of the last layer at initialisation
N_PDE = 2048
N_PZT = 512
N_FACE = 256
BOX = 6.0              # every optimiser keeps the parameters in [-BOX, BOX]
BUDGET = 9000          # equivalent forward evaluations (EFE)
TUNE_SEED = 0
EVAL_SEEDS = tuple(range(1, 11))


def lame(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return lam, mu
