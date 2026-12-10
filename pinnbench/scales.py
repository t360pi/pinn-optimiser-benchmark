"""Non-dimensionalisation constants from one coarse pilot FE solve.

Output scales S make each network output O(1); residual norms N are the r.m.s.
size of the dominant term of each equation. Both are computed once and then
frozen, so no optimiser sees a hand-tuned objective (Supplementary Table S2).
"""
import json

import numpy as np

from . import fem, props
from .config import L, H, T0, TINF, HCONV, TF, PILOT_MESH
from .paths import RESULTS

PATH = RESULTS / "scales.json"
PILOT_TIMES = (5.0, 20.0, 45.0, 60.0)


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def compute(save=True):
    nx, ny = PILOT_MESH
    mesh, ref = fem.reference(nx, ny, times=PILOT_TIMES)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    k, rc = props.thermal(y / H)
    grid = (nx + 1, ny + 1)

    def d(f, axis):
        h = mesh.hx if axis == 0 else mesh.hy
        return np.gradient(f.reshape(grid), h, axis=axis).ravel()

    rise = np.stack([ref["T"][t] - T0 for t in PILOT_TIMES])
    rate = np.gradient(rise, np.array(PILOT_TIMES), axis=0)
    top = np.isclose(y, H)
    S = {"dT": [], "qx": [], "qy": []}
    N = {"qx": [], "qy": [], "T": [], "top": []}
    for i, t in enumerate(PILOT_TIMES):
        qx, qy = -k * d(rise[i], 0), -k * d(rise[i], 1)
        Q = props.source(x / L, y / H, t / TF)
        S["dT"].append(_rms(rise[i]))
        S["qx"].append(_rms(qx))
        S["qy"].append(_rms(qy))
        N["qx"].append(_rms(qx))
        N["qy"].append(_rms(qy))
        N["T"].append(max(_rms(rc * rate[i]), _rms(d(qx, 0)), _rms(d(qy, 1)), _rms(Q)))
        N["top"].append(max(_rms(qy[top]), _rms(HCONV * (rise[i][top] + T0 - TINF))))

    out = {"DT_REF": max(S["dT"]), "S_QX": max(S["qx"]), "S_QY": max(S["qy"]),
           "N_QX": max(N["qx"]), "N_QY": max(N["qy"]), "N_T": max(N["T"]),
           "N_TB": max(N["top"]), "N_TQX": max(N["qx"])}
    if save:
        PATH.write_text(json.dumps(out, indent=1))
    return out


def load():
    if not PATH.exists():
        return compute()
    return json.loads(PATH.read_text())
