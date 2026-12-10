"""Accuracy against the finite-element reference."""
import numpy as np

from .config import L, H, T0, TF, PROBE_TIMES
from .paths import RESULTS

_ref = None


def reference():
    global _ref
    if _ref is None:
        path = RESULTS / "reference.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run scripts/02_reference.py first")
        d = np.load(path)
        _ref = {"xy": d["xy"], "T": {t: d[f"T_{t:g}"] for t in PROBE_TIMES}}
    return _ref


def points(t):
    xy = reference()["xy"]
    return np.column_stack([xy[:, 0] / L, xy[:, 1] / H, np.full(len(xy), t / TF)])


def temperature_errors(problem, x):
    """Relative L2 error of the temperature rise at each probe time, their
    mean, and the predicted peak rise at the last probe time."""
    ref = reference()
    err = {}
    for t in PROBE_TIMES:
        rise = problem.temperature(x, points(t)) - T0
        true = ref["T"][t] - T0
        err[t] = float(np.linalg.norm(rise - true) / np.linalg.norm(true))
    t_end = PROBE_TIMES[-1]
    peak = float(np.max(problem.temperature(x, points(t_end)) - T0))
    return {"err_T": float(np.mean(list(err.values()))),
            "err_by_time": {f"{t:g}": e for t, e in err.items()},
            "peak_rise": peak,
            "peak_rise_ref": float(np.max(ref["T"][t_end] - T0))}
