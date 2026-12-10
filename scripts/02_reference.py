"""Finite-element reference, mesh convergence (Table 4) and the
non-dimensionalisation constants (Supplementary Table S2).

    python scripts/02_reference.py
"""
import time

import numpy as np

from pinnbench import fem, scales
from pinnbench.config import T0, PROBE_TIMES, MESH, DT
from pinnbench.paths import RESULTS

t = time.perf_counter()
mesh, ref = fem.reference(*MESH, times=PROBE_TIMES)
elapsed = time.perf_counter() - t
np.savez(RESULTS / "reference.npz", xy=mesh.nodes,
         **{f"T_{tt:g}": ref["T"][tt] for tt in PROBE_TIMES})
print(f"reference {MESH[0]}x{MESH[1]}: {elapsed:.2f} s")
for tt in PROBE_TIMES:
    print(f"  t = {tt:4.0f} s   peak rise {ref['T'][tt].max() - T0:.4f} K")

print("mesh convergence at t = 60 s (Table 4)")
for nx, ny in ((60, 24), (100, 40), (160, 64), (220, 88)):
    _, r = fem.reference(nx, ny, times=(60.0,))
    print(f"  {nx:3d} x {ny:2d}   {r['T'][60.0].max() - T0:.5f} K")

_, half = fem.reference(*MESH, times=(60.0,), dt=DT / 2)
a, b = ref["T"][60.0].max() - T0, half["T"][60.0].max() - T0
print(f"halving the time step changes the peak rise by {100 * abs(b - a) / a:.3f} %")

S = scales.compute()
print("non-dimensionalisation constants")
for k, v in S.items():
    print(f"  {k:7s} {v:.4e}")
