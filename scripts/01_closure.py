"""Cell problems -> closure H(v_f), and a check of the FFT solvers against
analytical estimates.

    python scripts/01_closure.py                 # closure + check
    python scripts/01_closure.py --resolution    # also grid convergence (slow)
"""
import argparse
import csv
import time

import numpy as np

from pinnbench import closure, micro
from pinnbench.config import VF_CHECK, N_COND, N_ELAST
from pinnbench.paths import RESULTS


def verification():
    rows = []
    for vf in VF_CHECK:
        lo, hi = micro.hashin_shtrikman(vf)
        k, _ = micro.conductivity(vf, N_COND)
        # coarse grid with a smoothed interface, against the sharp-interface result
        k_smooth, _ = micro.conductivity(vf, 96, smooth=1 / 64)
        C, a = micro.elasticity(vf, N_ELAST)
        ET = micro.plane_strain_modulus(C)
        ht, sch = micro.halpin_tsai(vf), micro.schapery(vf)
        ray = micro.rayleigh(vf)
        rows.append(dict(vf=vf, hs_lo=lo, hs_hi=hi, rayleigh=ray, k_smooth96=k_smooth,
                         k_fft=k, dk_pct=100 * (k / ray - 1), ET_ps_GPa=ET / 1e9,
                         dHT_pct=100 * (ET / ht - 1), aT_ps_1e6=a[0] * 1e6,
                         dSch_pct=100 * (a[0] / sch - 1)))
        r = rows[-1]
        print(f"  {vf:.2f}  [{lo:.3f}, {hi:.3f}]  {ray:.4f}  {k_smooth:.4f}  {k:.4f}"
              f"  {r['dk_pct']:+.2f}  {r['ET_ps_GPa']:.3f}  {r['dHT_pct']:+.1f}"
              f"  {r['aT_ps_1e6']:.2f}  {r['dSch_pct']:+.1f}", flush=True)
    return rows


def resolution():
    rows = []
    for vf in (0.30, 0.50, 0.65):
        for n in (32, 64, 128, 256, 512, 1024, 2048):
            k, it = micro.conductivity(vf, n)
            rows.append(dict(vf=vf, n=n, k=k, iterations=it))
            print(f"  conductivity vf={vf:.2f} N={n:5d}  k={k:.4f}", flush=True)
        for n in (64, 128, 256, 512, 1024):
            C, a = micro.elasticity(vf, n)
            rows.append(dict(vf=vf, n=n, ET_ps_GPa=micro.plane_strain_modulus(C) / 1e9,
                             aT_ps_1e6=a[0] * 1e6))
            print(f"  elastic      vf={vf:.2f} N={n:5d}  E={rows[-1]['ET_ps_GPa']:.3f}"
                  f"  a={rows[-1]['aT_ps_1e6']:.2f}", flush=True)
    return rows


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", action="store_true")
    args = ap.parse_args()

    t = time.time()
    print(f"closure: {len(closure.VF_FIT)} volume fractions, grids {N_COND}/{N_ELAST}")
    closure.build()
    res = closure.max_fit_residual()
    print("max relative fit residual: k %.2e, elastic %.2e" %
          (res["k"], max(res[n] for n in ("C11", "C12", "C22", "C66"))))

    print("check (vf, HS bounds, Rayleigh, k smooth N=96, k FFT, dk%, E_T^ps, dHT%,"
          " a_T^ps, dSch%)")
    write_csv(verification(), RESULTS / "cell_check.csv")
    if args.resolution:
        write_csv(resolution(), RESULTS / "cell_resolution.csv")
    print(f"done in {time.time() - t:.0f} s")
