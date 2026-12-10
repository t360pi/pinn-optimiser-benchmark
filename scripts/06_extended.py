"""Longer budgets.

Tenfold budget (Section 3.3): L-BFGS, SA and PSO at 90 000 EFE, seeds 1-3.
    python scripts/06_extended.py

Tripled budget (Section 3.6, Fig. 7, Table S5): L-BFGS at 27 000 EFE, ten seeds.
    python scripts/06_extended.py --budget 27000 --optimisers L-BFGS --seeds 1 2 3 4 5 6 7 8 9 10
"""
import argparse

from pinnbench import runs
from pinnbench.paths import RESULTS

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=int, default=90000)
ap.add_argument("--optimisers", nargs="+", default=["L-BFGS", "SA", "PSO"])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
args = ap.parse_args()

out = RESULTS / f"budget_{args.budget}.jsonl"
opts = runs.settings()
have = {(r["optimiser"], r["seed"]) for r in runs.done(out)}
for seed in args.seeds:
    for name in args.optimisers:
        if (name, seed) not in have:
            runs.report(runs.run_and_record(out, name, seed, args.budget, opts[name],
                                            save_params=True))
