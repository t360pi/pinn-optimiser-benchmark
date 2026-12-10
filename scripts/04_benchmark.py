"""Main benchmark: nine optimisers, 9000 EFE, evaluation seeds 1-10
(Table 5, Figs. 4 and 6).

    python scripts/04_benchmark.py                       # settings of Table 2
    python scripts/04_benchmark.py --settings results/selected_w32.json
    python scripts/04_benchmark.py --seeds 1 2 --optimisers L-BFGS PSO
"""
import argparse

from pinnbench import runs
from pinnbench.config import BUDGET, EVAL_SEEDS
from pinnbench.paths import RESULTS

NINE = ["L-BFGS", "Adam-L-BFGS", "Adam", "PI-HPGO", "SA", "PSO", "sep-CMA-ES",
        "GWO", "DE"]

ap = argparse.ArgumentParser()
ap.add_argument("--settings", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
ap.add_argument("--optimisers", nargs="+", default=NINE)
ap.add_argument("--out", default=str(RESULTS / "benchmark.jsonl"))
args = ap.parse_args()

opts = runs.settings(args.settings)
have = {(r["optimiser"], r["seed"]) for r in runs.done(args.out)}
for seed in args.seeds:            # seed-major, so each network is compiled once
    for name in args.optimisers:
        if (name, seed) not in have:
            runs.report(runs.run_and_record(args.out, name, seed, BUDGET, opts[name]))
