"""Network-size sweep: widths 2-64 (91 to 13 979
parameters), seeds 1-3, 9000 EFE.

At every size each optimiser uses the settings selected for the
3931-parameter network (configs/selected_settings.json); nothing is retuned. At width 32 the
main-benchmark runs are reused. Full CMA-ES is run only up to n = 1211.

    python scripts/05_sweep.py
    python scripts/05_sweep.py --retuned     # use results/selected_w<width>.json
                                             # where 03_tune.py has produced one
"""
import argparse
from pathlib import Path

from pinnbench import runs
from pinnbench.config import BUDGET
from pinnbench.paths import RESULTS

WIDTHS = (2, 4, 8, 16, 32, 64)
METHODS = ("L-BFGS", "Adam", "PSO", "DE", "sep-CMA-ES", "CMA-ES")

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
ap.add_argument("--retuned", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()

out = args.out or RESULTS / ("sweep_retuned.jsonl" if args.retuned else "sweep.jsonl")
fixed = runs.settings()
have = {(r["optimiser"], r["width"], r["seed"]) for r in runs.done(out)}
if not args.retuned:
    # width 32 is the main benchmark
    for r in runs.done(RESULTS / "benchmark.jsonl"):
        if r["optimiser"] in METHODS and r["seed"] in args.seeds:
            have.add((r["optimiser"], 32, r["seed"]))

for width in args.widths:
    opts = fixed
    tuned = RESULTS / f"selected_w{width}.json"
    if args.retuned:
        if not tuned.exists():
            print(f"width {width}: no {tuned.name}, skipped")
            continue
        opts = runs.settings(tuned)
    for seed in args.seeds:
        for name in METHODS:
            if (name, width, seed) in have:
                continue
            prob = runs.problem(seed, width)
            if name == "CMA-ES" and prob.dim > 1211:
                continue
            settings = opts.get(name, fixed[name])
            runs.report(runs.run_and_record(out, name, seed, BUDGET, settings, width=width))
