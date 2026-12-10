"""Tuning protocol (Section 2.5): 16 configurations per optimiser, five
history sizes for standalone L-BFGS, all on the tuning seed.

    python scripts/03_tune.py                    # the 3931-parameter network
    python scripts/03_tune.py --width 8          # same protocol at another size
    python scripts/03_tune.py --optimisers PSO DE

Writes results/tuning_w<width>.jsonl (every run) and results/selected_w<width>.json.
The width option is what a retuned network-size sweep would use; the paper's
sweep did not retune (it used the 3931-parameter settings at every size).
"""
import argparse
import json

from pinnbench import runs, tuning
from pinnbench.config import BUDGET, TUNE_SEED
from pinnbench.paths import RESULTS

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--budget", type=int, default=BUDGET)
ap.add_argument("--optimisers", nargs="+",
                default=["L-BFGS", "Adam-L-BFGS", "Adam", "PI-HPGO", "SA", "PSO",
                         "sep-CMA-ES", "GWO", "DE"])
args = ap.parse_args()

log = RESULTS / f"tuning_w{args.width}.jsonl"
have = {(r["optimiser"], json.dumps(r["settings"], sort_keys=True))
        for r in runs.done(log)}
for name in args.optimisers:
    for i, cfg in enumerate(tuning.configurations(name)):
        if (name, json.dumps(cfg, sort_keys=True)) in have:
            continue
        rec = runs.run_and_record(log, name, TUNE_SEED, args.budget, cfg,
                                  width=args.width, tag=f"{name}#{i}", evaluate=False)
        runs.report(rec)

selected = {}
for r in runs.done(log):
    best = selected.get(r["optimiser"])
    if best is None or r["loss"] < best["loss"]:
        selected[r["optimiser"]] = r
out = {name: r["settings"] for name, r in selected.items()}
(RESULTS / f"selected_w{args.width}.json").write_text(json.dumps(out, indent=1))
for name, r in selected.items():
    print(f"{name:12s} loss {r['loss']:.3e}  {r['settings']}")
