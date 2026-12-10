"""Ablation of PI-HPGO (Section 3.8, Table 9), ten seeds at 9000 EFE.

    python scripts/07_ablation.py
"""
import argparse

from pinnbench import runs
from pinnbench.config import BUDGET, EVAL_SEEDS
from pinnbench.paths import RESULTS

VARIANTS = {
    "full": {},
    "no adaptive weights": {"adaptive": False},
    "no subspace search": {"subspace": False},
    "no annealed restart": {"restart": False},
    "gradient only (P=1)": {"P": 1, "subspace": False, "restart": False},
}

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
args = ap.parse_args()

out = RESULTS / "ablation.jsonl"
base = runs.settings()["PI-HPGO"]
have = {(r["tag"], r["seed"]) for r in runs.done(out)}
for seed in args.seeds:
    for tag, change in VARIANTS.items():
        if (tag, seed) not in have:
            rec = runs.run_and_record(out, "PI-HPGO", seed, BUDGET, {**base, **change},
                                      tag=tag)
            runs.report(rec)
