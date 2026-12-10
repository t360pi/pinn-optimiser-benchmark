"""Primal against mixed formulation (Section 3.7, Table 8): tuned L-BFGS,
9000 EFE, seeds 1-5, plus the cost of one loss-and-gradient evaluation.

    python scripts/08_primal_vs_mixed.py
"""
import time

import numpy as np

from pinnbench import runs
from pinnbench.config import BUDGET
from pinnbench.paths import RESULTS

out = RESULTS / "primal_vs_mixed.jsonl"
opts = runs.settings()["L-BFGS"]
have = {(r["form"], r["seed"]) for r in runs.done(out)}

for form in ("primal", "mixed"):
    prob = runs.problem(1, form=form)
    lam = np.ones(2, np.float32)
    prob.loss_grad(prob.x0, lam)[0].block_until_ready()      # compile
    t = time.perf_counter()
    for _ in range(50):
        prob.loss_grad(prob.x0, lam)[0].block_until_ready()
    cost = (time.perf_counter() - t) / 50 * 1e3
    print(f"{form}: {prob.dim} parameters, loss-and-gradient {cost:.1f} ms")
    for seed in range(1, 6):
        if (form, seed) not in have:
            rec = runs.run_and_record(out, "L-BFGS", seed, BUDGET, opts, form=form,
                                      tag=f"L-BFGS {form}")
            runs.report(rec)

for form in ("primal", "mixed"):
    rs = [r for r in runs.done(out) if r["form"] == form]
    loss = np.array([r["loss"] for r in rs])
    err = np.array([r["err_T"] for r in rs])
    print(f"{form:6s} loss {loss.mean():.2e} +- {loss.std(ddof=1):.1e}   "
          f"err_T {err.mean():.4f} +- {err.std(ddof=1):.4f}")
