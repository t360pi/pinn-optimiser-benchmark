"""Running optimisers and storing one JSON record per run.

Records are appended to a .jsonl file, so an interrupted experiment can be
restarted and will skip the runs it already has.
"""
import json
from pathlib import Path

import numpy as np

from . import optim, pinn
from .evaluate import temperature_errors
from .paths import RESULTS, CONFIGS

_problems = {}


def problem(seed, width=32, form="mixed"):
    key = (seed, width, form)
    if key not in _problems:
        _problems.clear()           # keep one compiled problem in memory
        _problems[key] = pinn.build(seed, width, form)
    return _problems[key]


def settings(path=None):
    """Optimiser settings: configs/selected_settings.json unless another file
    (for example a tuning output) is given."""
    path = Path(path) if path else CONFIGS / "selected_settings.json"
    return json.loads(path.read_text())


def done(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_and_record(path, name, seed, budget, opts, width=32, form="mixed",
                   tag=None, save_params=False, evaluate=True):
    prob = problem(seed, width, form)
    bud = optim.run(prob, name, budget, opts)
    rec = {"tag": tag or name, "optimiser": name, "class": optim.CLASS[name],
           "seed": seed, "width": width, "n_params": prob.dim, "form": form,
           "budget": budget, "settings": opts, "loss": bud.best,
           "efe_used": bud.used, "wall": bud.wall(),
           "history": [[int(e), float(v)] for e, v in bud.history]}
    if evaluate:
        rec.update(temperature_errors(prob, bud.best_x))
    if save_params:
        pdir = RESULTS / "params"
        pdir.mkdir(exist_ok=True)
        np.save(pdir / f"{Path(path).stem}_{rec['tag']}_s{seed}.npy", bud.best_x)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def report(rec):
    extra = f"  err_T {rec['err_T']:.4f}" if "err_T" in rec else ""
    print(f"  {rec['tag']:22s} n={rec['n_params']:5d} seed {rec['seed']:2d}  "
          f"loss {rec['loss']:.3e}{extra}  {rec['wall']:.0f} s", flush=True)
