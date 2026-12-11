"""Run the steps of the benchmark in order.

    python run_all.py                  # steps 1, 2, 4-9 (about 8 h on one desktop CPU)
    python run_all.py --steps 1 2      # only the listed steps
    python run_all.py --list           # show the steps

Each step is one script in scripts/. Results go to results/ and figures/. The run
scripts skip the runs they have already recorded, so an interrupted run_all.py can
be started again and carries on where it stopped. Step 3 (tuning) is not run by
default: steps 4-8 use the stored settings in configs/selected_settings.json.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [str(s) for s in range(1, 11)]

#        script and arguments                      what it does                       time
STEPS = {
    "1": (["01_closure.py"], "cell problems and closure", "10 min"),
    "2": (["02_reference.py"], "finite-element reference and scales", "1 min"),
    "3": (["03_tune.py"], "tuning on seed 0 (optional)", "1 h"),
    "4": (["04_benchmark.py"], "main benchmark, 9 optimisers x 10 seeds", "1.5 h"),
    "5": (["05_sweep.py"], "network-size sweep", "3 h"),
    "6": (["06_extended.py"], "90 000-EFE runs", "1 h"),
    "6b": (["06_extended.py", "--budget", "27000", "--optimisers", "L-BFGS",
            "--seeds", *SEEDS], "27 000-EFE runs", "1 h"),
    "7": (["07_ablation.py"], "PI-HPGO ablation", "45 min"),
    "8": (["08_primal_vs_mixed.py"], "primal against mixed form", "10 min"),
    "9": (["09_analysis.py"], "summary tables, statistics, figures", "1 min"),
}
DEFAULT = ["1", "2", "4", "5", "6", "6b", "7", "8", "9"]


def main():
    ap = argparse.ArgumentParser(description="Run the benchmark steps in order.")
    ap.add_argument("--steps", nargs="+", choices=list(STEPS), default=DEFAULT,
                    help="steps to run (default: %(default)s)")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    args = ap.parse_args()

    if args.list:
        for key, (cmd, what, t) in STEPS.items():
            print(f"{key:>3}  {what:40s} ~{t:7s} python scripts/{' '.join(cmd)}")
        return

    # lets the scripts import pinnbench even if the package was not installed
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH")) if p)

    start = time.time()
    for key in (k for k in STEPS if k in args.steps):
        cmd, what, _ = STEPS[key]
        print(f"\n=== step {key}: {what}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]],
                           cwd=ROOT, env=env)
        if r.returncode:
            sys.exit(f"step {key} failed (exit code {r.returncode})")
        print(f"=== step {key} done in {(time.time() - t) / 60:.1f} min", flush=True)
    print(f"\nall done in {(time.time() - start) / 3600:.2f} h; "
          f"see results/ and figures/")


if __name__ == "__main__":
    main()
