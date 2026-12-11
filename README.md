# pinn-optimiser-benchmark 5.0.0

Equal-budget comparison of nine optimisers for training a physics-informed neural
network (PINN) on a transient heat-conduction problem in a graded fibre composite.

The problem is a 2-D strip, 40 mm long and 8 mm thick: a carbon-fibre composite
substrate whose fibre volume fraction rises from 0.30 at the base to 0.65 at
y = 6 mm, with a 2 mm piezoceramic (PZT-5H) layer bonded on top. A Gaussian
volumetric heat source in the PZT layer is switched on with a 12 s time
constant; the top face loses heat by convection to air at 298.15 K, the base is
held at 293.15 K and the sides are insulated.
The simulated time is 60 s.

The code

1. homogenises the composite with FFT cell problems and fits a closure for its
   conductivity as a function of fibre volume fraction;
2. solves the problem with finite elements to get a reference solution and the
   scales used to make the PINN loss dimensionless;
3. trains a mixed-form PINN (outputs temperature and heat flux) with nine
   optimisers, each given the same budget of 9000 equivalent forward evaluations
   (EFE) and the same ten seeds: L-BFGS, Adam followed by L-BFGS, Adam, the hybrid
   PI-HPGO, simulated annealing (SA), particle swarm (PSO), separable CMA-ES, grey
   wolf (GWO) and differential evolution (DE);
4. repeats the comparison over network sizes from 91 to 13 979 parameters, at
   longer budgets, for an ablation of PI-HPGO and for a primal-form network;
5. compares the optimisers statistically and draws the figures.

Everything runs on a CPU. No GPU is needed.


## Contents

```
run_all.py               runs all steps in order
requirements.txt         tested package versions
pyproject.toml           package definition and minimum versions
LICENSE                  MIT licence
configs/
  selected_settings.json optimiser settings used by the run scripts
pinnbench/               the library
  config.py              problem data (SI units), network size, budget, seeds
  micro.py               FFT cell problems and analytical estimates
  closure.py             closure fit, cached in results/closure.json
  props.py               graded properties and heat source
  fem.py                 finite-element reference solver
  scales.py              non-dimensionalisation constants
  pinn.py                mixed- and primal-form networks and their losses
  optim.py               the optimisers and the EFE budget
  tuning.py              search spaces of the tuning protocol
  runs.py                running an optimiser and recording the run
  evaluate.py            error against the finite-element reference
  stats.py               statistical tests
  paths.py               output folders
scripts/                 one script per step (01 to 09)
tests/                   quick checks (pytest)
```


## Installation

Python 3.11 or newer. Unpack the archive, open a terminal in the unpacked folder
(the one that contains `run_all.py`) and create a virtual environment.

Linux / macOS

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Windows (Command Prompt or PowerShell)

```
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

On Windows there is no need to activate the environment: write
`.venv\Scripts\python.exe` wherever the commands below say `python`.

`requirements.txt` pins the versions the code was tested with. If pip cannot find
them for your Python version, skip that line: `pip install -e .` alone installs
recent versions of NumPy, SciPy, JAX and Matplotlib, which also work. Install with
`-e` (editable), so that results are written to `results/` and `figures/` inside
this folder.


## Quick check

```
python -m pytest tests
```

(pytest is in `requirements.txt`) takes a few seconds and checks the FFT solver against Rayleigh's solution and
the statistical helpers. After steps 1 and 2 (below), a single short training run
checks the rest:

```
python scripts/04_benchmark.py --seeds 1 --optimisers L-BFGS --out results/check.jsonl
```

It takes about a minute and prints a final loss of about 1.8e-4 and an error
(`err_T`) of about 0.012.


## Running everything

```
python run_all.py
```

runs steps 1, 2 and 4 to 9 in order and takes about 8 hours on one desktop CPU.
`python run_all.py --list` lists the steps and `python run_all.py --steps 1 2 4 9`
runs only some of them. The run scripts record each run as soon as it finishes
and skip runs that are already recorded, so an interrupted run can be started
again with the same command.

The steps can also be run one at a time, from this folder:

| step | command | output | time |
|---|---|---|---|
| 1 | `python scripts/01_closure.py` | `results/closure.json`, `results/cell_check.csv` | 10 min |
| 2 | `python scripts/02_reference.py` | `results/reference.npz`, `results/scales.json` | 1 min |
| 3 | `python scripts/03_tune.py` | `results/tuning_w32.jsonl`, `results/selected_w32.json` | 1 h |
| 4 | `python scripts/04_benchmark.py` | `results/benchmark.jsonl` | 1.5 h |
| 5 | `python scripts/05_sweep.py` | `results/sweep.jsonl` | 3 h |
| 6 | `python scripts/06_extended.py` | `results/budget_90000.jsonl` | 1 h |
| 6b | `python scripts/06_extended.py --budget 27000 --optimisers L-BFGS --seeds 1 2 3 4 5 6 7 8 9 10` | `results/budget_27000.jsonl` | 1 h |
| 7 | `python scripts/07_ablation.py` | `results/ablation.jsonl` | 45 min |
| 8 | `python scripts/08_primal_vs_mixed.py` | `results/primal_vs_mixed.jsonl` | 10 min |
| 9 | `python scripts/09_analysis.py` | summary tables in `results/`, figures in `figures/` | 1 min |

Steps 1 and 2 must run first and step 9 last; it summarises whatever records
exist. Steps 4 to 8 can run in any order, but step 5 reuses the step-4 runs for
the 3931-parameter network, so run step 4 before step 5.

Step 3 is optional. Steps 4 to 8 use the stored settings in
`configs/selected_settings.json`. To use the output of step 3 instead, add
`--settings results/selected_w32.json` to `04_benchmark.py`, or copy that file
over `configs/selected_settings.json`.

Options of the run scripts (each script also has `--help`):

- `04_benchmark.py --seeds 1 2 --optimisers L-BFGS PSO --out results/other.jsonl`
- `05_sweep.py --widths 2 4 --seeds 1`; after `03_tune.py --width W`,
  `05_sweep.py --retuned` uses the settings tuned at each width
- `06_extended.py --budget N --optimisers ... --seeds ...`
- `07_ablation.py --seeds ...`, `08_primal_vs_mixed.py --seeds ...`
- `01_closure.py --resolution` adds a grid-convergence check of the cell
  problems (`results/cell_resolution.csv`; slow)


## Output

`results/`

- `closure.json`, `cell_check.csv`: closure coefficients; FFT conductivity,
  transverse modulus and expansion coefficient against Hashin-Shtrikman bounds,
  Rayleigh, Halpin-Tsai and Schapery estimates
- `reference.npz`, `scales.json`: reference temperature at 6, 20 and 60 s;
  non-dimensionalisation constants
- `*.jsonl`: one line per training run, with the optimiser, seed, network size,
  settings, final loss, EFE used, wall time, the loss history and the error
  against the reference
- `benchmark_summary.csv`: mean and spread of final loss and error per optimiser,
  bootstrap 95 % interval of the error, convergence rate, wall time
- `class_comparison.csv`: Mann-Whitney U test and Cliff's delta between
  gradient-based, hybrid and population-based methods
- `efe_to_threshold.csv`: median EFE to reach losses of 1, 0.1, 0.01 and 0.005

`figures/`

- `benchmark.png`: loss histories, error distributions, EFE to reach a loss of 0.1
- `network_size.png`: final loss and error against the number of parameters
- `statistics.png`: EFE to the thresholds, error against wall time, pooled losses

Step 9 also prints the Friedman test, Holm-adjusted Wilcoxon tests for four
pairs of optimisers, and summaries of the longer-budget and ablation runs. The
error is the relative L2 error of the temperature rise against the
finite-element reference, averaged over the three probe times.


## Expected results

From a full run on 64-bit Windows with Python 3.15, NumPy 2.5.5, SciPy 1.18.1 and
JAX 0.12.1.

The FFT and finite-element results are deterministic:

- conductivity at fibre volume fraction 0.30 / 0.65: 0.4369 / 1.0564 W/(m K)
- peak temperature rise at 60 s on the 60x24 / 160x64 / 220x88 meshes:
  7.22663 / 7.23057 / 7.23013 K; halving the time step changes it by 0.015 %
- temperature scale of the loss: 4.3482 K

Main benchmark (step 4), means over seeds 1-10:

| optimiser | class | final loss | error |
|---|---|---|---|
| L-BFGS | gradient | 4.06e-4 | 0.021 |
| Adam→L-BFGS | gradient | 1.49e-3 | 0.045 |
| Adam | gradient | 3.84e-3 | 0.093 |
| PI-HPGO | hybrid | 4.98e-3 | 0.097 |
| SA | population | 0.515 | 0.386 |
| PSO | population | 0.558 | 0.475 |
| sep-CMA-ES | population | 0.570 | 0.387 |
| GWO | population | 0.999 | 0.761 |
| DE | population | 1.13 | 0.820 |

Every gradient-based run ends below every population-based run (U = 0,
p = 9.4e-14, Cliff's delta = -1); Friedman chi2 = 71.8, p = 2.2e-12.

Other steps:

- network-size sweep (step 5), median final loss of the best population method
  divided by that of L-BFGS: 13 at 91 parameters, 1860 at 3931 and 3111 at 13 979
- 90 000 EFE (step 6): median final loss 2.6e-5 for L-BFGS, 0.52 for SA, 0.46
  for PSO
- 27 000 EFE (step 6b): L-BFGS mean error 0.0117, mean peak rise 7.225 K
- ablation (step 7), change in mean error against the full PI-HPGO: +7.7 %
  without adaptive weights, -1.0 % without subspace search, 0 without restarts,
  -22.8 % with a single member
- primal against mixed form (step 8): mean error 0.0408 against 0.0241

Training runs repeat exactly on the same machine and software. On other
machines or library versions individual runs differ, so expect the same ranking
and the same orders of magnitude rather than identical digits. The small
networks of the sweep, with three seeds each, vary most. Wall times depend on
the machine.


## Notes

- **Budget.** A loss evaluation costs 1 EFE and a loss-and-gradient evaluation
  3 EFE. `optim.Budget` counts every call and stops the optimiser when the budget
  is spent. The recorded loss always uses unit weights, also for PI-HPGO, which
  adapts its weights during training.
- **Seeds.** Seed 0 is used only for tuning; seeds 1-10 for evaluation. The seed
  fixes the collocation points, the initial network and the optimiser's random
  numbers.
- **Tuning.** Each optimiser other than standalone L-BFGS is run at 16
  configurations (a default plus 15 Sobol points in its search space,
  `pinnbench/tuning.py`); standalone L-BFGS at the history sizes 5, 10, 25, 50
  and 100. The lowest final loss on seed 0 wins. Some optimisers have near-ties,
  so a rerun of step 3 on other software can pick a neighbouring configuration.
- **Network sizes.** Widths 2, 4, 8, 16, 32 and 64 give 91, 179, 427, 1211, 3931
  and 13 979 parameters. Every width uses the settings selected for 3931
  parameters. Full CMA-ES is run only up to 1211 parameters.
- **Precision.** The networks are trained in single precision; the FFT and
  finite-element solvers run in double precision.
- **Threads.** JAX uses all cores by default. For single-threaded runs, set
  these variables before running the scripts:

  ```
  # Linux / macOS
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
  export OMP_NUM_THREADS=1

  # Windows, Command Prompt
  set XLA_FLAGS=--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1
  set OMP_NUM_THREADS=1

  # Windows, PowerShell
  $env:XLA_FLAGS = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
  $env:OMP_NUM_THREADS = "1"
  ```

- **Changing the problem.** The data are in `pinnbench/config.py`. After changing
  them, delete `results/closure.json` and `results/scales.json` so that they are
  rebuilt.


## Licence

MIT, see `LICENSE`.
