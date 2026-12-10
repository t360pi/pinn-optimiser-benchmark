# pinn-optimiser-benchmark

Code for the paper

> A.-S. T. Hussain, K. M. Their, T. A. Taha, P. Shah, R. Sekhar, M. M. Shwaysh and A. D. Radhi,
> *Equal-Budget Comparison of Gradient-Based and Population-Based Optimisers for Training
> Physics-Informed Neural Networks on a Homogenised Transient Heat-Conduction Benchmark*
> (submitted).

Archived release: https://doi.org/10.5281/zenodo.XXXXXXX

Nine optimisers (Adam, L-BFGS, Adam→L-BFGS, PSO, DE, GWO, SA, sep-CMA-ES and the
hybrid PI-HPGO) train the same mixed-form PINN for transient heat conduction in a
graded fibre composite with a bonded PZT layer. Every optimiser gets the same
budget of equivalent forward evaluations (EFE) and the same ten seeds. The
composite's conductivity comes from FFT cell problems, and the reference
solution comes from a mesh-converged finite-element model.

## Layout

```
pinnbench/          the package
  config.py         material data, geometry, loading, grids, budget, seeds
  micro.py          FFT cell problems (conductivity, plane-strain elasticity) and the analytical bounds
  closure.py        quintic closure in v_f fitted to the cell problems
  props.py          graded properties, bond-line blend, heat source
  fem.py            Q4 finite-element reference (thermal; coupled solver for the appendix)
  scales.py         non-dimensionalisation constants from a coarse pilot solution
  pinn.py           network, collocation points, mixed and primal residuals
  optim.py          the EFE budget and the optimisers
  tuning.py         tuning search spaces (Section 2.5)
  evaluate.py       errors against the reference
  runs.py           run an optimiser and append one JSON record per run
  stats.py          Mann-Whitney / Cliff's delta, Friedman, Wilcoxon-Holm, bootstrap
configs/
  table2_selected.json   the selected settings of Table 2
scripts/            01_ ... 09_, in the order they are run
tests/              quick checks (pytest)
```

## Installation

Python 3.11 or newer; everything runs on a CPU. From the repository root:

Linux / macOS

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e . pytest
```

Windows (Command Prompt or PowerShell)

```
py -m venv .venv
.venv\Scripts\python.exe -m pip install -e . pytest
```

On Windows there is no need to activate the environment: write
`.venv\Scripts\python.exe` wherever the commands below say `python`, for example
`.venv\Scripts\python.exe scripts\01_closure.py`. (To activate it anyway, run
`.venv\Scripts\activate.bat` in Command Prompt or `.venv\Scripts\Activate.ps1` in
PowerShell.)

The paper used Python 3.13 with NumPy 2.5, SciPy 1.18 and JAX 0.11, pinned in
`requirements.txt`; to install exactly those, run `pip install -r requirements.txt`
before `pip install -e .`. The code also runs with Python 3.15, NumPy 2.5.5,
SciPy 1.18.1 and JAX 0.12.1.

The paper's runs were single-threaded. To do the same, set two environment
variables before running the scripts:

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

## Reproducing the results

Run the scripts from the repository root, in this order. They write to `results/`
and `figures/`. The run scripts append to `.jsonl` files and skip runs that are
already there, so an interrupted script can be started again. The times are rough
figures for one core.

| step | command | produces | time |
|---|---|---|---|
| 1 | `python scripts/01_closure.py` | closure (`results/closure.json`), Table 3 | ~10 min |
| 2 | `python scripts/02_reference.py` | reference (`results/reference.npz`), Table 4, time-step check, Table S2 | ~5 min |
| 3 | `python scripts/03_tune.py` | tuning runs, `results/selected_w32.json` (Table 2) | ~3 h |
| 4 | `python scripts/04_benchmark.py` | `results/benchmark.jsonl` (9 optimisers x 10 seeds) | ~2 h |
| 5 | `python scripts/05_sweep.py` | `results/sweep.jsonl` (network-size sweep) | ~2 h |
| 6 | `python scripts/06_extended.py` | 90 000-EFE runs (Section 3.3) | ~2 h |
| 6b | `python scripts/06_extended.py --budget 27000 --optimisers L-BFGS --seeds 1 2 3 4 5 6 7 8 9 10` | 27 000-EFE runs (Section 3.6) | ~1 h |
| 7 | `python scripts/07_ablation.py` | PI-HPGO ablation (Table 9) | ~1 h |
| 8 | `python scripts/08_primal_vs_mixed.py` | primal vs mixed form (Table 8) | ~20 min |
| 9 | `python scripts/09_analysis.py` | Tables 5-7, the statistics of Section 3.5, Figs. 4-6 | 1 min |

Step 3 is optional. Steps 4-8 use `configs/table2_selected.json` by default,
which holds the settings printed in Table 2. To use your own tuning output instead:

```
python scripts/04_benchmark.py --settings results/selected_w32.json
```

A short check that everything works (the first takes a few seconds, the second
needs steps 1 and 2 and takes about a minute):

```
pytest tests
python scripts/04_benchmark.py --seeds 1 --optimisers L-BFGS PSO --out results/check.jsonl
```

## What the paper reports

- Table 3: FFT conductivity 0.4369 at v_f = 0.30, within 0.02 % of Rayleigh's solution.
- Table 4: peak temperature rise at t = 60 s of 7.23057 K on the 160 x 64 mesh.
- Table 5 (mean final loss over seeds 1-10): L-BFGS 3.58e-4, Adam→L-BFGS 1.49e-3,
  Adam 4.59e-3, PI-HPGO 5.54e-3, then SA, PSO, sep-CMA-ES, GWO and DE between
  0.51 and 1.05.

The FFT and finite-element numbers are deterministic. Training runs depend on the
seed, the JAX version and the hardware, so expect the same ranking and the same
orders of magnitude rather than identical digits. The same holds for wall times
and for the per-evaluation costs printed by step 8: the primal form's second
derivatives are taken here as nested forward-mode products (`jax.jvp`), and how
much they cost relative to the mixed form depends on the JAX version and the machine.

## Conventions

- **Budget.** A loss evaluation costs 1 EFE and a loss-and-gradient evaluation 3 EFE.
  `optim.Budget` counts every call and stops the optimiser when the budget is spent.
  The loss that is recorded always uses unit weights, including for PI-HPGO, which
  adapts its weights during training.
- **Seeds.** Seed 0 is used only for tuning; seeds 1-10 are used for evaluation. The
  seed fixes the collocation points, the initial network and the optimiser's random numbers.
- **Tuning.** Each optimiser other than standalone L-BFGS is run at 16 configurations
  (a fixed default plus 15 Sobol points in its search space, `pinnbench/tuning.py`).
  Standalone L-BFGS is run at the history sizes m = 5, 10, 25, 50 and 100.
- **Network-size sweep.** Widths 2, 4, 8, 16, 32 and 64 give 91, 179, 427, 1211, 3931
  and 13 979 parameters. At every width each optimiser uses the settings selected for
  the 3931-parameter network; they are not retuned. Full CMA-ES is run only up to 1211
  parameters and uses the same initial step size as sep-CMA-ES. To retune at a width,
  run `03_tune.py --width W` and then `05_sweep.py --retuned`.
- **Precision.** Networks are trained in single precision; the FFT and finite-element
  solvers run in double precision.

## Citation

If you use this code, please cite the paper and the archived release (see
`CITATION.cff`).

## Licence

MIT, see `LICENSE`.
