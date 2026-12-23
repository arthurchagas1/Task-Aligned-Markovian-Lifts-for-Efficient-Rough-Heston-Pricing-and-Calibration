# Task-Aligned Markovian Lifts for Efficient Rough Heston Pricing and Calibration

Reproducibility repository of the paper.

A Markovian lift replaces the fractional kernel of rough Heston by a sum of `m`
exponentials, so that European options can be priced with `m` auxiliary states. The paper
chooses the weights and decay rates of the lift for the **pricing task**: it minimises
vega-normalised pricing errors, conditioned only on the roughness `H` and the maturity `T`,
and keeps the original characteristic-function pricer. A first-order analysis turns the
problem into a quadrature rule for a low-dimensional family of sensitivities. Solving that
first-order problem gives the *sensitivity-optimal lift*, which is the starting point of the
optimisation. The lifts are compared with the strongest kernel-level rule (BL2 of Bayer &
Breneis, computed with the authors' own code) on certified reference prices, on a stress
family, outside the training distribution and on every weekly SPX surface from 2013 to 2025.

The repository contains:
- all the code;
- the scripts that reproduce every experiment;
- every intermediate and final result of the reported run of the synthetic experiments;
- a script that regenerates every table of the paper from those results and compares it with
  the frozen copy in `reference/`.

The SPX option data are licensed and cannot be redistributed, so neither they nor any file
derived from them is included (see `DATA_AVAILABILITY.md`). The code of the SPX study is
complete and runs on any panel in the documented format.

## Quick start (no GPU, about a minute)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tools/smoke_test.py            # pricer checks + table regeneration (CPU)
python tools/paper_tables.py --check  # all tables -> results/tables/
```

`paper_tables.py --check` regenerates the LaTeX of every table from `results/` and compares
it, table by table, with `reference/main_tables.tex` and `reference/extra_tables.tex`. It
also recomputes the reference accuracy and the rank table (Table 3) and compares them with
`reference/numbers.json`. It exits with an error if anything differs. The tables of the SPX
study (Table 6 and the calibration tables) are reported as not regenerated unless the SPX
scripts have been run on the licensed panel.

## Reproducing the experiments

Every stage reads and writes `results/`, which you can override with `QF_RESULTS=/path`.
A stage overwrites the files it produces. Because the shipped synthetic results are
complete, any synthetic stage can be re-run on its own.

| Script | What it does | Hardware, approx. time |
|---|---|---|
| `scripts/00_fetch_bl2.sh` | clones the BL2 reference code at the pinned commit (see `THIRD_PARTY.md`) | - |
| `scripts/10_synthetic_rules_reference.sh` | kernel rules (BL2, BL2+, L2+, L2-opt, L1-opt, geometric) and certified references | CPU, about 30 min; GPU, about 30 min |
| `scripts/20_synthetic_tal.sh` | task-aligned fits from the kernel-rule and continuation starts, per-instance oracle, design grid | 1 GPU, about 12 h |
| `scripts/30_synthetic_eval.sh` | test-strike evaluation of the kernel rules and of the fits of step 2; rank diagnostic | 1 GPU, about 1 h; CPU, about 2 h |
| `scripts/35_sol.sh` | sensitivity grids, sensitivity-optimal lifts, fits started from them, validation merge with the fits of step 2 (the final lifts), per-instance oracle, test evaluation, amortised lift | 1 GPU, about 1.5 days; CPU for the sensitivity-optimal lifts |
| `scripts/45_studies.sh` | first-order expansion, sensitivity-optimal vs task-aligned lifts, out-of-distribution study, static arbitrage and admissibility, cost benchmark | 1 GPU, about 6 h; CPU, a few hours |
| `scripts/40_spx.sh` | SPX: recalibration and H profile, rules, certified reference, market fits; **needs the licensed panel** | 1 GPU, about 4 h; about 6 h on 32 CPU cores |
| `scripts/40_spx_sol.sh` | SPX: final market lift (from the sensitivity-optimal lift), state efficiency (Table 6), calibration study, admissibility of the market rules; **needs the licensed panel** | 1 GPU, about 8 h; about 1 day on 40 CPU cores |
| `scripts/run_all.sh` | all of the above (the SPX stages only if the panel is present), then `paper_tables.py --check` | several GPU-days |

Times were measured on shared RTX 5090 GPUs and a many-core CPU.

Useful variables:
- `PYTHON` selects the interpreter.
- `CUDA_VISIBLE_DEVICES` selects the GPU.
- `WORKERS` sets the number of CPU processes.
- `BB_TIMEOUT` is the per-call timeout, in seconds, of the BL2 optimiser. The default is 20; the optimiser can hang near `H = 1/2`.
- `QF_SOL_START` (default `1`) selects the final lifts, started from the sensitivity-optimal lift. With `QF_SOL_START=0` the additional studies use the earlier lifts of step 2.

## Where each result comes from

Section and table names refer to the paper; `tab:` labels are those of `reference/*.tex`.
Unless stated otherwise, files are in `results/core/` (`core`), `results/studies/`
(`studies`) or `results/sol/` (`sol`).

| Paper | Script(s) | Result files |
|---|---|---|
| Reference accuracy | `core/certify_ref.py`, `core/ref_convergence.py` | core: `ref_certified_*.npz`, `certify_*.log`, `ref_convergence_*.log` |
| Table 2, RQ1 (`tab:rq1`) | `core/build_rules.py`, `core/evaluate.py` | core: `rules_rq2.npy`, `eval_rq2_final.csv`, `tal_rq2_htsol.npy`, `eval_rq2_sol.csv` |
| Table 3, rank | `core/sensitivity_rank.py`, `core/rank_null.py` | core: `rank_null_reduced.csv` (+ `_full1-3` convergence check) |
| First-order expansion (`tab:firstorder`, `tab:firstorder-lifts`) | `studies/e2_first_order.py` | sol: `e2_directions.csv`, `e2_spectrum.csv`, `e2_lifts.csv` |
| Table 4, RQ2 (`tab:rq2`) | `core/tal_fit.py`, `sol/merge_reval.py`, `core/evaluate.py` | core: `tal_{rq2,ood}_htsol.npy`, `tal_*_inst_fromHT.npy`, `eval_{rq2,ood}_{final,sol}.{csv,npy}`; sol: `merge_*.log` |
| Sensitivity-optimal lifts (`tab:sol`) | `studies/e3_sens_grid.py`, `e3_sens_fix.py`, `e3_sol.py`, `e3_eval.py` | studies: `e3_sens_rq2.npz`, `e3_SOLpos.npy`, `e3_SOL_signed.npy`, `tal_rq2_ht_fromSOL.npy`, `e3_eval.csv` |
| Table 5, RQ3 (`tab:rq3`) | `sol/sens_grid.py`, `sol/sol.py`, `core/tal_fit.py`, `sol/merge_reval.py`, `sol/amortize.py` | core: `tal_design_htsol.npy`, `net_rq2_tableS*.npy`, `eval_rq2_solT.csv`; sol: `sens_design.npz`, `sol_design.npy`, `tal_design_ht_fromSOL.npy` |
| Out of distribution (`tab:ood`, `tab:ood-full`) | `studies/e4_ood.py` | studies: `e4_rules.npy`, `e4_ref.npz`; sol: `e4_eval.csv`, `e4_stress.csv` |
| Table 6, RQ4 (`tab:rq4`) | `core/spx_*.py`, `sol/merge_reval.py --bench mkt_design`, `core/spx_rq4_summary.py` | `eval_spx_rq4_sol.csv`* |
| SPX recalibration and H profile | `core/spx_calibrate_paperbounds.py`, `core/spx_calibrate.py` | `spx_calib_wide.npy`, `spx_profile.npy`* |
| Calibration study (`tab:calib`, `tab:recovery`, `tab:bl2table`) | `studies/e1_calibrate.py`, `e1_table_check.py`, `e1_summary.py` | `e1_*`* |
| Static arbitrage and admissibility (`tab:arbitrage`) | `studies/e5_arbitrage.py`, `sol/admissibility.py`, `core/kernel_admissibility.py` | studies: `tal_design_ht_signed.npy`; sol: `e5_arbitrage.csv`, `kernel_admissibility.log` (synthetic lines) |
| Table 7, cost (`tab:cost`) | `core/cost_bench.py` | core: `cost_*_sol.*`, `cost_time_*.csv`, `cost_lookup.npy`; sol: `cost_sol.log` |

\* Written by `scripts/40_spx.sh` / `40_spx_sol.sh`; not shipped, because they are derived from
the licensed SPX panel.

`results/README.md` describes every shipped file.

## Layout

```text
src/                 pricers and lift construction
  gpu_pricer.py        batched (torch) fractional-Adams and lifted Riccati solvers + COS
  rough_heston.py      reference numpy pricer (fractional Adams, lifted, classical Heston)
  kernel_rules.py      exact L2 kernel error, L2+ / BL2+ rules, BL2 wrapper, sinc rule
  task_lift.py         task-aligned lift: residuals and Levenberg-Marquardt solver
  kernels.py           earlier free-node fits (L2-opt, L1-opt) and tuned geometric rule
  market.py            SPX panel loader, weekly quotes, calibration
  data.py, iv.py, metrics.py, rough_bergomi.py
experiments/core/    rules, references, task-aligned fits, evaluation, SPX, cost; common.py holds
                     the benchmarks, strike grids and the amortised (H, log T) table
experiments/sol/     sensitivity grids, sensitivity-optimal lifts, validation merge, amortised
                     lift, admissibility, main tables
experiments/studies/ first-order expansion (e2), sensitivity-optimal lifts of the main family (e3),
                     out of distribution (e4), arbitrage (e5), calibration (e1), extra tables
scripts/             the pipeline (bash)
tools/               paper_tables.py (all tables), smoke_test.py
results/             every output of the reported synthetic run (core/, studies/, sol/)
reference/           frozen tables and numbers of the paper
data/spx/            schema of the licensed SPX panel (data not included; place it here)
external/            placeholder for the BL2 reference code (fetched, not redistributed)
```

## Methods in one paragraph

**Reference prices.** They come from a fractional-Adams solver of the rough-Heston
Riccati-Volterra equation on a wide COS grid (512 terms, L = 16) at two time-step levels,
cross-checked by an independent dense sinc lift. A difference between two methods counts
only when it exceeds twice the reference uncertainty.

**The task-aligned lift.** For a given `(H, T)`, it minimises the vega-normalised price
error on fit strikes, averaged over draws of the other parameters from a prior. The solver
is Levenberg-Marquardt. Its main starting point is the sensitivity-optimal lift; the fits
from the kernel rules (BL2+, L2+), from continuation in `m` and the signed fit from BL2 are
kept as candidates. For each `(H, T)` and `m`, the final lift is the candidate with the
smallest loss on separate validation strikes and draws, all candidates being re-evaluated
with one common solver. Test strikes are never used.

**The sensitivity-optimal lift.** The exact forward-mode derivatives of the lifted pricer
at a dense base kernel give, for each training task, its sensitivity to adding an
exponential of rate `x` (81 rates, cubic spline in `log xT`) and to scaling the kernel. The
first-order problem `min ||B(x) w - y||^2` over positive weights and free rates is solved
by variable projection (NNLS weights) from several starts. No pricing is done in this step.

**The amortised lift.** It interpolates the final lifts of a regular `(H, log T)` design
grid. The nodes are interpolated in log-scaled units; the weights are the exact L2 weights at
the query point plus an interpolated task correction. Only branch-consistent grid points
are combined.

**Statistics.** Each configuration contributes one number, its worst test-strike error. We
report medians with bootstrap confidence intervals, upper quantiles, win rates, and
one-sided Wilcoxon tests against BL2 with a Holm correction.

## Software

The results were produced with Python 3.12.3, torch 2.12.0 (CUDA 13.0), numpy 2.4.6,
scipy 1.17.1, pandas 3.0.3 and mpmath 1.3.0 (`requirements.txt`). All computations are in
float64.

How closely a re-run matches depends on the stage:
- **Evaluation of the shipped lifts** reproduces the shipped numbers exactly.
- **CPU and GPU evaluation** agree to within 1e-7 bps.
- **Re-training a task-aligned lift** on another GPU or software stack reaches the same validation loss to within a few percent, with parameters that agree to about 1%, because the Levenberg-Marquardt path is sensitive to round-off. Medians in the tables then change in the last reported digit at most.
- **Timings** (Table 7, set-up and table-build costs) depend on the machine; ours were measured on shared GPUs.

## Licence

MIT (see `LICENSE`). This covers only the code in this repository. Third-party code and
data are described in `THIRD_PARTY.md` and `DATA_AVAILABILITY.md`.
