# results/

Every output of the reported run of the synthetic experiments. Outputs of the SPX study are derived from
licensed data and are not included (see `DATA_AVAILABILITY.md`).

All errors are worst-strike implied-volatility errors in basis points. `.npy` files are pickled Python dicts
(`np.load(f, allow_pickle=True).item()`). `tables/` is written by `tools/paper_tables.py`.

- `core/`: rules, references, task-aligned fits, evaluations, cost (`experiments/core`, steps 1-3 and the evaluations of step 4);
- `studies/`: sensitivity-optimal lifts of the main family and the inputs of the additional studies (`experiments/studies`);
- `sol/`: sensitivity-optimal lifts of the other families, validation merges, additional studies with the final lifts (`experiments/sol`, `experiments/studies`).

## core/

| files | content |
|---|---|
| `build_rules_design.log`<br>`build_rules_ood.log`<br>`build_rules_rq2.log` | kernel errors, BL2 negative-weight shares and timings of the rule construction |
| `certify_ood.log`<br>`certify_rq2.log` | reference certification summary (Adams 1x/2x, sinc cross-check, coarse-reference error) |
| `ref_certified_ood.npz`<br>`ref_certified_rq2.npz` | certified reference IVs at the test strikes, uncertainty u, strike mask (`certify_ref.py`) |
| `ref_convergence_ood.log`<br>`ref_convergence_ood.npz`<br>`ref_convergence_rq2.log`<br>`ref_convergence_rq2.npz` | convergence of the reference in time steps and Fourier grid (`ref_convergence.py`) |
| `rules_design.npy`<br>`rules_ood.npy`<br>`rules_rq2.npy` | kernel rules per configuration and m: BL2 (authors' code, with fallback flag), BL2+, L2+ (OL2+), and for rq2/ood L2-opt, L1-opt, geometric (`build_rules.py`) |
| `rank_null_full1.csv`<br>`rank_null_full1.log`<br>`rank_null_full1.npy`<br>`rank_null_full2.csv`<br>`rank_null_full2.log`<br>`rank_null_full2.npy`<br>`rank_null_full3.csv`<br>`rank_null_full3.log`<br>`rank_null_full3.npy`<br>`rank_null_reduced.csv`<br>`rank_null_reduced.npy` | rank of the task family vs the Laplace operator and smooth random nulls (`rank_null.py`, Table 3) |
| `sensitivity_rank_full1.log`<br>`sensitivity_rank_full1.npy`<br>`sensitivity_rank_full2.log`<br>`sensitivity_rank_full2.npy`<br>`sensitivity_rank_full3.log`<br>`sensitivity_rank_full3.npy`<br>`sensitivity_rank_reduced.log`<br>`sensitivity_rank_reduced.npy` | Laplace-transformed pricing sensitivities and their numerical rank (`sensitivity_rank.py`) |
| `taltasks_design_ht_n24_8_c256.npz`<br>`taltasks_ood_ht_n24_8_c512.npz`<br>`taltasks_ood_inst_n24_8_c512.npz`<br>`taltasks_rq2_ht_n24_8_c256.npz`<br>`taltasks_rq2_inst_n24_8_c256.npz` | cached reference prices and vegas of the training and validation tasks (`tal_fit.py`; deterministic) |
| `tal_design_htsol.npy`<br>`tal_ood_htsol.npy`<br>`tal_rq2_htsol.npy` | **final task-aligned lift** per (H,T) and m (`merge_reval.py`): w, x, validation loss, chosen candidate, validation loss of every candidate |
| `tal_ood_inst_fromHT.npy`<br>`tal_rq2_inst_fromHT.npy` | per-instance oracle started from the final lift (`tal_fit.py --mode inst`), diagnostic only |
| `tal_ood_htfinal.npy`<br>`tal_rq2_htfinal.npy` | earlier final lift (validation merge of the fits of step 2, `tal_merge.py`); used with `QF_SOL_START=0` |
| `tal_merge_ood.log`<br>`tal_merge_rq2.log` | which fit of step 2 validation chose for the earlier final lift |
| `tal_ood_inst.log`<br>`tal_ood_inst.npy`<br>`tal_rq2_inst.log`<br>`tal_rq2_inst.npy`<br>`tal_rq2_inst_hiN.log`<br>`tal_rq2_inst_hiN.npy`<br>`tal_rq2_inst_hiN6.log`<br>`tal_rq2_inst_hiN6.npy`<br>`tal_rq2_inst_signed_hiN.log`<br>`tal_rq2_inst_signed_hiN.npy` | per-instance oracle fits of step 2 (`tal_fit.py --mode inst`), diagnostic only |
| `tal_design_ht_multi.log`<br>`tal_design_ht_multi.npy`<br>`tal_ood_ht.log`<br>`tal_ood_ht.npy`<br>`tal_ood_ht_signed.log`<br>`tal_ood_ht_signed.npy`<br>`tal_rq2_ht.log`<br>`tal_rq2_ht.npy`<br>`tal_rq2_ht_cont.log`<br>`tal_rq2_ht_cont.npy`<br>`tal_rq2_ht_cont6.log`<br>`tal_rq2_ht_cont6.npy`<br>`tal_rq2_ht_signed.log`<br>`tal_rq2_ht_signed.npy`<br>`tal_rq2_ht_signed46.log`<br>`tal_rq2_ht_signed46.npy` | task-aligned fits of step 2 (`tal_fit.py --mode ht`): kernel-rule / continuation starts, signed variant from BL2; candidates of the validation merge |
| `eval_ood_final.csv`<br>`eval_ood_final.log`<br>`eval_ood_final.npy`<br>`eval_rq2_final.csv`<br>`eval_rq2_final.log`<br>`eval_rq2_final.npy` | test-strike evaluation of the kernel rules and of the fits of step 2: per-configuration worst-strike errors (npy), summary with CIs, win rates, Wilcoxon/Holm (csv) |
| `eval_rq2_solT.csv`<br>`eval_rq2_solT.npy` | test-strike evaluation of the amortised lift and of the naive table (Table 5) |
| `eval_ood_sol.csv`<br>`eval_ood_sol.npy`<br>`eval_rq2_sol.csv`<br>`eval_rq2_sol.npy` | test-strike evaluation of the final lift and of the per-instance oracle (Tables 2, 4) |
| `eval_rq2_tableD.csv`<br>`eval_rq2_tableD.log`<br>`eval_rq2_tableD.npy` | evaluation of the earlier amortised lift |
| `net_rq2_tableS.npy` | amortised lift (corrD scheme) at the 150 main configurations, from `tal_design_htsol.npy` (`amortize.py`) |
| `net_rq2_tableS-naive.npy` | naive amortised lift (bilinear in log w, log x) from `tal_design_htsol.npy` |
| `net_rq2_table-naive.npy`<br>`net_rq2_tableD.npy` | earlier amortised lifts (from `tal_design_ht_multi.npy`) |
| `cost_acc_rq2_sol.npy`<br>`cost_frontier_rq2_sol.csv`<br>`cost_gpu.log`<br>`cost_lookup.npy`<br>`cost_time.log`<br>`cost_time_cpu.csv`<br>`cost_time_gpu.csv`<br>`cost_time_to_accuracy_rq2_sol.csv` | cost benchmark (`cost_bench.py`): accuracy of every (method, m, N) setting, CPU / GPU timings, accuracy-cost frontier, time to accuracy (Table 7) |

## studies/

| files | content |
|---|---|
| `e3_sens_fix.log`<br>`e3_sens_grid.log`<br>`e3_sens_rq2.npz` | first-order data of the main family: sensitivities B (81 rates) and y at the dense sinc base, solver steps per configuration (`e3_sens_grid.py`, `e3_sens_fix.py`) |
| `e3_sol.log` | log of the sensitivity-optimal lifts of the main family |
| `e3_SOL_signed.npy`<br>`e3_SOLpos.npy` | sensitivity-optimal lifts of the main family, positive and signed weights (`e3_sol.py`) |
| `tal_rq2_ht_fromSOL.log`<br>`tal_rq2_ht_fromSOL.npy` | task-aligned fit of the main family started from the positive sensitivity-optimal lift |
| `e3_eval.csv`<br>`e3_eval.log`<br>`e3_eval.npy` | kernel-optimal vs sensitivity-optimal vs task-aligned lifts (`e3_eval.py`, `tab:sol`) |
| `tal_design_ht_signed.log`<br>`tal_design_ht_signed.npy` | signed task-aligned fits on the design grid (BL2 start), used by the arbitrage study |
| `e4_rules.log`<br>`e4_rules.npy` | BL2 rules of the out-of-distribution configurations (`e4_ood.py --stage rules`) |
| `e4_ref.log`<br>`e4_ref.npz` | certified references of the out-of-distribution configurations (`e4_ood.py --stage ref`) |

## sol/

| files | content |
|---|---|
| `sens_design.log`<br>`sens_design.npz`<br>`sens_ood.log`<br>`sens_ood.npz` | first-order data of the stress family and of the design grid (`sens_grid.py`) |
| `sol_design.log`<br>`sol_design.npy`<br>`sol_ood.log`<br>`sol_ood.npy` | sensitivity-optimal lifts (`sol.py`) |
| `tal_design_ht_fromSOL.log`<br>`tal_design_ht_fromSOL.npy`<br>`tal_ood_ht_fromSOL.log`<br>`tal_ood_ht_fromSOL.npy` | task-aligned fits started from the sensitivity-optimal lift |
| `merge_design.log`<br>`merge_ood.log`<br>`merge_rq2.log` | which candidate validation chose per m, and the median validation losses (`merge_reval.py`) |
| `tal_ood_inst_fromHT.log`<br>`tal_rq2_inst_fromHT.log` | log of the per-instance oracle |
| `eval_ood_sol.log`<br>`eval_rq2_sol.log`<br>`eval_rq2_solT.log` | logs of the test-strike evaluations |
| `amortize.log` | log of the amortised lift |
| `e2_directions.csv`<br>`e2_first_order.log`<br>`e2_lifts.csv`<br>`e2_spectrum.csv` | first-order expansion of the task loss along operator eigenfunctions and random directions, and for the actual lifts (`e2_first_order.py`; `tab:firstorder`, `tab:firstorder-lifts`) |
| `e4_eval.csv`<br>`e4_eval.log`<br>`e4_eval.npy`<br>`e4_stress.csv` | out-of-distribution evaluation of the amortised and final lifts (`e4_ood.py --stage eval`; `tab:ood`, `tab:ood-full`) |
| `e5_arbitrage.csv`<br>`e5_arbitrage.log`<br>`e5_arbitrage.npy` | static-arbitrage and moment checks of maturity-dependent lifts (`e5_arbitrage.py`, `tab:arbitrage`) |
| `kernel_admissibility.log` | Abi Jaber-Larsson-Pulido admissibility of the final lifts (`admissibility.py`; the SPX lines need the licensed panel) |
| `cost_sol.log` | log of the cost benchmark with the final lifts (accuracy stage and summary) |
