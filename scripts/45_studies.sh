#!/usr/bin/env bash
# Synthetic study, step 5: the additional studies of Section 5 and the cost benchmark (Appendix C).
#   E2 first-order expansion (Sec. 5.1)       E3 sensitivity-optimal vs task-aligned lifts (Sec. 5.2)
#   E4 out of distribution (Sec. 5.3)         E5 static arbitrage and admissibility (Sec. 5.5)
# GPU for E2, E4 (references, evaluation) and E5; CPU for the BL2 rules of E4 and the cost benchmark.
source "$(dirname "$0")/env.sh"
C="$OUTDIR/core"; S="$OUTDIR/studies"; L="$OUTDIR/sol"
# signed task-aligned lift on the design grid (BL2 start), used by E5
run "$S/tal_design_ht_signed.log" experiments/core/tal_fit.py --bench design --mode ht --grade 2 --N 1000 --N_m 4:2000 \
    --m 3,4 --signed --inits BL2 --tag _signed --out_dir "$S"
run "$L/e2_first_order.log" experiments/studies/e2_first_order.py
run "$S/e3_eval.log"        experiments/studies/e3_eval.py
run "$S/e4_rules.log" experiments/studies/e4_ood.py --stage rules --workers "$WORKERS"   # BL2 rules of the shifted configurations
run "$S/e4_ref.log"   experiments/studies/e4_ood.py --stage ref                          # certified references
run "$L/e4_eval.log"  experiments/studies/e4_ood.py --stage eval
run "$L/e5_arbitrage.log"   experiments/studies/e5_arbitrage.py
run "$L/admissibility.out"  experiments/sol/admissibility.py                             # -> kernel_admissibility.log
# cost: accuracy (CPU, parallel) -> single-thread CPU timing -> GPU throughput -> summary
( export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  run "$C/cost_acc_sol.log" experiments/core/cost_bench.py --stage acc --workers "$WORKERS"
  run "$C/cost_time.log"    experiments/core/cost_bench.py --stage time )
run "$C/cost_gpu.log"  experiments/core/cost_bench.py --stage gpu
run "$L/cost_sol.log"  experiments/core/cost_bench.py --stage summary
stamp "step 5 done"
