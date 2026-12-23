#!/usr/bin/env bash
# Synthetic study, step 3: test-strike evaluation of every lift (RQ1-RQ3) and the rank
# diagnostic (Table rank). GPU recommended (~1 h); the rank part runs on CPU.
source "$(dirname "$0")/env.sh"
run "$OUTDIR/core/eval_rq2_final.log" experiments/core/evaluate.py --bench rq2 --tag _final --only 'TAL-inst,TAL-ht_signed,TAL-ht,TAL-htfinal,L2-opt(paper),OL2+,BL2+,L1-opt(paper),geometric(paper),TAL-ht_cont,TAL-inst_signed_hiN,TAL-inst_hiN,TAL-ht_signed46,TAL-ht_cont6,TAL-inst_hiN6'
run "$OUTDIR/core/eval_ood_final.log" experiments/core/evaluate.py --bench ood --tag _final --only 'TAL-ht,TAL-htfinal,TAL-inst,BL2+,OL2+,L2-opt(paper),L1-opt(paper),geometric(paper),TAL-ht_signed'
run "$OUTDIR/core/sensitivity_rank_reduced.log" experiments/core/sensitivity_rank.py --N 800 --cos 160 --L 10 --n 16 --nx 48 --tag _reduced
run "$OUTDIR/core/rank_null_reduced.log"        experiments/core/rank_null.py --tag _reduced
# convergence check of the rank at full settings (3 of the 9 (H,T) points)
i=1; for g in 0.05:0.1 0.15:0.5 0.25:2.0; do
  run "$OUTDIR/core/sensitivity_rank_full$i.log" experiments/core/sensitivity_rank.py --grid $g --tag _full$i
  run "$OUTDIR/core/rank_null_full$i.log"        experiments/core/rank_null.py --tag _full$i
  i=$((i + 1)); done
stamp "step 3 done"
