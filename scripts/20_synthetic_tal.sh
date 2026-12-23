#!/usr/bin/env bash
# Synthetic study, step 2: task-aligned lifts (Sec. 4.3) - GPU.
# Each call is one training run; the final lift per (H,T) is chosen by VALIDATION loss
# among the runs with the most accurate training solver (tal_merge.py).
# Approximate times on one RTX 5090 (shared): rq2 ~6 h, ood ~3 h, design ~1.5 h.
source "$(dirname "$0")/env.sh"
RQ="--bench rq2"
# main family: positive and signed, m = 1-3 (solver N=1000)
run "$OUTDIR/core/tal_rq2_ht.log"          experiments/core/tal_fit.py $RQ --mode ht --N 1000 --chunk 50 --m 1,2,3
run "$OUTDIR/core/tal_rq2_ht_signed.log"   experiments/core/tal_fit.py $RQ --mode ht --N 1000 --chunk 50 --m 1,2,3 --signed --inits BL2 --tag _signed
# main family: graded solver for m = 3, 4, 6 (continuation start), positive and signed
run "$OUTDIR/core/tal_rq2_ht_cont.log"     experiments/core/tal_fit.py $RQ --grade 2 --mode ht --N 2000 --m 3,4 --cont --tag _cont
run "$OUTDIR/core/tal_rq2_ht_cont6.log"    experiments/core/tal_fit.py $RQ --grade 2 --mode ht --N 3000 --m 6 --inits BL2+ --cont --cont_from tal_rq2_ht_cont.npy:4 --tag _cont6
run "$OUTDIR/core/tal_rq2_ht_signed46.log" experiments/core/tal_fit.py $RQ --grade 2 --mode ht --N 2000 --N_m 6:3000 --m 4,6 --signed --inits BL2 --tag _signed46
# per-instance oracle (diagnostic only)
run "$OUTDIR/core/tal_rq2_inst.log"            experiments/core/tal_fit.py $RQ --mode inst --N 1000 --chunk 150
run "$OUTDIR/core/tal_rq2_inst_hiN.log"        experiments/core/tal_fit.py $RQ --grade 2 --mode inst --N 2000 --m 4 --tag _hiN
run "$OUTDIR/core/tal_rq2_inst_hiN6.log"       experiments/core/tal_fit.py $RQ --grade 2 --mode inst --N 3000 --m 6 --tag _hiN6
run "$OUTDIR/core/tal_rq2_inst_signed_hiN.log" experiments/core/tal_fit.py $RQ --grade 2 --mode inst --N 2000 --N_m 6:3000 --m 4,6 --signed --inits BL2 --tag _signed_hiN
# stress family (COS 512 / L 16 task references, price floor 1e-7)
OODA="--bench ood --cos 512 --L 16 --price_floor 1e-7 --N 1000 --grade 2 --N_m 4:2000,6:2000 --chunk 25"
run "$OUTDIR/core/tal_ood_ht.log"        experiments/core/tal_fit.py $OODA --mode ht --cont
run "$OUTDIR/core/tal_ood_inst.log"      experiments/core/tal_fit.py $OODA --mode inst
run "$OUTDIR/core/tal_ood_ht_signed.log" experiments/core/tal_fit.py $OODA --mode ht --signed --inits BL2 --m 4,6 --tag _signed
# validation-selected final lifts
run "$OUTDIR/core/tal_merge_rq2.log" experiments/core/tal_merge.py --bench rq2
run "$OUTDIR/core/tal_merge_ood.log" experiments/core/tal_merge.py --bench ood
# amortisation design grid (11 x 13 over (H, log T)) and amortised lifts on the main family
run "$OUTDIR/core/tal_design_ht_multi.log" experiments/core/tal_fit.py --bench design --grade 2 --mode ht --N 1000 --N_m 4:2000 --m 1,2,3,4 --cont --tag _multi
run "$OUTDIR/core/amortize_rq2.log"       experiments/core/amortize_table.py --bench rq2 --tal tal_design_ht_multi.npy --scheme corrD --name tableD
run "$OUTDIR/core/amortize_rq2_naive.log" experiments/core/amortize_table.py --bench rq2 --tal tal_design_ht_multi.npy --scheme naive --name table-naive
stamp "step 2 done"
