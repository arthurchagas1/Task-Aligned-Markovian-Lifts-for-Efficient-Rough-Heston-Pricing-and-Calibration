#!/usr/bin/env bash
# Synthetic study, step 4: sensitivity-optimal lifts (Sec. 2.4, Appendix B.2) and the final
# task-aligned lifts started from them (Sec. 2.3) for the main, stress and design families.
# For every (H,T) and m, validation chooses among the fits started from the sensitivity-optimal
# lift and the fits of step 2 (merge_reval.py, one common solver per m). Then: per-instance
# oracle, test evaluation (RQ1, RQ2) and the amortised lift of the main family (RQ3).
# GPU for the sensitivity grids, the fits and the evaluation; CPU (WORKERS processes) for the
# sensitivity-optimal lifts. Approximate times on one shared RTX 5090: sensitivity grid 4-6 h
# per family, fits 1-3 h per family.
source "$(dirname "$0")/env.sh"
C="$OUTDIR/core"; S="$OUTDIR/studies"; L="$OUTDIR/sol"
RQ2="--bench rq2 --grade 2 --N 1000 --N_m 3:2000,4:2000,6:3000"
OOD="--bench ood --cos 512 --L 16 --price_floor 1e-7 --N 1000 --grade 2 --N_m 4:2000,6:2000 --chunk 25"
DES="--bench design --grade 2 --N 1000 --N_m 4:2000"
# task reference prices of the training tasks (cached by step 2; rebuilt only if missing)
[ -s "$C/taltasks_rq2_ht_n24_8_c256.npz" ]    || run "$C/taltasks_rq2.log"    experiments/core/tal_fit.py $RQ2 --mode ht --prep_only
[ -s "$C/taltasks_ood_ht_n24_8_c512.npz" ]    || run "$C/taltasks_ood.log"    experiments/core/tal_fit.py $OOD --mode ht --prep_only
[ -s "$C/taltasks_design_ht_n24_8_c256.npz" ] || run "$C/taltasks_design.log" experiments/core/tal_fit.py $DES --mode ht --prep_only

# ---- main family (150 configurations)
run "$S/e3_sens_grid.log" experiments/studies/e3_sens_grid.py          # first-order data, N = 1600
rm -f "$S/e3_sens_rq2_N1600.npz"
run "$S/e3_sens_fix.log"  experiments/studies/e3_sens_fix.py           # N = 4800 where the base pricer is inaccurate
run "$S/e3_sol.log"       experiments/studies/e3_sol.py --workers "$WORKERS"
run "$S/tal_rq2_ht_fromSOL.log" experiments/core/tal_fit.py $RQ2 --mode ht --m 1,2,3,4,6 --inits "" \
    --init_file "$S/e3_SOLpos.npy" --tag _fromSOL --out_dir "$S"
run "$L/merge_rq2.log" experiments/sol/merge_reval.py --bench rq2 \
    --cands tal_rq2_ht.npy,tal_rq2_ht_signed.npy,tal_rq2_ht_cont.npy,tal_rq2_ht_cont6.npy,tal_rq2_ht_signed46.npy,"$S/tal_rq2_ht_fromSOL.npy"
run "$L/tal_rq2_inst_fromHT.log" experiments/core/tal_fit.py $RQ2 --mode inst --m 1,2,3,4,6 --signed --inits "" \
    --init_file "$C/tal_rq2_htsol.npy" --tag _fromHT
run "$L/eval_rq2_sol.log" experiments/core/evaluate.py --bench rq2 --only TAL-htsol,TAL-inst_fromHT --tag _sol

# ---- stress family (50 configurations)
run "$L/sens_ood.log" experiments/sol/sens_grid.py --bench ood
run "$L/sol_ood.log"  experiments/sol/sol.py --bench ood --workers "$WORKERS"
run "$L/tal_ood_ht_fromSOL.log" experiments/core/tal_fit.py $OOD --mode ht --m 1,2,3,4,6 --inits "" \
    --init_file "$L/sol_ood.npy" --tag _fromSOL --out_dir "$L"
run "$L/merge_ood.log" experiments/sol/merge_reval.py --bench ood --chunk 25 \
    --cands tal_ood_ht.npy,tal_ood_ht_signed.npy,"$L/tal_ood_ht_fromSOL.npy"
run "$L/tal_ood_inst_fromHT.log" experiments/core/tal_fit.py $OOD --mode inst --m 1,2,3,4,6 --signed --inits "" \
    --init_file "$C/tal_ood_htsol.npy" --tag _fromHT
run "$L/eval_ood_sol.log" experiments/core/evaluate.py --bench ood --only TAL-htsol,TAL-inst_fromHT --tag _sol

# ---- design grid (11 x 13 over (H, log T)) and the amortised lift of the main family
run "$L/sens_design.log" experiments/sol/sens_grid.py --bench design
run "$L/sol_design.log"  experiments/sol/sol.py --bench design --workers "$WORKERS"
run "$L/tal_design_ht_fromSOL.log" experiments/core/tal_fit.py $DES --mode ht --m 1,2,3,4 --inits "" \
    --init_file "$L/sol_design.npy" --tag _fromSOL --out_dir "$L"
run "$L/merge_design.log" experiments/sol/merge_reval.py --bench design \
    --cands tal_design_ht_multi.npy,"$L/tal_design_ht_fromSOL.npy"
run "$L/amortize.log" experiments/sol/amortize.py
run "$L/eval_rq2_solT.log" experiments/core/evaluate.py --bench rq2 --only NET-tableS,NET-tableS-naive --tag _solT
stamp "step 4 done"
