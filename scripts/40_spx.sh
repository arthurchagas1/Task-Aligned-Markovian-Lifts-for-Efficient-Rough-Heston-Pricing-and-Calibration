#!/usr/bin/env bash
# SPX study (RQ4). Needs the licensed OPRA panel in data/spx/ or in $SPX_DATA (see
# DATA_AVAILABILITY.md and data/spx/SCHEMA.md); nothing derived from it is shipped.
# Recalibration and H profile (a), kernel rules, certified references, market lifts,
# state efficiency (b, c), calibration through the lift (d) and the H-conditional prior
# diagnostic. GPU for references / TAL / evaluation; CPU (WORKERS processes) for
# calibration and rules.
source "$(dirname "$0")/env.sh"
SPX_DIR="${SPX_DATA:-$ROOT/data/spx}"
if [ ! -f "$SPX_DIR/SPX_callOptions.csv" ] || [ ! -f "$SPX_DIR/SPX_putOptions.csv" ]; then
  echo "SPX panel not found in $SPX_DIR (see DATA_AVAILABILITY.md); skipping the SPX study." >&2
  exit 1
fi
run "$OUTDIR/core/spx_calibrate_paperbounds.log" experiments/core/spx_calibrate_paperbounds.py --workers "$WORKERS"   # warm start
run "$OUTDIR/core/spx_calibrate.log"   experiments/core/spx_calibrate.py --workers "$WORKERS"     # (a) widened bounds + H profile
rm -f "$OUTDIR/core/spx_smiles.npz"     # smile cache, rebuilt from the new calibration
run "$OUTDIR/core/spx_rules.log"       experiments/core/spx_rules.py --workers "$WORKERS"           # BL2 / BL2+ / geometric per smile
run "$OUTDIR/core/spx_ref.log"         experiments/core/spx_eval.py --stage ref                     # certified reference at the real strikes
run "$OUTDIR/core/build_rules_mkt.log" experiments/core/build_rules.py --bench mkt_design --no_paper --workers "$WORKERS"
MK="--bench mkt_design --mode ht --grade 2 --N 1000 --N_m 4:2000 --price_floor 1e-7"
run "$OUTDIR/core/tal_mkt_design_ht.log"        experiments/core/tal_fit.py $MK --m 1,2,3,4 --cont
run "$OUTDIR/core/tal_mkt_design_ht_signed.log" experiments/core/tal_fit.py $MK --m 3,4 --signed --inits BL2 --tag _signed
run "$OUTDIR/core/tal_merge_mkt_design.log"     experiments/core/tal_merge.py --bench mkt_design --files tal_mkt_design_ht.npy,tal_mkt_design_ht_signed.npy
run "$OUTDIR/core/spx_eval.log"                 experiments/core/spx_eval.py --stage eval --tal tal_mkt_design_htfinal.npy   # (b)
run "$OUTDIR/core/spx_rq4_summary.log"          experiments/core/spx_rq4_summary.py                                         # (b, c)
run "$OUTDIR/core/spx_amortized.log"            experiments/core/spx_amortized.py --m 4 --workers "$WORKERS" --tal tal_mkt_design_htfinal.npy   # (d)
# diagnostic: H-conditional empirical prior (positive variant only)
run "$OUTDIR/core/tal_mkt_design_ht_condH.log" experiments/core/tal_fit.py $MK --m 1,2,3,4 --cont --prior_knn 48 --tag _condH
run "$OUTDIR/core/spx_eval_condH_pos.log"      experiments/core/spx_eval.py --stage eval --tal tal_mkt_design_ht_condH.npy --suffix _condH_pos
run "$OUTDIR/core/spx_rq4_summary_condH.log"   experiments/core/spx_rq4_summary.py --eval eval_spx_condH_pos.npy --out eval_spx_condH_pos_rq4.csv
stamp "SPX done"
