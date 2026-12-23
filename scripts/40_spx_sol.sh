#!/usr/bin/env bash
# SPX study, part 2 (after scripts/40_spx.sh): the market lift started from the sensitivity-optimal
# lift, state efficiency with it (RQ4, Table 6), the BL2 tables and the end-to-end calibration
# study (Sec. 5.4), and the admissibility of the market rules (Sec. 5.5).
# Needs the licensed panel; nothing it writes may be redistributed (.gitignore blocks it).
source "$(dirname "$0")/env.sh"
SPX_DIR="${SPX_DATA:-$ROOT/data/spx}"
if [ ! -f "$SPX_DIR/SPX_callOptions.csv" ] || [ ! -f "$OUTDIR/core/spx_calib_wide.npy" ]; then
  echo "run scripts/40_spx.sh on the licensed panel first (see DATA_AVAILABILITY.md)" >&2; exit 1
fi
C="$OUTDIR/core"; S="$OUTDIR/studies"; L="$OUTDIR/sol"
MK="--bench mkt_design --grade 2 --N 1000 --N_m 4:2000 --price_floor 1e-7"
# market lift: sensitivity grid, sensitivity-optimal lift, fit from it, validation merge
run "$L/sens_mkt_design.log" experiments/sol/sens_grid.py --bench mkt_design
run "$L/sol_mkt_design.log"  experiments/sol/sol.py --bench mkt_design --workers "$WORKERS"
run "$L/tal_mkt_design_ht_fromSOL.log" experiments/core/tal_fit.py $MK --mode ht --m 1,2,3,4 --inits "" \
    --init_file "$L/sol_mkt_design.npy" --tag _fromSOL --out_dir "$L"
run "$L/merge_mkt_design.log" experiments/sol/merge_reval.py --bench mkt_design \
    --cands tal_mkt_design_ht.npy,tal_mkt_design_ht_signed.npy,"$L/tal_mkt_design_ht_fromSOL.npy"
# state efficiency on every SPX smile (Table 6)
run "$L/spx_eval_sol.log" experiments/core/spx_eval.py --stage eval --tal tal_mkt_design_htsol.npy --suffix _sol
run "$L/spx_rq4_summary_sol.log" experiments/core/spx_rq4_summary.py --eval eval_spx_sol.npy --out eval_spx_rq4_sol.csv
# calibration study, arms with the earlier market lift (BL2 arms, recomputed BL2): results/studies
( export QF_SOL_START=0
  run "$S/e1_calib_synthetic.log" experiments/studies/e1_calibrate.py --workers "$WORKERS" --synthetic
  D=$($PY -c "
import sys; sys.path.insert(0, 'experiments/studies')
from studies_common import OUT
import numpy as np
C = np.load(OUT / 'spx_calib_wide.npy', allow_pickle=True).item(); ds = [d for d in sorted(C) if C[d]['mu'][0] < 0.40]
idx = np.linspace(0, len(ds) - 1, 16).round().astype(int); print(','.join(ds[i] for i in idx))")
  export BB_TIMEOUT=5
  run "$S/e1_calib_direct2.log" experiments/studies/e1_calibrate.py --workers 16 --dates "$D" \
      --engines exact,BL2T4,BL2D4,TAL4 --tag _direct2 )
# calibration study with the final market lift: results/sol
run "$L/e1_table_check.log" experiments/studies/e1_table_check.py
run "$L/e1_calib.log" experiments/studies/e1_calibrate.py --workers "$WORKERS" --exact_every 3
run "$L/e1_calib_synthetic.log" experiments/studies/e1_calibrate.py --workers "$WORKERS" --synthetic --engines TAL2,TAL3,TAL4
run "$L/e1_summary.log" experiments/studies/e1_summary.py
run "$L/admissibility.out" experiments/sol/admissibility.py
stamp "SPX part 2 done"
