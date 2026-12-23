#!/usr/bin/env bash
# Synthetic study, step 1: kernel rules and certified references (Sec. 4.2, 5.1).
#   rules_{rq2,ood,design}.npy: BL2 (authors' code), BL2+, L2+, L2-opt, L1-opt, geometric
#   ref_certified_{rq2,ood}.npz: fractional Adams COS(512, L=16) at 1x/2x + sinc cross-check
# CPU for the rules (needs scripts/00_fetch_bl2.sh), GPU recommended for the references.
source "$(dirname "$0")/env.sh"
run "$OUTDIR/core/build_rules_rq2.log"    experiments/core/build_rules.py --bench rq2 --workers "$WORKERS"
run "$OUTDIR/core/build_rules_ood.log"    experiments/core/build_rules.py --bench ood --workers "$WORKERS"
run "$OUTDIR/core/build_rules_design.log" experiments/core/build_rules.py --bench design --no_paper --workers "$WORKERS"
run "$OUTDIR/core/certify_rq2.log"        experiments/core/certify_ref.py --bench rq2
run "$OUTDIR/core/certify_ood.log"        experiments/core/certify_ref.py --bench ood
run "$OUTDIR/core/ref_convergence_rq2.log" experiments/core/ref_convergence.py --bench rq2
run "$OUTDIR/core/ref_convergence_ood.log" experiments/core/ref_convergence.py --bench ood
stamp "step 1 done"
