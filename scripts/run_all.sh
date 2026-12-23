#!/usr/bin/env bash
# Full re-run of the paper (several GPU-days on one RTX 5090 plus CPU time; see README).
# Every stage overwrites the corresponding files in results/. Then all tables are regenerated
# and compared with reference/.
source "$(dirname "$0")/env.sh"
bash scripts/00_fetch_bl2.sh
bash scripts/10_synthetic_rules_reference.sh
bash scripts/20_synthetic_tal.sh
bash scripts/30_synthetic_eval.sh
bash scripts/35_sol.sh
bash scripts/45_studies.sh
if [ -f "${SPX_DATA:-data/spx}/SPX_callOptions.csv" ]; then bash scripts/40_spx.sh && bash scripts/40_spx_sol.sh
else echo "SPX panel not available: skipping the SPX study; see DATA_AVAILABILITY.md"; fi
$PY tools/paper_tables.py --check
