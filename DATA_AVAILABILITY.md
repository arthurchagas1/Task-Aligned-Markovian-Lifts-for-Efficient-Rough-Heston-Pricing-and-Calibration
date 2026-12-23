# Data availability

## Synthetic experiments
Fully self-contained. Every configuration is generated from fixed seeds in
`experiments/core/common.py`, and every reference price is computed by the code in `src/`.
All their outputs are in `results/`.

## SPX experiments (RQ4, calibration study, admissibility of the market rules)
The market study uses the OPRA end-of-day SPX option panel (April 2013 - November 2025),
obtained under a licence that does not permit redistribution. **Neither the panel nor
anything derived from it is included in this repository**: no option prices, implied
volatilities, strikes, calibrated parameters, per-week errors, lifts fitted on the market
prior, sensitivity grids of the market design, or calibration results. The aggregate numbers
printed in the paper are in `reference/` (`main_tables.tex`, `extra_tables.tex`,
`numbers.json`).

The code of the study is complete. To run it, place the licensed files in `data/spx/`
(or point `SPX_DATA` at their folder), with the columns described in
`data/spx/SCHEMA.md`, and run `scripts/40_spx.sh` and then `scripts/40_spx_sol.sh`. They
write every SPX output to `results/`, and `.gitignore` keeps those outputs out of version
control. Then `python tools/paper_tables.py --check` also regenerates and checks the SPX
tables (Table 6 and the calibration tables).
