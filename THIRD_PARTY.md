# Third-party code

## BL2 reference rules (Bayer & Breneis)
The BL2 baseline (`european_rule`), OL2 and related rules are computed with the authors'
public implementation:

    https://github.com/SimonBreneis/approximations_to_fractional_stochastic_volterra_equations
    commit 985ef2b66ff75535965cf91361b56083819bef69 (2024-02-14)

That repository has no licence, so it is **not** redistributed here.
`scripts/00_fetch_bl2.sh` clones it into `external/bb_approximations/`; `BB_REPO`
points elsewhere. `src/kernel_rules.py` loads only `RoughKernel.py` and stubs the three
optional imports (`orthopy`, `quadpy`, `mlfr`), which the rules we call do not use.

The optimiser of that code can fail or not terminate as `H` approaches 1/2.
`kernel_rules.bb_rule_info` runs it under a timeout (`BB_TIMEOUT`). After a failure it
retries at `H - d` for d in {1e-3, 3e-3, 1e-2}, and then falls back to the rule with
`m - 1` states, padded with a zero-weight node. Every such case is flagged in the rule
files (`flag` = `ok` / `H-d` / `m-1`) and reported in the paper.

The BL2 rules of the synthetic study are **shipped** as numbers in `results/core/rules_*.npy`
(and `results/studies/e4_rules.npy` for the out-of-distribution study).
The code above is needed only to rebuild them.
