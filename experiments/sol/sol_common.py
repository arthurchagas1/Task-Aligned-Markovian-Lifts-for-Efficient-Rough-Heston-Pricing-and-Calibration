"""Shared settings for the third revision step (results/sol/): the task-aligned lift is now
started from the sensitivity-optimal lift (SOL) on every family, and the final lift of each
(H,T) is chosen by validation among all fitted candidates (old starts and the SOL start)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("experiments/studies", "experiments/core", "src"):
    sys.path.insert(0, str(ROOT / p))
import numpy as np  # noqa: E402
from common import OUT, benchmark, design_table  # noqa: E402
from studies_common import OUT2, jvp_sens, lift_prices  # noqa: E402

OUT3 = OUT.parent / "sol"
OUT3.mkdir(parents=True, exist_ok=True)

# training settings of each family (identical to the runs of the paper)
BENCH = {
    "rq2": dict(tasks="taltasks_rq2_ht_n24_8_c256.npz", cos=256, L=12.0, floor=0.0, ms=[1, 2, 3, 4, 6],
                tal="--bench rq2 --grade 2 --N 1000 --N_m 3:2000,4:2000,6:3000"),
    "ood": dict(tasks="taltasks_ood_ht_n24_8_c512.npz", cos=512, L=16.0, floor=1e-7, ms=[1, 2, 3, 4, 6],
                tal="--bench ood --cos 512 --L 16 --price_floor 1e-7 --N 1000 --grade 2 --N_m 4:2000,6:2000 --chunk 25"),
    "design": dict(tasks="taltasks_design_ht_n24_8_c256.npz", cos=256, L=12.0, floor=0.0, ms=[1, 2, 3, 4],
                   tal="--bench design --grade 2 --N 1000 --N_m 4:2000"),
    "mkt_design": dict(tasks="taltasks_mkt_design_ht_n24_8_c256.npz", cos=256, L=12.0, floor=1e-7, ms=[1, 2, 3, 4],
                       tal="--bench mkt_design --grade 2 --N 1000 --N_m 4:2000 --price_floor 1e-7"),
}


def task_data(bench):
    """training / validation tasks of the task-aligned fit, with the same masks as tal_fit.py:
    returns Ptr, Pva [C,n,6], prf, prv [C,n,k], vtr, vva (inf on masked task-strikes)."""
    s = BENCH[bench]
    z = np.load(OUT / s["tasks"])
    Ptr, Pva, prf, vtr, prv, vva = z["Ptr"], z["Pva"], z["prf"], z["vtr"], z["prv"], z["vva"]
    nf_tr, nf_va = ~np.isfinite(prf), ~np.isfinite(prv)
    prf = np.where(nf_tr, 0.0, prf); vtr = np.where(nf_tr, np.inf, vtr)
    prv = np.where(nf_va, 0.0, prv); vva = np.where(nf_va, np.inf, vva)
    if s["floor"] > 0:
        vtr = np.where(prf < s["floor"], np.inf, vtr); vva = np.where(prv < s["floor"], np.inf, vva)
    return Ptr, Pva, prf, prv, vtr, vva
