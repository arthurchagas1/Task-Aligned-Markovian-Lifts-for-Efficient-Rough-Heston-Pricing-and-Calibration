"""Kernel rules for every recalibrated SPX smile (CPU, parallel): BL2 (authors' rule,
robust fallback near H=1/2, flagged), BL2+ (BL2 nodes, NNLS weights), and the earlier
tuned geometric quadrature. Output rules_spx.npy: {smile index: {m: {...}}}."""
import argparse, os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from common import OUT, spx_smiles
import kernel_rules as KR

M_SPX = [1, 2, 3, 4]


def one(args):
    import kernels as K
    i, H, T = args
    out = {}
    for m in M_SPX:
        w, x, flag = KR.bb_rule_info(H, m, T, "BL2")
        wp, _ = KR.opt_weights(H, T, x, positive=True)
        out[m] = {"BL2": (w, x), "BL2+": (wp, x), "flag": flag, "geometric(paper)": K.quadrature_soe(H, m, T=T)}
    return i, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    S = spx_smiles(); n = len(S["T"])
    print(f"{n} smiles", flush=True)
    R = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (i, out) in enumerate(ex.map(one, [(i, S["P"][i, 0], S["T"][i]) for i in range(n)], chunksize=4)):
            R[i] = out
            if k % 500 == 499:
                print(f"  {k+1}/{n}", flush=True)
    np.save(OUT / "rules_spx.npy", R, allow_pickle=True)
    for m in M_SPX:
        fl = np.array([R[i][m]["flag"] for i in range(n)])
        print(f"m={m}: BL2 fallback H-d {np.mean(fl=='H-d'):.3f}, m-1 {np.mean(fl=='m-1'):.3f}", flush=True)
