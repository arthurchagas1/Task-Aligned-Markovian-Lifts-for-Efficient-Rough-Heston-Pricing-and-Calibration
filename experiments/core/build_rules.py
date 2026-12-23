"""Kernel-level rules for every benchmark config and m (CPU, parallel):
BL2 (authors' code), BL2+ (BL2 nodes, NNLS weights), OL2+ (ours: exact L2 on [0,T],
positive weights, continuation in m), and the earlier free-node fits L2-opt / L1-opt (fit_soe) and tuned geometric quadrature.
Also records construction time per rule."""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from common import OUT, M_GRID, benchmark
import kernel_rules as KR

METHODS = ["BL2", "BL2+", "OL2+", "L2-opt(paper)", "L1-opt(paper)", "geometric(paper)"]


def one(args):
    import torch; torch.set_num_threads(1)
    import kernels as K
    c, H, T, light, no_paper = args
    out = {}
    prev = None
    for m in M_GRID:
        rec = {}
        t0 = time.time(); rec["BL2"] = KR.bb_rule(H, m, T, "BL2"); rec["t_BL2"] = time.time() - t0
        rec["BL2+"] = KR.bl2_plus(H, m, T)
        if light:
            out[m] = rec
            continue
        # OL2+: continuation from the previous m in the grid
        t0 = time.time()
        rec["OL2+"] = KR.ol2_rule(H, m, T, positive=True, prev=prev if (prev is not None and len(prev[1]) == m - 1) else None)
        rec["t_OL2+"] = time.time() - t0
        prev = rec["OL2+"]
        if no_paper:
            out[m] = rec
            continue
        t0 = time.time(); rec["L2-opt(paper)"] = K.fit_soe(H, m, T=T, norm=2, iters=1500, n_restarts=3, device="cpu")
        rec["t_L2-opt(paper)"] = time.time() - t0
        rec["L1-opt(paper)"] = K.fit_soe(H, m, T=T, norm=1, iters=1500, n_restarts=3, device="cpu")
        rec["geometric(paper)"] = K.quadrature_soe(H, m, T=T)
        out[m] = rec
    return c, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="rq2"); ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--light", action="store_true", help="only BL2 / BL2+ (for design grids)")
    ap.add_argument("--no_paper", action="store_true", help="BL2 / BL2+ / OL2+ only (skip L2-opt, L1-opt, geometric)")
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    P, T = benchmark(a.bench)
    jobs = [(c, P[c, 0], T[c], a.light, a.no_paper) for c in range(len(T))]
    R = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for c, out in ex.map(one, jobs, chunksize=1):
            R[c] = out
    np.save(OUT / f"rules_{a.bench}.npy", R, allow_pickle=True)
    print(f"rules for {len(R)} configs in {time.time()-t0:.0f}s -> rules_{a.bench}.npy")
    if a.light:
        raise SystemExit
    meths = [k for k in METHODS if k in R[0][M_GRID[0]]]
    for m in M_GRID:
        rl = {k: np.median([KR.rel_l2(P[c, 0], T[c], *R[c][m][k]) for c in R]) for k in meths}
        neg = np.mean([np.any(R[c][m]["BL2"][0] < 0) for c in R])
        tm = {k: np.median([R[c][m][f"t_{k}"] for c in R]) for k in ("BL2", "OL2+", "L2-opt(paper)") if f"t_{k}" in R[0][m]}
        print(f"m={m}: median rel-L2[0,T] " + " ".join(f"{k}={v:.4f}" for k, v in rl.items())
              + f" | BL2 neg-weight frac {neg:.2f} | time(s) " + " ".join(f"{k}={v:.3f}" for k, v in tm.items()))
