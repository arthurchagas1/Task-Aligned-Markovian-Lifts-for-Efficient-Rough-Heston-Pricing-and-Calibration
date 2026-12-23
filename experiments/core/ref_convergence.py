"""Reference-accuracy study + certified reference for the benchmark configs.

For each config we compute OTM implied vols on the TEST strikes with
  (A) fractional Adams, N in {1,2,4,8} x default, COS (160,L=10) and (256,L=12)
  (B) dense sinc-quadrature lift (~130 nodes, kernel rel-L2 ~1e-7), ETD-RK2 on a
      graded grid (g=2), N in {800,1600,3200,6400}, COS (256,L=12)
Outputs per-config IVs for every level; the certified reference is Adams at the
finest level (COS 256/12), with uncertainty = max(|Adams 8x - 4x|, |Adams - sinc|).
"""
import argparse, time
import numpy as np, torch
from common import OUT, TEST_K, benchmark
import gpu_pricer as G, kernel_rules as KR

ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="rq2"); ap.add_argument("--chunk", type=int, default=25)
args = ap.parse_args()
dev = G.default_device(); print("device", dev, flush=True)
P, T = benchmark(args.bench); C = len(T)
Kt = np.tile(TEST_K, (C, 1))
res = {}

def run_frac(cos_N, L, mult):
    iv = np.full((C, len(TEST_K)), np.nan); Ns = np.zeros(C, int)
    for s in range(0, C, args.chunk):
        sl = slice(s, min(C, s + args.chunk))
        Pt = G.as_t(P[sl], dev); Tt = G.as_t(T[sl], dev)
        N = int(G.default_N(Pt, Tt, cos_N, L).max().item()) * mult
        pr = G.price_batch(P[sl], T[sl], Kt[sl], mode="frac", N=N, cos_N=cos_N, L=L, device=dev).cpu().numpy()
        iv[sl] = G.otm_iv(pr, Kt[sl], T[sl]); Ns[sl] = N
    return iv, Ns

def run_sinc(N, grade, cos_N=256, L=12.0):
    iv = np.full((C, len(TEST_K)), np.nan)
    for s in range(0, C, args.chunk):
        sl = range(s, min(C, s + args.chunk))
        rules = [KR.sinc_rule(P[c, 0], T[c]) for c in sl]
        n = max(len(r[0]) for r in rules)
        W = np.zeros((len(rules), n)); X = np.ones((len(rules), n))
        for i, (w, x) in enumerate(rules):
            W[i, :len(w)] = w; X[i, :len(x)] = x
        sl = slice(s, min(C, s + args.chunk))
        pr = G.price_batch(P[sl], T[sl], Kt[sl], mode="lift", w=W, x=X, N=N, cos_N=cos_N, L=L,
                           grade=grade, device=dev).cpu().numpy()
        iv[sl] = G.otm_iv(pr, Kt[sl], T[sl])
    return iv

t0 = time.time()
for cos_N, L in [(160, 10.0), (256, 12.0)]:
    for mult in (1, 2, 4, 8):
        iv, Ns = run_frac(cos_N, L, mult)
        res[f"frac_c{cos_N}_x{mult}"] = iv; res[f"Nfrac_c{cos_N}_x{mult}"] = Ns
        print(f"frac cos{cos_N} x{mult} done ({time.time()-t0:.0f}s)", flush=True)
for N in (800, 1600, 3200, 6400):
    res[f"sinc_g2_N{N}"] = run_sinc(N, 2.0)
    print(f"sinc N{N} done ({time.time()-t0:.0f}s)", flush=True)
np.savez(OUT / f"ref_convergence_{args.bench}.npz", P=P, T=T, K=TEST_K, **res)

bp = lambda a, b: 1e4 * np.nanmax(np.abs(a - b), 1)
def q(v): v = v[np.isfinite(v)]; return f"med {np.median(v):.4f} q90 {np.percentile(v,90):.4f} max {v.max():.4f}"
print("Adams self-convergence (cos256/12): x1-x8", q(bp(res["frac_c256_x1"], res["frac_c256_x8"])),
      "| x4-x8", q(bp(res["frac_c256_x4"], res["frac_c256_x8"])))
print("COS effect at x8: c160 vs c256", q(bp(res["frac_c160_x8"], res["frac_c256_x8"])))
print("default ref (c160 x1) vs best Adams", q(bp(res["frac_c160_x1"], res["frac_c256_x8"])))
print("sinc self-convergence 3200-6400", q(bp(res["sinc_g2_N3200"], res["sinc_g2_N6400"])))
print("Adams x8 vs sinc N6400 (independent)", q(bp(res["frac_c256_x8"], res["sinc_g2_N6400"])))
