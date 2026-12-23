"""Certified reference on the TEST strikes with a wide/fine Fourier grid.

Two independent engines at COS(512, L=16):
  (A) fractional Adams, N = 1x and 2x the stability heuristic,
  (B) dense sinc-quadrature lift, ETD-RK2 graded grid, N = 3200 and 6400.
Reference = Adams 2x. Per-strike uncertainty = max(|A2x - A1x|, |A2x - B6400|).
Strike mask: OTM reference price >= PRICE_FLOOR (otherwise the implied vol is
numerically ill-posed; e.g. far OTM calls at short T with rho ~ -1).
"""
import argparse, time
import numpy as np
from common import OUT, TEST_K, benchmark
import gpu_pricer as G, kernel_rules as KR

PRICE_FLOOR = 1e-7
ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="rq2")
ap.add_argument("--chunk", type=int, default=10); ap.add_argument("--cos", type=int, default=512)
ap.add_argument("--L", type=float, default=16.0)
a = ap.parse_args()
dev = G.default_device(); print("device", dev, flush=True)
P, T = benchmark(a.bench); C = len(T); Kt = np.tile(TEST_K, (C, 1))
t0 = time.time()


def frac(mult):
    pr = np.full((C, len(TEST_K)), np.nan)
    for s in range(0, C, a.chunk):
        sl = slice(s, min(C, s + a.chunk))
        N = int(G.default_N(G.as_t(P[sl], dev), G.as_t(T[sl], dev), a.cos, a.L).max().item()) * mult
        pr[sl] = G.price_batch(P[sl], T[sl], Kt[sl], mode="frac", N=N, cos_N=a.cos, L=a.L, device=dev).cpu().numpy()
    return pr


def sinc(N):
    pr = np.full((C, len(TEST_K)), np.nan)
    for s in range(0, C, 25):
        rr = [KR.sinc_rule(P[c, 0], T[c]) for c in range(s, min(C, s + 25))]
        W = np.array([r[0] for r in rr]); X = np.array([r[1] for r in rr])
        sl = slice(s, min(C, s + 25))
        pr[sl] = G.price_batch(P[sl], T[sl], Kt[sl], mode="lift", w=W, x=X, N=N, grade=2.0,
                               cos_N=a.cos, L=a.L, device=dev).cpu().numpy()
    return pr


res = {}
for mult in (1, 2):
    res[f"frac_x{mult}"] = frac(mult); print(f"frac x{mult} ({time.time()-t0:.0f}s)", flush=True)
for N in (3200, 6400):
    res[f"sinc_N{N}"] = sinc(N); print(f"sinc N{N} ({time.time()-t0:.0f}s)", flush=True)
iv = {k: G.otm_iv(v, Kt, np.asarray(T)) for k, v in res.items()}
ref_price = res["frac_x2"]; ref_iv = iv["frac_x2"]
mask = (ref_price >= PRICE_FLOOR) & np.isfinite(ref_iv)
u_strike = 1e4 * np.maximum(np.abs(ref_iv - iv["frac_x1"]), np.abs(ref_iv - iv["sinc_N6400"]))
u = np.nanmax(np.where(mask, u_strike, np.nan), 1)
np.savez(OUT / f"ref_certified_{a.bench}.npz", P=P, T=T, K=TEST_K, ref_iv=ref_iv, ref_price=ref_price,
         mask=mask, u=u, u_strike=u_strike, cos=a.cos, L=a.L, **{f"iv_{k}": v for k, v in iv.items()})
q = lambda v: f"med {np.nanmedian(v):.4f} q90 {np.nanpercentile(v,90):.4f} max {np.nanmax(v):.4f}"
print(f"masked strikes: {100*(1-mask.mean()):.1f}% (price < {PRICE_FLOOR:g})")
print("uncertainty u (bps, valid strikes):", q(u))
old = np.load(OUT / f"ref_convergence_{a.bench}.npz")
d_old = 1e4 * np.nanmax(np.where(mask, np.abs(old["frac_c160_x1"] - ref_iv), np.nan), 1)
print("coarse default reference (COS160/L10, 1x) vs certified, valid strikes:", q(d_old))
