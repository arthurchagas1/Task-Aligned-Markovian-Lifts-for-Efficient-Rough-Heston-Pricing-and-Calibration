"""First-order data of the task-aligned problem (as e3_sens_grid.py + e3_sens_fix.py, for any family).

For every configuration / design cell c (its (H,T)) and the training tasks of the task-aligned
lift: B_c[r, l] = vega-scaled derivative of task-strike price r along e^{-x_l tau} (81 rates,
ln(x T) in [ln 1e-3, ln 1e7]) and y_c[r] = derivative along K_H, at the dense sinc base kernel,
exact forward-mode derivative of the lifted pricer (COS grid of the family). Solver steps:
N = 1600, or 4800 when H < 0.09 or when a base price misses the task reference by more than
0.05 bp; task-strikes that still miss it at N = 4800 are dropped. Masked task-strikes
(non-finite references, price floor) are dropped as in the fit."""
import argparse, time
import numpy as np
from sol_common import OUT3, BENCH, benchmark, task_data, jvp_sens, lift_prices
from common import FIT_K
import gpu_pricer as G, kernel_rules as KR

ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True)
ap.add_argument("--chunk", type=int, default=2000); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
s = BENCH[a.bench]; COS, LL, GR, TOL, NX = s["cos"], s["L"], 2.0, 0.05, 81
dev = G.default_device(); t0 = time.time()
P0, T0 = benchmark(a.bench); C = len(T0) if not a.limit else a.limit
Ptr, _, prf, _, vtr, _ = task_data(a.bench); n = Ptr.shape[1]
vega = np.clip(vtr, 1e-5, None)                         # inf on masked task-strikes -> zero sensitivity
u = np.linspace(np.log(1e-3), np.log(1e7), NX)


def base(cs):
    rr = [KR.sinc_rule(P0[c, 0], T0[c], h=0.5, xmin_T=1e-8, xmax_T=1e10) for c in cs]
    mb = max(len(r[0]) for r in rr); W = np.zeros((len(cs), mb)); X = np.ones((len(cs), mb))
    for i, (w, x) in enumerate(rr):
        W[i, :len(w)] = w; X[i, :len(x)] = x
    W, X = np.repeat(W, n, 0), np.repeat(X, n, 0)
    P = Ptr[cs].reshape(-1, 6); T = np.repeat(T0[cs], n); K = np.tile(FIT_K, (len(T), 1))
    return P, T, K, W, X


def check(cs, N):
    """vega-scaled base-price error (bp) against the task reference, inf where non-finite."""
    P, T, K, W, X = base(cs)
    out = []
    for s0 in range(0, len(T), a.chunk):
        sl = slice(s0, min(len(T), s0 + a.chunk))
        out.append(lift_prices(P[sl], T[sl], K[sl], W[sl], X[sl], N, COS, LL, GR, dev).cpu().numpy())
    p = np.concatenate(out).reshape(len(cs), n, -1)
    err = np.abs(p - prf[cs]) / vega[cs] * 1e4
    return np.where(np.isfinite(vtr[cs]), np.where(np.isfinite(err), err, np.inf), 0.0)


def grid(cs, N):
    P, T, K, W, X = base(cs)
    y = jvp_sens(P, T, K, W, X, None, N, COS, LL, GR, dev, chunk=a.chunk).reshape(len(cs), n, -1) / vega[cs]
    B = np.empty((len(cs), n, len(FIT_K), NX))
    for l in range(NX):
        B[..., l] = jvp_sens(P, T, K, W, X, np.exp(u[l]) / T, N, COS, LL, GR, dev,
                             chunk=a.chunk).reshape(len(cs), n, -1) / vega[cs]
        if l % 20 == 19:
            print(f"  N={N}: grid {l+1}/{NX} ({time.time()-t0:.0f}s)", flush=True)
    return y, B


cs_all = list(range(C))
e16 = check(cs_all, 1600)
hi = sorted(set(np.where(P0[:C, 0] < 0.09)[0]) | set(np.where((e16 > TOL).any((1, 2)))[0]))
lo = [c for c in cs_all if c not in hi]
print(f"{a.bench}: {C} cells x {n} tasks; N=1600 for {len(lo)}, N=4800 for {len(hi)} "
      f"(base check at 1600: {np.mean(e16 > TOL):.4f} task-strikes off)", flush=True)
y = np.full((C, n, len(FIT_K)), np.nan); B = np.full((C, n, len(FIT_K), NX), np.nan)
keep = np.ones((C, n, len(FIT_K)), bool); Nused = np.full(C, 1600)
if lo:
    y[lo], B[lo] = grid(lo, 1600); keep[lo] = e16[lo] <= TOL
    print(f"N=1600 group done ({time.time()-t0:.0f}s)", flush=True)
if hi:
    e48 = check(hi, 4800)
    y[hi], B[hi] = grid(hi, 4800); keep[hi] = e48 <= TOL; Nused[hi] = 4800
    print(f"N=4800 group done ({time.time()-t0:.0f}s)", flush=True)
masked = ~np.isfinite(vtr[:C])
drop = ~keep & ~masked
y = np.where(keep, y, np.nan); B = np.where(keep[..., None], B, np.nan)
y = np.where(masked, 0.0, y); B = np.where(masked[..., None], 0.0, B)
print(f"dropped task-strikes (base check): {drop.mean():.4f} in {int(drop.any((1, 2)).sum())} cells; "
      f"masked {masked.mean():.4f}; max |y| {np.nanmax(np.abs(y)):.3g}", flush=True)
np.savez(OUT3 / f"sens_{a.bench}{'_test' if a.limit else ''}.npz", u=u, B=B, y=y, N=Nused, cos=COS, L=LL, grade=GR, seconds=time.time() - t0,
         per_cell_seconds=(time.time() - t0) / C)
print(f"done ({time.time()-t0:.0f}s)")
