"""E3 (a'): repair of the sensitivity grid where the base pricer is not accurate.

With N = 1600 the dense sinc base can be unstable for a few tasks at small H (finite but
meaningless values, up to 1e56). The base prices are now checked against the task reference
prices (sinc N = 3200, as used by the task-aligned fit): every configuration with H < 0.09 or
with a task-strike whose base price differs from the reference by more than 0.05 bp
(vega-scaled) is recomputed with N = 4800; task-strikes that still fail the check are dropped."""
import time, shutil
import numpy as np
from studies_common import OUT, OUT2, benchmark, jvp_sens, lift_prices
from common import FIT_K
import gpu_pricer as G, kernel_rules as KR

dev = G.default_device(); t0 = time.time()
COS, LL, GR, TOL = 256, 12.0, 2.0, 0.05
src = OUT2 / "e3_sens_rq2.npz"; bak = OUT2 / "e3_sens_rq2_N1600.npz"
if not bak.exists():
    shutil.copy(src, bak)
z = dict(np.load(bak)); u = z["u"]; Bg = z["B"].copy(); y = z["y"].copy()
P0, T0 = benchmark("rq2"); C = len(T0)
t = np.load(OUT / "taltasks_rq2_ht_n24_8_c256.npz"); Ptr, vtr, prf = t["Ptr"], t["vtr"], t["prf"]; n = Ptr.shape[1]
vega = np.where(np.isfinite(prf), np.clip(vtr, 1e-5, None), np.inf)


def base(cs, N):
    rr = [KR.sinc_rule(P0[c, 0], T0[c], h=0.5, xmin_T=1e-8, xmax_T=1e10) for c in cs]
    mb = max(len(r[0]) for r in rr); W = np.zeros((len(cs), mb)); X = np.ones((len(cs), mb))
    for i, (w, x) in enumerate(rr):
        W[i, :len(w)] = w; X[i, :len(x)] = x
    W, X = np.repeat(W, n, 0), np.repeat(X, n, 0)
    P = Ptr[cs].reshape(-1, 6); T = np.repeat(T0[cs], n); K = np.tile(FIT_K, (len(T), 1))
    return P, T, K, W, X


def check(cs, N):
    P, T, K, W, X = base(cs, N)
    p = lift_prices(P, T, K, W, X, N, COS, LL, GR, dev).cpu().numpy().reshape(len(cs), n, -1)
    err = np.abs(p - prf[cs]) / vega[cs] * 1e4
    return np.where(np.isfinite(err), err, np.inf)


err0 = check(list(range(C)), 1600)
redo = sorted(set(np.where(P0[:, 0] < 0.09)[0]) | set(np.where((err0 > TOL).any((1, 2)))[0]))
print(f"N=1600: task-strikes off by > {TOL} bp: {np.mean(err0 > TOL):.4f}; recompute {len(redo)} configs at N=4800",
      flush=True)
P, T, K, W, X = base(redo, 4800)
yr = jvp_sens(P, T, K, W, X, None, 4800, COS, LL, GR, dev).reshape(len(redo), n, -1) / vega[redo]
Br = np.empty((len(redo), n, len(FIT_K), len(u)))
for l in range(len(u)):
    Br[..., l] = jvp_sens(P, T, K, W, X, np.exp(u[l]) / T, 4800, COS, LL, GR, dev).reshape(len(redo), n, -1) / vega[redo]
    if l % 20 == 19:
        print(f"  grid {l+1}/{len(u)} ({time.time()-t0:.0f}s)", flush=True)
err1 = check(redo, 4800)
y[redo], Bg[redo] = yr, Br
drop = np.zeros(y.shape, bool); drop[redo] = err1 > TOL
keep_mask = (err0 <= TOL); keep_mask[redo] = ~drop[redo]
y = np.where(keep_mask, y, np.nan); Bg = np.where(keep_mask[..., None], Bg, np.nan)
print(f"after repair: dropped task-strikes {np.mean(~keep_mask):.4f} (configs affected "
      f"{int((~keep_mask).any((1, 2)).sum())}); max |y| {np.nanmax(np.abs(y)):.3g}", flush=True)
np.savez(src, u=u, B=Bg, y=y, N=1600, N_redo=4800, redo=np.array(redo), cos=COS, L=LL, grade=GR,
         seconds=float(z["seconds"]) + time.time() - t0, base_err_bps=np.where(keep_mask, 0, 1))
print(f"done ({time.time()-t0:.0f}s)")
