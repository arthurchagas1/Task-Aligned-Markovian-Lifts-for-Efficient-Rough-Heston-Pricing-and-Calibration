"""E3 (a): first-order data of the task-aligned problem on the 150 main configurations.

For every configuration c (its (H,T)) and the SAME training tasks as the task-aligned lift
(taltasks_rq2_ht_n24_8_c256.npz: 24 draws of eta, FIT strikes, vegas), compute the
vega-scaled Laplace sensitivities  B_c[r, l] = d price_r / d w(x_l) / vega_r  on a log grid
of rates x_l (81 points, 1e-3/T .. 1e7/T) and  y_c[r] = <g_r, K_H>  (derivative along the
whole kernel), at the base kernel K_H (dense sinc rule, h = 0.5, ~85 modes), with the lifted
pricer (N = 1600, graded, COS 256 / L 12 as for the task references)."""
import time
import numpy as np
from studies_common import OUT, OUT2, benchmark, jvp_sens
from common import FIT_K
import gpu_pricer as G, kernel_rules as KR

dev = G.default_device(); t0 = time.time()
N, COS, LL, GR, NX = 1600, 256, 12.0, 2.0, 81
P0, T0 = benchmark("rq2"); C = len(T0)
z = np.load(OUT / "taltasks_rq2_ht_n24_8_c256.npz")
Ptr, vtr, prf = z["Ptr"], z["vtr"], z["prf"]; n = Ptr.shape[1]
vega = np.where(np.isfinite(prf), np.clip(vtr, 1e-5, None), np.inf)        # as in tal_fit (masked strikes)
P = Ptr.reshape(-1, 6); T = np.repeat(T0, n); K = np.tile(FIT_K, (len(T), 1))
sr = [KR.sinc_rule(P0[c, 0], T0[c], h=0.5, xmin_T=1e-8, xmax_T=1e10) for c in range(C)]
mb = max(len(s[0]) for s in sr)
Wb = np.zeros((C, mb)); Xb = np.ones((C, mb))
for c, (w, x) in enumerate(sr):
    Wb[c, :len(w)] = w; Xb[c, :len(x)] = x
Wb, Xb = np.repeat(Wb, n, 0), np.repeat(Xb, n, 0)
print(f"{C} configs x {n} tasks, base modes {mb}", flush=True)
u = np.linspace(np.log(1e-3), np.log(1e7), NX)                                 # ln(x T)
y = jvp_sens(P, T, K, Wb, Xb, None, N, COS, LL, GR, dev).reshape(C, n, -1) / vega
print(f"y ready ({time.time()-t0:.0f}s)", flush=True)
Bg = np.empty((C, n, len(FIT_K), NX))
for l in range(NX):
    Bg[..., l] = jvp_sens(P, T, K, Wb, Xb, np.exp(u[l]) / T, N, COS, LL, GR, dev).reshape(C, n, -1) / vega
    if l % 10 == 9:
        print(f"  grid {l+1}/{NX} ({time.time()-t0:.0f}s)", flush=True)
        np.savez(OUT2 / "e3_sens_rq2_partial.npz", u=u, B=Bg[..., :l + 1], y=y)
np.savez(OUT2 / "e3_sens_rq2.npz", u=u, B=Bg, y=y, N=N, cos=COS, L=LL, grade=GR, seconds=time.time() - t0)
print(f"done ({time.time()-t0:.0f}s)")
