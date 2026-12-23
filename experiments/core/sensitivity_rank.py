r"""Theory diagnostic: Laplace transforms of the pricing sensitivities.

For a smile task (mu, T, k) the first-order IV error of a lift K_m is
    dIV ~ <G_{mu,k}, K_m - K> / vega,   and   d price / d w(x) = \hat G_{mu,k}(x),
so a lift that is exact to first order for a family of tasks is a positive
quadrature of the measure mu_K(dx) = c_a x^{-a} dx for the function family
{\hat G_{mu,k}}.  If that family has numerical rank d at tolerance eps, a
positive rule with <= d+1 nodes exists (Tchakaloff), i.e. few states suffice.

We compute \hat G on a log-grid of rates by forward-mode AD of the lifted pricer
at the dense sinc kernel (= true kernel), for prior draws of mu, and report the
singular-value decay of the (task x rate) matrix weighted by the measure.
"""
import argparse
import numpy as np
from common import OUT, FIT_K
import data as D, gpu_pricer as G, kernel_rules as KR, task_lift as TL, iv as IV
from scipy.special import gamma

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=1600); ap.add_argument("--cos", type=int, default=256)
ap.add_argument("--L", type=float, default=12.0); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--nx", type=int, default=72); ap.add_argument("--tag", default="")
ap.add_argument("--grid", default="", help="H:T pairs, e.g. 0.05:0.1,0.25:2.0 (default: 3x3 grid)")
a = ap.parse_args()
dev = G.default_device()
rows = []
res = {}
grid = ([tuple(map(float, g.split(":"))) for g in a.grid.split(",")] if a.grid
        else [(H, T) for H in (0.05, 0.15, 0.25) for T in (0.1, 0.5, 2.0)])
for H, T in grid:
    if True:
        n = a.n
        Pm = D.sample_params(n, D.RANGES, seed=7); Pm[:, 0] = H
        Tm = np.full(n, T); Km = np.tile(FIT_K, (n, 1))
        wb, xb = KR.sinc_rule(H, T)
        Wb = np.tile(wb, (n, 1)); Xb = np.tile(xb, (n, 1))
        pr = G.price_batch(Pm, Tm, Km, mode="lift", w=Wb, x=Xb, N=a.N, cos_N=a.cos, L=a.L, device=dev).cpu().numpy()
        ivs = G.otm_iv(pr, Km, Tm)
        vg = np.array([IV.bs_vega(Km[i], T, ivs[i]) for i in range(n)])
        xg = np.geomspace(1e-3 / T, 1e6 / T, a.nx)
        S = TL.laplace_sensitivity(Pm, Tm, Km, Wb, Xb, xg, dev, N=a.N, cos_N=a.cos, L=a.L, vega=vg)  # [n,k,x]
        A = S.reshape(-1, len(xg))
        # weight columns by sqrt of the quadrature mass of mu_K on the log-grid cell
        al = H + 0.5; ca = 1.0 / (gamma(al) * gamma(1 - al))
        dlx = np.log(xg[1] / xg[0])
        mass = ca * xg ** (1 - al) * dlx
        sv = np.linalg.svd(A * np.sqrt(mass)[None, :], compute_uv=False)
        sv = sv / sv[0]
        rank = {eps: int(np.sum(sv > eps)) for eps in (1e-2, 1e-3, 1e-4, 1e-5)}
        res[(H, T)] = {"sv": sv, "xg": xg, "S": S}
        rows.append((H, T, rank))
        print(f"H={H} T={T}: numerical rank of task sensitivities " +
              " ".join(f"eps={e:g}:{r}" for e, r in rank.items()), flush=True)
np.save(OUT / f"sensitivity_rank{a.tag}.npy", res, allow_pickle=True)
