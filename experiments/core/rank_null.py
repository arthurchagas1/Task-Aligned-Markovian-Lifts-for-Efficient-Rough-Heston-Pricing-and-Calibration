r"""Null comparisons for the numerical-rank diagnostic (sensitivity_rank.py).

The task family {\hat G_{mu,k}} had numerical rank 2/3/4/5 (eps 1e-2..1e-5) at every
(H,T). Is that a property of the pricing task, or of any Laplace image under the
measure weight? We compute, on the SAME rate grid and measure weighting
(sqrt of mu_K(dx) = c_a x^{-a} dx mass, a = H + 1/2):

  operator : the Laplace operator  L: g in L^2[0,T] -> \hat g  itself (the family BL2
             must control, by Cauchy--Schwarz). Its relative singular values give the
             rank of the "worst-case" family.
  gp-<l>   : as many random smooth functions g as there are tasks (Matern-5/2 GP on
             [0,T], length-scale l*T), i.e. generic smooth tasks.

Pure numpy, CPU. Reads sensitivity_rank{tag}.npy, writes rank_null{tag}.npz/.csv.
"""
import argparse
import numpy as np, pandas as pd
from scipy.special import gamma
from common import OUT

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_reduced")
ap.add_argument("--ntau", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()
EPS = (1e-2, 1e-3, 1e-4, 1e-5)
res = np.load(OUT / f"sensitivity_rank{a.tag}.npy", allow_pickle=True).item()
rng = np.random.default_rng(a.seed)


def rank(M):
    sv = np.linalg.svd(M, compute_uv=False); sv = sv / sv[0]
    return sv, {e: int(np.sum(sv > e)) for e in EPS}


def matern52(t, ell):
    d = np.abs(t[:, None] - t[None, :]) / ell; s = np.sqrt(5) * d
    return (1 + s + s * s / 3) * np.exp(-s)


rows, store = [], {}
for (H, T), r in sorted(res.items()):
    xg = r["xg"]; S = r["S"]; ntask = S.shape[0] * S.shape[1]
    al = H + 0.5; ca = 1.0 / (gamma(al) * gamma(1 - al))
    sq = np.sqrt(ca * xg ** (1 - al) * np.log(xg[1] / xg[0]))
    # tau quadrature: geometric grid resolving tau ~ 1/x_max, trapezoid weights
    tau = np.concatenate([[0.0], np.geomspace(T * 1e-11, T, a.ntau)])
    wt = np.zeros_like(tau); d = np.diff(tau); wt[:-1] += d / 2; wt[1:] += d / 2
    E = np.exp(-np.outer(xg, tau))                                   # [nx, ntau]
    sv_task, rk_task = rank(S.reshape(-1, len(xg)) * sq[None])
    rows.append(dict(H=H, T=T, family="task (pricing)", **{f"eps={e:g}": rk_task[e] for e in EPS}))
    sv_op, rk_op = rank(sq[:, None] * E * np.sqrt(wt)[None])
    rows.append(dict(H=H, T=T, family="operator (all L2 g)", **{f"eps={e:g}": rk_op[e] for e in EPS}))
    store[(H, T)] = {"task": sv_task, "operator": sv_op}
    tg = np.linspace(0, T, 400)
    for ell in (1.0, 0.3, 0.1):
        Kc = np.linalg.cholesky(matern52(tg, ell * T) + 1e-10 * np.eye(len(tg)))
        rks = []
        for _ in range(a.reps):
            g = (Kc @ rng.standard_normal((len(tg), ntask))).T          # [ntask, 400]
            gi = np.array([np.interp(tau, tg, gg) for gg in g])          # onto tau grid
            sv, rk = rank((gi * wt[None]) @ E.T * sq[None])
            rks.append([rk[e] for e in EPS])
        med = np.median(np.array(rks), 0)
        rows.append(dict(H=H, T=T, family=f"gp (l={ell:g}T)", **{f"eps={e:g}": med[i] for i, e in enumerate(EPS)}))
        store[(H, T)][f"gp{ell:g}"] = sv
tab = pd.DataFrame(rows)
tab.to_csv(OUT / f"rank_null{a.tag}.csv", index=False)
np.save(OUT / f"rank_null{a.tag}.npy", store, allow_pickle=True)
pd.set_option("display.width", 200)
print(tab.to_string(index=False))
print("\nmedian over (H,T):")
print(tab.groupby("family")[[f"eps={e:g}" for e in EPS]].median().to_string())
