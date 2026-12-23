"""E2: empirical validation of the first-order sensitivity theory (Eqs. linear/quadrature).

For a task set T(H,T) (n draws of eta from the main prior, FIT strikes) the task loss is
    L(K) = mean_{tasks, strikes} [ (P_K - P_{K_H}) / vega ]^2 ,
and to first order  L(K_H + dK) = <dK, C dK> + O(|dK|^3),  C = E[g (x) g]  (g = kernel
sensitivity of the vega-scaled price).  K_H is the dense sinc rule; the same discrete pricer
gives P_{K_H}, so L(K_H) = 0 exactly and the test isolates the expansion.

(a) Perturbations dK = eps |K_H| sum_l c_l e^{-xi_l tau} with unit L2(0,T) norm, along the
    leading and trailing eigenfunctions of C (generalised eigenproblem in L2(0,T)) and along
    random directions, eps = 1e-4 .. 0.3 (relative kernel L2 norm): predicted vs observed
    loss, remainder scaling.
(b) The actual lift errors dK = K_lift - K_H of BL2 (m=1..6) and of the task-aligned lift
    (design-grid fits, m=1..4): first-order prediction r1 = B(x) w - y vs observed residuals.
(H,T) = 9 cells of the amortisation design grid (H 0.04/0.15/0.26 x T 0.09/0.45/2.2)."""
import time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from studies_common import OUT, OUT2, benchmark, jvp_sens, lift_prices
from common import FIT_K
import data as D, gpu_pricer as G, kernel_rules as KR, iv as IV

dev = G.default_device(); t0 = time.time()
N, COS, LL, GR = 1600, 256, 12.0, 2.0
NT = 24
Pd, Td = benchmark("design"); nH, nT = 11, 13
cells = [i * nT + j for i in (0, 5, 10) for j in (0, 6, 12)]
rules = np.load(OUT / "rules_design.npy", allow_pickle=True).item()
import os
SOL_START = os.environ.get("QF_SOL_START", "1") == "1"
OUTL = OUT2.parent / "sol" if SOL_START else OUT2
tal = np.load(OUT / ("tal_design_htsol.npy" if SOL_START else "tal_design_ht_multi.npy"), allow_pickle=True).item()
EPS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]
NXI = 25

# rows: cell x task
P = np.concatenate([np.c_[np.full(NT, Pd[c, 0]), D.sample_params(NT, D.RANGES, seed=500 + c)[:, 1:]] for c in cells])
T = np.repeat(Td[cells], NT); K = np.tile(FIT_K, (len(T), 1)); B = len(T)
cell_of = np.repeat(np.arange(len(cells)), NT)
sr = [KR.sinc_rule(Pd[c, 0], Td[c]) for c in cells]
Wb = np.repeat(np.array([s[0] for s in sr]), NT, 0); Xb = np.repeat(np.array([s[1] for s in sr]), NT, 0)
p0 = lift_prices(P, T, K, Wb, Xb, N, COS, LL, GR, dev).cpu().numpy()
iv0 = G.otm_iv(p0, K, T)
vega = np.array([IV.bs_vega(K[i], T[i], np.nan_to_num(iv0[i], nan=0.2)) for i in range(B)])
bad = ~np.isfinite(iv0) | ~np.isfinite(p0) | (p0 < 1e-7)   # failed or ill-posed task strikes: zero residual (as in TAL)
vega = np.where(bad, np.inf, np.clip(vega, 1e-5, None))
print(f"base prices ready ({time.time()-t0:.0f}s); masked task strikes {bad.mean():.3f}", flush=True)


def loss_rows(W, X):
    """vega-scaled residuals [B,k] of the SOE (W, X [B,m]) vs the base."""
    return np.where(bad, 0.0, (lift_prices(P, T, K, W, X, N, COS, LL, GR, dev).cpu().numpy() - p0) / vega)


# ---------------- (a) eigen-directions of C
xi = np.stack([np.geomspace(0.05 / Td[c], 1e5 / Td[c], NXI) for c in cells])      # [cells, NXI]
Bxi = np.stack([jvp_sens(P, T, K, Wb, Xb, np.repeat(xi[:, l], NT), N, COS, LL, GR, dev) for l in range(NXI)], -1)
Bxi = np.where(bad[..., None], 0.0, Bxi / vega[..., None])                          # [B,k,NXI]
y = np.where(bad, 0.0, jvp_sens(P, T, K, Wb, Xb, None, N, COS, LL, GR, dev) / vega) # [B,k]
print(f"non-finite sensitivities on valid strikes: {np.mean(~np.isfinite(Bxi)):.2e}", flush=True)
Bxi, y = np.nan_to_num(Bxi), np.nan_to_num(y)
print(f"sensitivities on the basis ready ({time.time()-t0:.0f}s)", flush=True)
rng = np.random.default_rng(0)
rows_a, dirs = [], {}
for ci, c in enumerate(cells):
    H, Tm = Pd[c, 0], Td[c]
    knorm = np.sqrt(KR.k_norm2(H, Tm))
    A = Bxi[cell_of == ci].reshape(-1, NXI)                                         # [n_res, NXI]
    Cm = A.T @ A / len(A)
    Mg = KR._G_mat(Tm, xi[ci])
    lam, V = np.linalg.eigh(Mg); keep = lam > 1e-13 * lam.max()
    Q = V[:, keep] / np.sqrt(lam[keep])                                             # L2-orthonormal coords
    Ch = Q.T @ Cm @ Q; Ch = 0.5 * (Ch + Ch.T)
    S, U = np.linalg.eigh(Ch); S, U = S[::-1], U[:, ::-1]
    cand = {f"lead{j+1}": U[:, j] for j in range(3)}
    cand.update({f"trail{j+1}": U[:, -1 - j] for j in range(3)})
    for j in range(3):
        g = rng.standard_normal(U.shape[0]); cand[f"rand{j+1}"] = g / np.linalg.norm(g)
    for dname, u in cand.items():
        cvec = Q @ u                                                                # unit L2 norm
        lpred1 = float(cvec @ Cm @ cvec)                                            # per unit squared norm
        for eps in EPS:
            coef = eps * knorm * cvec
            idx = cell_of == ci
            dirs[(ci, dname, eps)] = coef
        rows_a.append({"cell": ci, "H": H, "T": Tm, "dir": dname, "rayleigh": lpred1, "dim": int(keep.sum()),
                       "l2norm_check": float(np.sqrt(cvec @ Mg @ cvec))})
# nonlinear losses, all cells per (dir, eps) in one batch
res_a = []
for dname in [r["dir"] for r in rows_a[:9]]:
    for eps in EPS:
        Wp = np.concatenate([Wb, np.repeat(np.stack([dirs[(ci, dname, eps)] for ci in range(len(cells))]), NT, 0)], 1)
        Xp = np.concatenate([Xb, np.repeat(xi, NT, 0)], 1)
        r = loss_rows(Wp, Xp)
        for ci in range(len(cells)):
            ra = r[cell_of == ci]
            coef = dirs[(ci, dname, eps)]
            r1 = (Bxi[cell_of == ci] @ coef)
            ray = [z["rayleigh"] for z in rows_a if z["cell"] == ci and z["dir"] == dname][0]
            res_a.append({"cell": ci, "H": Pd[cells[ci], 0], "T": Td[cells[ci]], "dir": dname, "eps": eps,
                          "L_obs": float(np.mean(ra ** 2)), "L_pred": float(np.mean(r1 ** 2)),
                          "L_pred_quadform": float(eps ** 2 * KR.k_norm2(Pd[cells[ci], 0], Td[cells[ci]]) * ray),
                          "resid_rel_err": float(np.linalg.norm(ra - r1) / max(np.linalg.norm(ra), 1e-300)),
                          "finite": bool(np.isfinite(ra).all())})
    print(f"direction {dname} done ({time.time()-t0:.0f}s)", flush=True)
A_df = pd.DataFrame(res_a); A_df.to_csv(OUTL / "e2_directions.csv", index=False)
pd.DataFrame(rows_a).to_csv(OUTL / "e2_spectrum.csv", index=False)

# ---------------- (b) actual lifts
lifts = []
for ci, c in enumerate(cells):
    for m in (1, 2, 3, 4, 6):
        lifts.append((ci, "BL2", m) + tuple(rules[c][m]["BL2"]))
    for m in (1, 2, 3, 4):
        lifts.append((ci, "TAL", m, tal[m]["w"][c], tal[m]["x"][c]))
res_b = []
for (ci, name, m, w, x) in lifts:
    idx = np.where(cell_of == ci)[0]
    Wl = np.tile(w, (NT, 1)); Xl = np.tile(x, (NT, 1))
    ra = np.where(bad[idx], 0.0, (lift_prices(P[idx], T[idx], K[idx], Wl, Xl, N, COS, LL, GR, dev).cpu().numpy()
                                  - p0[idx]) / vega[idx])
    Bx = np.stack([jvp_sens(P[idx], T[idx], K[idx], Wb[idx], Xb[idx], np.full(NT, x[j]), N, COS, LL, GR, dev)
                   for j in range(len(x))], -1)
    Bx = np.nan_to_num(np.where(bad[idx][..., None], 0.0, Bx / vega[idx][..., None]))
    r1 = Bx @ w - y[idx]
    H, Tm = Pd[cells[ci], 0], Td[cells[ci]]
    res_b.append({"cell": ci, "H": H, "T": Tm, "lift": name, "m": m, "relL2": KR.rel_l2(H, Tm, w, x),
                  "rms_obs_bps": 1e4 * np.sqrt(np.mean(ra ** 2)), "rms_pred_bps": 1e4 * np.sqrt(np.mean(r1 ** 2)),
                  "resid_rel_err": float(np.linalg.norm(ra - r1) / np.linalg.norm(ra)),
                  "cos_sim": float((ra.ravel() @ r1.ravel()) / (np.linalg.norm(ra) * np.linalg.norm(r1))),
                  "neg_w": bool((w < 0).any())})
    print(f"lift cell {ci} {name} m={m}: obs {res_b[-1]['rms_obs_bps']:.4f} pred {res_b[-1]['rms_pred_bps']:.4f} bps "
          f"rel err {res_b[-1]['resid_rel_err']:.3f} ({time.time()-t0:.0f}s)", flush=True)
B_df = pd.DataFrame(res_b); B_df.to_csv(OUTL / "e2_lifts.csv", index=False)

# ---------------- summary
pd.set_option("display.width", 220)
print("\n(a) observed / predicted loss, median over the 9 cells")
A_df["ratio"] = A_df["L_obs"] / A_df["L_pred"]
print(A_df.pivot_table(index="dir", columns="eps", values="ratio", aggfunc="median").round(4).to_string())
print("\nloss per unit squared relative kernel norm (eps=1e-3): median over cells")
sub = A_df[A_df.eps == 1e-3].copy(); sub["L_per_eps2"] = sub["L_obs"] / 1e-6
print(sub.groupby("dir")["L_per_eps2"].median().to_string())
slopes = []
for (ci, d), g in A_df.groupby(["cell", "dir"]):
    g = g[(g.eps >= 1e-3) & (g.eps <= 0.1)]
    rem = np.abs(g["L_obs"] - g["L_pred"])
    if (rem > 0).all():
        slopes.append({"dir": d[:-1], "slope": np.polyfit(np.log(g["eps"]), np.log(rem), 1)[0]})
print("\nremainder |L_obs - L_pred| ~ eps^p, p (median by direction type):")
print(pd.DataFrame(slopes).groupby("dir")["slope"].describe()[["50%", "min", "max"]].round(2).to_string())
print("\n(b) actual lifts")
print(B_df.groupby(["lift", "m"])[["relL2", "rms_obs_bps", "rms_pred_bps", "resid_rel_err", "cos_sim"]].median().round(4).to_string())
rho_q = spearmanr(B_df["rms_obs_bps"], B_df["rms_pred_bps"]).correlation
rho_k = spearmanr(B_df["rms_obs_bps"], B_df["relL2"]).correlation
print(f"Spearman(observed, first-order prediction) = {rho_q:.3f}; Spearman(observed, kernel rel-L2) = {rho_k:.3f}")
print(f"done ({time.time()-t0:.0f}s)")
