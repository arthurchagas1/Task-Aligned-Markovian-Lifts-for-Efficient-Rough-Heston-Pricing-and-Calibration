"""E5: no-arbitrage and admissibility of positive / signed, maturity-dependent lifts.

Surfaces: 5 roughness values of the design grid (H = 0.04, 0.084, 0.15, 0.216, 0.26) x 8 draws
of the other parameters from the main prior; every surface is priced at the 13 design
maturities (0.09 .. 2.2) and on a dense strike grid (171 strikes, log-moneyness -0.5 .. 0.35).
Each maturity uses its own lift (the lifts depend on (H, T)), so the calendar check compares
different Markovian models across maturities, as in practice.
Lifts: exact (fractional Adams, the numerical floor), BL2 (m = 1..6; signed for m >= 3),
TAL+ (positive task-aligned fits of the design grid, m = 1..4), TAL-signed (signed fits of the
design grid, BL2 init, m = 3, 4), amortised table (corrD, m = 1..4; its weights are not
constrained to be positive). COS 512 / L 16, lifts at 2x the step heuristic.
Checks on call prices C(K, T) (F = 1, r = 0):
  bounds       max(1-K, 0) <= C <= 1
  monotonicity C decreasing in K, slope >= -1
  butterfly    C convex in K
  calendar     C(K, T_{j+1}) >= C(K, T_j)   (same forward, zero rates)
  CF           finite, |phi(u)| <= 1 on the COS grid; COS density >= 0 (negative mass);
               moments E[S_T^p] = phi(-ip), p = 1.5, 2: finite iff the exact one is, rel. error
  kernel       Abi Jaber-Larsson-Pulido admissibility of signed SOE kernels (kernel_admissibility.check)
Violations are counted above tolerances 1e-9 and 1e-7 (price units, F = 1), on all strikes
and on the 'valid' region where the exact OTM price is >= 1e-7."""
import sys, time
import numpy as np, pandas as pd
from studies_common import OUT, OUT2, benchmark, design_table, ROOT
import torch
import data as D, gpu_pricer as G
sys.path.insert(0, str(ROOT / "experiments" / "core"))
from kernel_admissibility import check as alp_check

dev = G.default_device(); t0 = time.time()
COS, LL = 512, 16.0
Pd, Td = benchmark("design"); nH, nT = 11, 13
HI = [0, 2, 5, 8, 10]; NE = 8
kgrid = np.linspace(-0.5, 0.35, 171); Kg = np.exp(kgrid)
rows_P, rows_T, rows_c, rows_s, rows_j = [], [], [], [], []
for si, i in enumerate(HI):
    eta = D.sample_params(NE, D.RANGES, seed=7700 + i)
    for e in range(NE):
        for j in range(nT):
            p = eta[e].copy(); p[0] = Pd[i * nT, 0]
            rows_P.append(p); rows_T.append(Td[i * nT + j]); rows_c.append(i * nT + j)
            rows_s.append(si * NE + e); rows_j.append(j)
P, T, cell, surf, mat = map(np.array, (rows_P, rows_T, rows_c, rows_s, rows_j))
B = len(T); K = np.tile(Kg, (B, 1))
Pt, Tt = G.as_t(P, dev), G.as_t(T, dev)
om, a, b = G.cos_grid(Pt, Tt, COS, LL)
Nh = G.default_N(Pt, Tt, COS, LL).cpu().numpy(); order = np.argsort(Nh)
print(f"{B} rows ({NE * len(HI)} surfaces x {nT} maturities), {len(Kg)} strikes", flush=True)

rules = np.load(OUT / "rules_design.npy", allow_pickle=True).item()
import os
SOL_START = os.environ.get("QF_SOL_START", "1") == "1"
OUTL = OUT2.parent / "sol" if SOL_START else OUT2
TPF = "tal_design_htsol.npy" if SOL_START else "tal_design_ht_multi.npy"
tp = np.load(OUT / TPF, allow_pickle=True).item()
ts = np.load(OUT2 / "tal_design_ht_signed.npy", allow_pickle=True).item()
tab = design_table(TPF, "design")(P[:, 0], T)
lifts = {}
for m in (1, 2, 3, 4, 6):
    lifts[("BL2", m)] = [rules[c][m]["BL2"] for c in cell]
for m in (1, 2, 3, 4):
    lifts[("TAL+", m)] = [(tp[m]["w"][c], tp[m]["x"][c]) for c in cell]
    lifts[("table", m)] = [(tab[m][0][r], tab[m][1][r]) for r in range(B)]
for m in ts:
    lifts[("TAL-signed", m)] = [(ts[m]["w"][c], ts[m]["x"][c]) for c in cell]


def batched(fn, bs=40):
    out = []
    idx = []
    for s in range(0, B, bs):
        bi = order[s:s + bs]; idx.append(bi); out.append(fn(bi))
    res = np.empty((B,) + out[0].shape[1:], dtype=out[0].dtype)
    for bi, o in zip(idx, out):
        res[bi] = o
    return res


def pad(rl):
    m = max(len(w) for w, _ in rl); W = np.zeros((B, m)); X = np.ones((B, m))
    for r, (w, x) in enumerate(rl):
        W[r, :len(w)] = w; X[r, :len(x)] = x
    return W, X


def run(name, W=None, X=None):
    """OTM prices [B,k], phi on the COS grid [B,nu], moments [B,2]."""
    def f(bi):
        N = 2 * int(Nh[bi].max()); bt = G.as_t(bi, dev).long()
        Pb, Tb = Pt[bt], Tt[bt]
        if name == "exact":
            phi = G.frac_cf(om[bt], Pb, Tb, N)
            mom = G.frac_cf(torch.as_tensor(np.tile([[-1.5j, -2.0j]], (len(bi), 1)), dtype=G.CT, device=dev), Pb, Tb, N)
        else:
            Wb, Xb = G.as_t(W[bi], dev), G.as_t(X[bi], dev)
            phi = G.lift_cf(om[bt], Wb, Xb, Pb, Tb, N)
            mom = G.lift_cf(torch.as_tensor(np.tile([[-1.5j, -2.0j]], (len(bi), 1)), dtype=G.CT, device=dev), Wb, Xb, Pb, Tb, N)
        pr = G.cos_prices(phi, om[bt], a[bt], b[bt], G.as_t(K[bi], dev))
        return np.concatenate([pr.cpu().numpy(), phi.cpu().numpy(), mom.cpu().numpy()], 1)
    z = batched(f)
    k = len(Kg); nu = om.shape[1]
    return z[:, :k].real, z[:, k:k + nu], z[:, k + nu:]


def checks(otm, valid):
    """violation magnitudes (price units) per check type: dict of arrays."""
    C = otm + np.where(Kg < 1.0, 1.0 - Kg, 0.0)[None, :]
    lo = np.maximum(1.0 - Kg, 0.0)[None, :]
    out = {}
    out["bounds"] = (np.maximum(np.maximum(lo - C, C - 1.0), 0.0), valid)
    d = np.diff(C, axis=1); dK = np.diff(Kg)[None, :]; vv = valid[:, 1:] & valid[:, :-1]
    out["monotone"] = (np.maximum(d, 0.0), vv)
    out["slope>=-1"] = (np.maximum(-d - dK, 0.0), vv)
    lam = (Kg[2:] - Kg[1:-1]) / (Kg[2:] - Kg[:-2])
    out["butterfly"] = (np.maximum(C[:, 1:-1] - (lam * C[:, :-2] + (1 - lam) * C[:, 2:]), 0.0),
                        valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:])
    cal, cv = [], []
    for s in np.unique(surf):
        r = np.where(surf == s)[0]; r = r[np.argsort(mat[r])]
        cal.append(np.maximum(C[r[:-1]] - C[r[1:]], 0.0)); cv.append(valid[r[:-1]] & valid[r[1:]])
    out["calendar"] = (np.concatenate(cal), np.concatenate(cv))
    return out


def cf_diag(phi, aa, bb):
    fin = np.isfinite(phi).all(1)
    over = np.nanmax(np.abs(phi), 1) - 1.0
    # COS density on 400 points of [a, b]
    xs = np.linspace(0, 1, 400)
    omn = om.cpu().numpy(); A = aa[:, None]; L_ = (bb - aa)[:, None]
    Fk = 2.0 / L_ * (phi * np.exp(-1j * omn * A)).real
    Fk[:, 0] *= 0.5
    x = A + xs[None, :] * L_
    dens = np.einsum("bk,bkx->bx", np.nan_to_num(Fk), np.cos(omn[:, :, None] * (x[:, None, :] - A[:, :, None])))
    dx = L_[:, 0] / 399
    neg_mass = np.sum(np.maximum(-dens, 0.0), 1) * dx
    return fin, over, neg_mass


aa, bb = a.cpu().numpy(), b.cpu().numpy()
res = {}
otm0, phi0, mom0 = run("exact")
valid = otm0 >= 1e-7
res["exact"] = (otm0, phi0, mom0)
print(f"exact done ({time.time()-t0:.0f}s); valid strikes {valid.mean():.3f}", flush=True)
for key, rl in lifts.items():
    W, X = pad(rl)
    res[key] = run("lift", W, X) + (W, X)
    print(f"{key} done ({time.time()-t0:.0f}s)", flush=True)

rows = []
for key, v in res.items():
    otm, phi, mom = v[:3]
    ck = checks(otm, valid)
    fin, over, negm = cf_diag(phi, aa, bb)
    name, m = (key, 0) if key == "exact" else key
    row = {"lift": name, "m": m}
    if key != "exact":
        W = v[3]
        row["neg_weight_rows"] = np.mean((W < 0).any(1))
        ivl = G.otm_iv(otm, K, T); iv0 = G.otm_iv(otm0, K, T)
        row["IV_err_valid_med_bps"] = np.nanmedian(np.nanmax(np.where(valid, 1e4 * np.abs(ivl - iv0), np.nan), 1))
    for cname, (viol, vmask) in ck.items():
        for tol in (1e-9, 1e-7):
            row[f"{cname}>{tol:g}"] = np.mean(viol > tol)
            row[f"{cname}>{tol:g} valid"] = np.mean((viol > tol)[vmask])
        row[f"{cname} max"] = viol.max()
    row["cf_nonfinite"] = 1 - fin.mean()
    row["|phi|>1+1e-10"] = np.mean(over > 1e-10)
    row["neg_density_mass_med"] = np.median(negm); row["neg_density_mass_max"] = negm.max()
    for j, p in enumerate((1.5, 2.0)):
        f0 = np.isfinite(mom0[:, j]) & (np.abs(mom0[:, j]) < 1e300)
        f1 = np.isfinite(mom[:, j]) & (np.abs(mom[:, j]) < 1e300)
        row[f"moment{p:g}_finiteness_mismatch"] = np.mean(f0 != f1)
        both = f0 & f1
        row[f"moment{p:g}_relerr_med"] = np.median(np.abs(mom[both, j] / mom0[both, j] - 1)) if both.any() else np.nan
    rows.append(row)
df = pd.DataFrame(rows)
# kernel admissibility (Abi Jaber-Larsson-Pulido) of the distinct rules with a negative weight
adm = {}
for key, rl in lifts.items():
    seen, ok = {}, []
    for r, (w, x) in enumerate(rl):
        tag = (cell[r], key[0] == "table" and r)               # table lifts depend on the row's exact (H,T)
        if np.min(w) >= 0 or tag in seen:
            continue
        seen[tag] = alp_check(w, x, T[r])["T"]; ok.append(seen[tag])
    adm[key] = (len(ok), np.mean(ok) if ok else np.nan)
df["signed_rules_checked"] = [adm.get((r.lift, r.m), (0, np.nan))[0] if r.lift != "exact" else 0 for r in df.itertuples()]
df["signed_rules_ALP_admissible"] = [adm.get((r.lift, r.m), (0, np.nan))[1] if r.lift != "exact" else np.nan
                                     for r in df.itertuples()]
df.to_csv(OUTL / "e5_arbitrage.csv", index=False)
np.save(OUTL / "e5_arbitrage.npy", {"rows": rows, "adm": adm}, allow_pickle=True)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
cols = ["lift", "m", "neg_weight_rows", "IV_err_valid_med_bps"] + \
       [f"{c}>1e-09 valid" for c in ("bounds", "monotone", "slope>=-1", "butterfly", "calendar")] + \
       [f"{c}>1e-07" for c in ("butterfly", "calendar")] + ["butterfly max", "calendar max", "cf_nonfinite",
       "|phi|>1+1e-10", "neg_density_mass_max", "moment2_finiteness_mismatch", "moment2_relerr_med",
       "signed_rules_checked", "signed_rules_ALP_admissible"]
print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(f"done ({time.time()-t0:.0f}s)")
