"""Evaluate every lift on the held-out TEST strikes against the certified reference.

Reference: certify_ref.py (fractional Adams, COS(512, L=16), 2x heuristic steps,
cross-checked by an independent dense sinc lift; strikes with OTM price < 1e-7 are
excluded). Lifts are priced with the same COS grid and a converged ETD grid (2x),
so the reported error is the kernel-representation error.
Outputs: per-config worst-strike errors (bps) for every method and m, summary
table with bootstrap CIs, paired one-sided Wilcoxon (method < BL2) with Holm.
"""
import argparse, glob
import numpy as np, pandas as pd
from common import OUT, TEST_K, M_GRID, benchmark
import gpu_pricer as G, metrics as MET

ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="rq2")
ap.add_argument("--lift_mult", type=int, default=2); ap.add_argument("--tag", default="")
ap.add_argument("--only", default="", help="comma-separated method names to evaluate (BL2 always)")
a = ap.parse_args()
dev = G.default_device()
P, T = benchmark(a.bench); C = len(T)
Kt = np.tile(TEST_K, (C, 1))
Z = np.load(OUT / f"ref_certified_{a.bench}.npz")
ref = np.where(Z["mask"], Z["ref_iv"], np.nan)      # ill-posed strikes (OTM price < floor) excluded
u = Z["u"]; COS, LL = int(Z["cos"]), float(Z["L"])

methods = {}
rules = np.load(OUT / f"rules_{a.bench}.npy", allow_pickle=True).item()
for name in rules[0][M_GRID[0]]:
    if name.startswith("t_"):
        continue
    methods[name] = {m: [rules[c][m][name] for c in range(C)] for m in M_GRID}
for f in sorted(glob.glob(str(OUT / f"tal_{a.bench}_*.npy"))):
    tag = f.split(f"tal_{a.bench}_")[1][:-4]
    R = np.load(f, allow_pickle=True).item()
    methods[f"TAL-{tag}"] = {m: [(R[m]["w"][c], R[m]["x"][c]) for c in range(C)] for m in R}
for f in sorted(glob.glob(str(OUT / f"net_{a.bench}_*.npy"))):
    tag = f.split(f"net_{a.bench}_")[1][:-4]
    R = np.load(f, allow_pickle=True).item()
    methods[f"NET-{tag}"] = {m: [(R[m]["w"][c], R[m]["x"][c]) for c in range(C)] for m in R}


def price_rules(rl):
    m = max(len(w) for w, _ in rl)
    W = np.zeros((C, m)); X = np.ones((C, m))
    for c, (w, x) in enumerate(rl):
        W[c, :len(w)] = w; X[c, :len(x)] = x
    iv = np.full((C, len(TEST_K)), np.nan)
    for s in range(0, C, 50):
        sl = slice(s, min(C, s + 50))
        Pt = G.as_t(P[sl], dev); Tt = G.as_t(T[sl], dev)
        N = int(G.default_N(Pt, Tt, COS, LL).max().item()) * a.lift_mult
        pr = G.price_batch(P[sl], T[sl], Kt[sl], mode="lift", w=W[sl], x=X[sl], N=N, cos_N=COS, L=LL,
                           device=dev).cpu().numpy()
        iv[sl] = G.otm_iv(pr, Kt[sl], T[sl])
    return iv


E, ES = {}, {}
only = set(a.only.split(",")) if a.only else None
for name, per_m in methods.items():
    if only and name not in only and name != "BL2":
        continue
    for m, rl in per_m.items():
        iv = price_rules(rl)
        ES[(name, m)] = 1e4 * np.abs(iv - ref)
        E[(name, m)] = np.nanmax(ES[(name, m)], 1)
    print("evaluated", name, flush=True)
np.save(OUT / f"eval_{a.bench}{a.tag}.npy", {"E": E, "ES": ES, "u": u}, allow_pickle=True)

rows = []
for (name, m), e in E.items():
    med, lo, hi = MET.bootstrap_ci(e, "median")
    row = {"method": name, "m": m, "median": med, "ci_lo": lo, "ci_hi": hi,
           "q90": np.nanpercentile(e, 90), "max": np.nanmax(e), "frac<=1bp": np.nanmean(e <= 1.0)}
    if (("BL2", m) in E) and name != "BL2":
        b = E[("BL2", m)]
        pc = MET.paired_comparison(e, b)
        row["win_vs_BL2"] = pc["win_rate_a_better"]; row["p_vs_BL2"] = pc["wilcoxon_p"]
        row["med_ratio_BL2/x"] = pc["median_speedup_x"]
        res = np.abs(e - b) > 2 * u
        row["resolvable_frac"] = np.mean(res)
        row["win_resolvable"] = np.mean((e < b) & res) / max(np.mean(res), 1e-12)
    rows.append(row)
tab = pd.DataFrame(rows)
for name in tab["method"].unique():           # Holm over m within method
    idx = tab.index[(tab["method"] == name) & tab["p_vs_BL2"].notna()] if "p_vs_BL2" in tab else []
    if len(idx):
        tab.loc[idx, "p_holm"] = MET.holm_bonferroni(tab.loc[idx, "p_vs_BL2"].values)
tab = tab.sort_values(["m", "median"])
tab.to_csv(OUT / f"eval_{a.bench}{a.tag}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"reference uncertainty u (bps): median {np.median(u):.4f} q90 {np.percentile(u,90):.4f} max {u.max():.4f}")
print(tab.round(4).to_string(index=False))
