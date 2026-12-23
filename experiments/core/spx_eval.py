"""RQ4: state efficiency on ALL recalibrated SPX weekly surfaces.

--stage ref  : certified reference at the calibrated parameters on the market strikes of
               every smile: fractional Adams COS(512, L=16), N = 1x and 2x the stability
               heuristic (ref = 2x); dense sinc lift (N 3200/6400, graded) cross-check on
               every 6th date. Strike mask: real quote and OTM price >= 1e-7.
--stage eval : worst-strike IV error (bps) of BL2, BL2+, the tuned geometric
               quadrature and the amortised TAL (market-range table) for m = 1..4.
               Per-date error = worst over the date's maturities (as in the paper).
               Paired one-sided Wilcoxon vs BL2 (Holm over m); splits: pre/post 2019
               (the TAL task prior uses pre-2019 weeks only), calm/stress, short/long T.
"""
import argparse, time
import numpy as np, pandas as pd
from common import OUT, MKT_SPLIT, spx_smiles, spx_calib, design_table
import gpu_pricer as G, kernel_rules as KR, metrics as MET

PRICE_FLOOR = 1e-7
ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="ref")
ap.add_argument("--cos", type=int, default=512); ap.add_argument("--L", type=float, default=16.0)
ap.add_argument("--chunk", type=int, default=10); ap.add_argument("--tal", default="tal_mkt_design_ht.npy")
ap.add_argument("--sinc_every", type=int, default=6)
ap.add_argument("--suffix", default="", help="eval outputs eval_spx{suffix}.npy/.csv")
a = ap.parse_args()
dev = G.default_device(); print("device", dev, flush=True)
S = spx_smiles(); P, T, K, km = S["P"], S["T"], S["K"], S["kmask"]; n = len(T)
dates = S["date"]; udates = np.unique(dates)
Nh = G.default_N(G.as_t(P, dev), G.as_t(T, dev), a.cos, a.L).cpu().numpy()
order = np.argsort(Nh)                       # batch smiles of similar stiffness together
t0 = time.time()


def batched(fn, idx, bs):
    out = np.full((n, K.shape[1]), np.nan)
    idx = np.asarray(idx)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        out[b] = fn(b)
    return out


if a.stage == "ref":
    res = {}
    for mult in (1, 2):
        f = lambda b: G.price_batch(P[b], T[b], K[b], mode="frac", N=int(Nh[b].max()) * mult, cos_N=a.cos,
                                    L=a.L, device=dev).cpu().numpy()
        res[f"frac_x{mult}"] = batched(f, order, a.chunk)
        print(f"frac x{mult} ({time.time()-t0:.0f}s)", flush=True)
    sub = np.where(np.isin(dates, udates[::a.sinc_every]))[0]
    sub = sub[np.argsort(Nh[sub])]
    for N in (3200, 6400):
        def f(b, N=N):
            rr = [KR.sinc_rule(P[i, 0], T[i]) for i in b]
            return G.price_batch(P[b], T[b], K[b], mode="lift", w=np.array([r[0] for r in rr]),
                                 x=np.array([r[1] for r in rr]), N=N, grade=2.0, cos_N=a.cos, L=a.L,
                                 device=dev).cpu().numpy()
        res[f"sinc_N{N}"] = batched(f, sub, 25)
        print(f"sinc N{N} on {len(sub)} smiles ({time.time()-t0:.0f}s)", flush=True)
    iv = {k: G.otm_iv(v, K, T) for k, v in res.items()}
    ref_price, ref_iv = res["frac_x2"], iv["frac_x2"]
    mask = km & (ref_price >= PRICE_FLOOR) & np.isfinite(ref_iv)
    u_frac = 1e4 * np.abs(ref_iv - iv["frac_x1"])
    u_sinc = 1e4 * np.abs(ref_iv - iv["sinc_N6400"])
    np.savez(OUT / "ref_certified_spx.npz", ref_iv=ref_iv, ref_price=ref_price, mask=mask, u_frac=u_frac,
             u_sinc=u_sinc, cos=a.cos, L=a.L, **{f"iv_{k}": v for k, v in iv.items()})
    q = lambda v: f"med {np.nanmedian(v):.4f} q90 {np.nanpercentile(v, 90):.4f} max {np.nanmax(v):.4f}"
    mx = lambda u: np.nanmax(np.where(mask, u, np.nan), 1)
    print(f"masked: {100 * (1 - mask[km].mean()):.2f}% of real quotes (price < {PRICE_FLOOR:g})")
    print("u (|Adams 2x - 1x|, worst strike per smile, bps):", q(mx(u_frac)))
    print(f"u (|Adams 2x - sinc 6400|, subset of {len(sub)} smiles, bps):", q(mx(u_sinc)[sub]))
    print(f"done ({time.time()-t0:.0f}s)")
    raise SystemExit

# ------------------------------------------------------------------ eval
Z = np.load(OUT / "ref_certified_spx.npz")
U_MAX = 1.0                                   # bps: strikes whose reference is not certified to 1 bp are dropped
cert = Z["mask"] & (Z["u_frac"] <= U_MAX)
print(f"reference: {100 * (1 - cert[Z['mask']].mean()):.2f}% of valid strikes dropped (u > {U_MAX} bp); "
      f"smiles affected {np.mean((Z['mask'] & ~cert).any(1)):.3%}", flush=True)
ref = np.where(cert, Z["ref_iv"], np.nan)
u = np.nanmax(np.where(cert, Z["u_frac"], np.nan), 1)
R = np.load(OUT / "rules_spx.npy", allow_pickle=True).item()
M_SPX = sorted(R[0].keys() - {"flag"}) if False else [1, 2, 3, 4]
methods = {name: {m: [R[i][m][name] for i in range(n)] for m in M_SPX} for name in ("BL2", "BL2+", "geometric(paper)")}
tab = design_table(a.tal, "mkt_design")(P[:, 0], T)
methods["TAL-table"] = {m: [(tab[m][0][i], tab[m][1][i]) for i in range(n)] for m in M_SPX if m in tab}


def price_rules(rl):
    m = max(len(w) for w, _ in rl)
    W = np.zeros((n, m)); X = np.ones((n, m))
    for i, (w, x) in enumerate(rl):
        W[i, :len(w)] = w; X[i, :len(x)] = x
    f = lambda b: G.price_batch(P[b], T[b], K[b], mode="lift", w=W[b], x=X[b], N=2 * int(Nh[b].max()),
                                cos_N=a.cos, L=a.L, device=dev).cpu().numpy()
    return G.otm_iv(batched(f, order, 50), K, T)


ES, E_smile, E_date = {}, {}, {}
for name, per_m in methods.items():
    for m, rl in per_m.items():
        ES[(name, m)] = 1e4 * np.abs(price_rules(rl) - ref)
        E_smile[(name, m)] = np.nanmax(ES[(name, m)], 1)
        E_date[(name, m)] = np.array([np.nanmax(E_smile[(name, m)][dates == d]) for d in udates])
    print(f"evaluated {name} ({time.time()-t0:.0f}s)", flush=True)
u_date = np.array([np.nanmax(u[dates == d]) for d in udates])
np.save(OUT / f"eval_spx{a.suffix}.npy", {"ES": ES, "E_smile": E_smile, "E_date": E_date, "u": u, "u_date": u_date,
                              "udates": udates}, allow_pickle=True)

# splits
C = spx_calib(); rm = np.array([C[d]["rmse"] for d in udates])
post = udates >= MKT_SPLIT
stress = rm >= np.percentile(rm, 200 / 3)
short = T < 0.25
rows = []
for (name, m), e in E_date.items():
    med, lo, hi = MET.bootstrap_ci(e, "median")
    row = {"method": name, "m": m, "median": med, "ci_lo": lo, "ci_hi": hi, "q90": np.nanpercentile(e, 90),
           "max": np.nanmax(e), "frac<=1bp": np.nanmean(e <= 1.0), "med_pre2019": np.nanmedian(e[~post]),
           "med_post2019": np.nanmedian(e[post]), "med_calm": np.nanmedian(e[~stress]),
           "med_stress": np.nanmedian(e[stress]),
           "med_shortT_smile": np.nanmedian(E_smile[(name, m)][short]),
           "med_longT_smile": np.nanmedian(E_smile[(name, m)][~short])}
    if name != "BL2":
        pc = MET.paired_comparison(e, E_date[("BL2", m)])
        row.update(win_vs_BL2=pc["win_rate_a_better"], p_vs_BL2=pc["wilcoxon_p"],
                   ratio_BL2_over=pc["median_speedup_x"],
                   win_post2019=np.mean(e[post] < E_date[("BL2", m)][post]))
    rows.append(row)
tb = pd.DataFrame(rows)
for name in tb["method"].unique():
    idx = tb.index[(tb["method"] == name) & tb["p_vs_BL2"].notna()]
    if len(idx):
        tb.loc[idx, "p_holm"] = MET.holm_bonferroni(tb.loc[idx, "p_vs_BL2"].values)
tb = tb.sort_values(["m", "median"])
tb.to_csv(OUT / f"eval_spx{a.suffix}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
fl = {m: np.mean([R[i][m]["flag"] != "ok" for i in range(n)]) for m in M_SPX}
print(f"{len(udates)} dates, {n} smiles; post-{MKT_SPLIT} dates {post.sum()}; BL2 fallback frac by m: {fl}")
print(f"reference u per date (bps): median {np.median(u_date):.4f} q90 {np.percentile(u_date, 90):.4f}")
print(tb.round(4).to_string(index=False))
