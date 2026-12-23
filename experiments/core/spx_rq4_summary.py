"""RQ4 summary tables from eval_spx.npy (no pricing). Per-week error = worst over the
week's maturities. Splits: out-of-time (>= MKT_SPLIT), stressed weeks (top third of the
shortest-maturity ATM implied vol), roughness band of the calibrated H, and the weeks on
which BL2's own optimiser returned the rule at every maturity (no fallback).
Usage: python spx_rq4_summary.py [--eval eval_spx.npy] [--out eval_spx_rq4.csv]"""
import argparse
import numpy as np, pandas as pd
from common import OUT, MKT_SPLIT, spx_smiles
import metrics as MET

ap = argparse.ArgumentParser(); ap.add_argument("--eval", default="eval_spx.npy"); ap.add_argument("--out", default="eval_spx_rq4.csv")
a = ap.parse_args()
S = spx_smiles(); E = np.load(OUT / a.eval, allow_pickle=True).item()
R = np.load(OUT / "rules_spx.npy", allow_pickle=True).item()
dates, T, H = S["date"], S["T"], S["P"][:, 0]; ud = E["udates"]; n = len(T)
Hd = np.array([H[dates == d][0] for d in ud])
atm = []                                      # stressed weeks: top third of short-dated ATM market IV
for d in ud:
    i = np.where(dates == d)[0]; i = i[np.argmin(T[i])]
    k = np.log(S["K"][i][S["kmask"][i]]); v = S["iv_mkt"][i][S["kmask"][i]]; o = np.argsort(k)
    atm.append(np.interp(0.0, k[o], v[o]))
atm = np.array(atm); stressed = atm >= np.percentile(atm, 200 / 3)
splits = {"all": np.ones(len(ud), bool), "post2019": ud >= MKT_SPLIT, "stressed": stressed,
          "H<0.3": Hd < 0.3, "0.3<=H<0.45": (Hd >= 0.3) & (Hd < 0.45), "H>=0.45": Hd >= 0.45}
okw = {m: np.array([all(R[i][m]["flag"] == "ok" for i in np.where(dates == d)[0]) for d in ud]) for m in (1, 2, 3, 4)}
print(f"weeks {len(ud)}; post-2019 {splits['post2019'].sum()}; stressed weeks (top third short-dated ATM IV) {stressed.sum()}; "
      f"H bands {[int(splits[k].sum()) for k in ('H<0.3', '0.3<=H<0.45', 'H>=0.45')]}; "
      f"BL2-ok weeks by m {[int(okw[m].sum()) for m in (1, 2, 3, 4)]}")
print(f"reference u per week (bps): median {np.nanmedian(E['u_date']):.4f} q90 {np.nanpercentile(E['u_date'], 90):.4f}")
rows = []
for (name, m), e in E["E_date"].items():
    b = E["E_date"][("BL2", m)]
    for sp, s in list(splits.items()) + [("BL2-ok", okw[m])]:
        med, lo, hi = MET.bootstrap_ci(e[s], "median")
        row = dict(method=name, m=m, split=sp, n=int(s.sum()), median=med, ci_lo=lo, ci_hi=hi,
                   q90=np.nanpercentile(e[s], 90), max=np.nanmax(e[s]), le1bp=np.nanmean(e[s] <= 1.0))
        if name != "BL2":
            pc = MET.paired_comparison(e[s], b[s])
            row.update(win=pc["win_rate_a_better"], p=pc["wilcoxon_p"], ratio=pc["median_speedup_x"])
        rows.append(row)
tb = pd.DataFrame(rows)
for (name, sp), g in tb[tb["p"].notna()].groupby(["method", "split"]):
    tb.loc[g.index, "p_holm"] = MET.holm_bonferroni(g["p"].values)
tb = tb.sort_values(["split", "m", "median"]); tb.to_csv(OUT / a.out, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
keep = tb["method"].isin(["BL2", "BL2+", "TAL-table"])
for sp in splits.keys() | {"BL2-ok"}:
    print(f"\n== {sp}")
    print(tb[keep & (tb["split"] == sp)].drop(columns="split").round(4).to_string(index=False))
