"""E1 (a): per-smile accuracy of amortised BL2 tables on all SPX smiles (same market
(H, log T) design as the amortised task-aligned lift), against the certified reference.
Compares BL2 computed at each smile (direct), BL2 tables (corrD / lin) and the
task-aligned table. Worst-strike IV error per date (worst maturity), bps."""
import time
import numpy as np, pandas as pd
from studies_common import OUT, OUT2, OUTX, MKT_TAL, bl2_table
from common import spx_smiles, design_table
import gpu_pricer as G

dev = G.default_device(); t0 = time.time()
S = spx_smiles(); P, T, K = S["P"], S["T"], S["K"]; n = len(T)
dates = S["date"]; udates = np.unique(dates)
Z = np.load(OUT / "ref_certified_spx.npz")
cert = Z["mask"] & (Z["u_frac"] <= 1.0)
ref = np.where(cert, Z["ref_iv"], np.nan)
COS, LL = int(Z["cos"]), float(Z["L"])
Nh = G.default_N(G.as_t(P, dev), G.as_t(T, dev), COS, LL).cpu().numpy(); order = np.argsort(Nh)
ev = np.load(OUT / "eval_spx.npy", allow_pickle=True).item()


def price_iv(W, X):
    out = np.full(K.shape, np.nan)
    for s in range(0, n, 50):
        b = order[s:s + 50]
        out[b] = G.price_batch(P[b], T[b], K[b], mode="lift", w=W[b], x=X[b], N=2 * int(Nh[b].max()),
                               cos_N=COS, L=LL, device=dev).cpu().numpy()
    return G.otm_iv(out, K, T)


tabs = {"BL2-table corrD": bl2_table("mkt_design", "corrD")(P[:, 0], T),
        "BL2-table lin": bl2_table("mkt_design", "lin")(P[:, 0], T),
        "TAL-table": design_table(MKT_TAL, "mkt_design")(P[:, 0], T)}
rows, E = [], {}
for m in (1, 2, 3, 4):
    for name in ("BL2", "TAL-table"):
        E[(name + (" (stored)" if name == "BL2" else " (stored)"), m)] = ev["E_date"][(name, m)]
    for name, tab in tabs.items():
        W, X = tab[m]
        es = np.nanmax(1e4 * np.abs(price_iv(W, X) - ref), 1)
        E[(name, m)] = np.array([np.nanmax(es[dates == d]) for d in udates])
        print(f"m={m} {name} ({time.time()-t0:.0f}s)", flush=True)
    for (name, mm), e in E.items():
        if mm == m:
            rows.append({"method": name, "m": m, "median": np.nanmedian(e), "q90": np.nanpercentile(e, 90),
                         "frac<=1bp": np.nanmean(e <= 1), "neg_w_frac": np.nan})
for name, tab in tabs.items():
    for m in (1, 2, 3, 4):
        for r in rows:
            if r["method"] == name and r["m"] == m:
                r["neg_w_frac"] = np.mean((tab[m][0] < 0).any(1))
np.save(OUTX / "e1_table_check.npy", E, allow_pickle=True)
df = pd.DataFrame(rows); print(df.round(4).to_string(index=False))
df.to_csv(OUTX / "e1_table_check.csv", index=False)
