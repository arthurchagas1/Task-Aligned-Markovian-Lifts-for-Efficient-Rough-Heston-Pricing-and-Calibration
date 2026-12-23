"""E1 (c): summary of the end-to-end calibration (e1_calib.npy, e1_calib_synthetic.npy)."""
import re
import numpy as np, pandas as pd
from studies_common import OUT, OUT2, OUTX, SOL_START
from common import MKT_SPLIT
from spx_calibrate import WLO, WHI
import market as M

ENG = ["exact", "TAL2", "BL2T2", "TAL3", "BL2T3", "TAL4", "BL2T4"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def real():
    R = np.load(OUTX / "e1_calib.npy", allow_pickle=True).item()
    d = sorted(R); print(f"real data: {len(d)} weeks")
    ex = {k: np.array([R[w]["exact"][k] for w in d]) for k in ("mu", "rmse_exact", "time")}
    post = np.array([w >= MKT_SPLIT for w in d]); highH = ex["mu"][:, 0] >= 0.45
    rows = []
    for e in ENG:
        g = {k: np.array([R[w][e][k] for w in d]) for k in ("mu", "rmse_exact", "rmse_engine", "time", "pricings",
                                                                "nfev", "nonfinite")}
        gap = g["rmse_exact"] - ex["rmse_exact"]
        rg = WHI - WLO; atb = ((g["mu"] - WLO) / rg < 0.005) | ((WHI - g["mu"]) / rg < 0.005)
        tm = np.isfinite(ex["time"])                    # weeks where the exact calibration was run and timed
        row = {"engine": e, "n_timed": int(tm.sum()), "time_med_s": np.median(g["time"][tm]),
               "time_q90_s": np.percentile(g["time"][tm], 90),
               "speedup_vs_exact_med": np.median(ex["time"][tm] / g["time"][tm]),
               "speedup_q10": np.percentile(ex["time"][tm] / g["time"][tm], 10),
               "speedup_q90": np.percentile(ex["time"][tm] / g["time"][tm], 90),
               "ms_per_smile_pricing": 1e3 * np.median(g["time"][tm] / g["pricings"][tm]),
               "pricings_med": np.median(g["pricings"][tm]),
               "RMSE_exact_med": np.median(g["rmse_exact"]), "gap_med": np.median(gap),
               "|gap|_med": np.median(np.abs(gap)), "|gap|_q90": np.percentile(np.abs(gap), 90),
               "|gap|<1bp": np.mean(np.abs(gap) < 1), "gap>5bp": np.mean(gap > 5),
               "gap>5bp_H>=.45": np.mean(gap[highH] > 5), "gap>5bp_H<.45": np.mean(gap[~highH] > 5),
               "|gap|<1bp_post2019": np.mean(np.abs(gap[post]) < 1),
               "engine_vs_exact_RMSE_med": np.median(np.abs(g["rmse_engine"] - g["rmse_exact"])),
               "nonfinite_at_solution": np.nanmean(np.where(np.isfinite(g["nonfinite"]), g["nonfinite"] > 0, np.nan)), "any_param_at_bound": np.mean(atb.any(1))}
        for i, n in enumerate(M.PNAMES):
            row[f"|d{n}|_med"] = np.median(np.abs(g["mu"][:, i] - ex["mu"][:, i]))
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(OUTX / "e1_summary_real.csv", index=False)
    print(df.round(4).T.to_string())
    print(f"weeks with exact H >= 0.45: {highH.mean():.3f}")


def synthetic():
    p = OUT2 / "e1_calib_synthetic.npy"
    if not p.exists():
        return
    R = np.load(p, allow_pickle=True).item()
    if SOL_START:                              # only the task-aligned engines were rerun; exact and BL2 table unchanged
        Rn = np.load(OUTX / "e1_calib_synthetic.npy", allow_pickle=True).item()
        R = {w: {**R[w], **{k: v for k, v in Rn[w].items() if k.startswith("TAL")}} for w in R if w in Rn}; d = sorted(R); print(f"\nsynthetic recovery: {len(d)} weeks")
    mt = np.array([R[w]["mu_true"] for w in d])
    rows = []
    for e in ENG:
        mu = np.array([R[w][e]["mu"] for w in d]); rm = np.array([R[w][e]["rmse_exact"] for w in d])
        tm = np.array([R[w][e]["time"] for w in d])
        err = np.abs(mu - mt); rel = err / np.maximum(np.abs(mt), 1e-12)
        row = {"engine": e, "RMSE_exact_med": np.median(rm), "RMSE_exact_q90": np.percentile(rm, 90),
               "fit<1bp": np.mean(rm < 1), "time_med_s": np.median(tm)}
        for i, n in enumerate(M.PNAMES):
            row[f"|d{n}|_med"] = np.median(err[:, i]); row[f"rel_d{n}_q90"] = np.percentile(rel[:, i], 90)
        row["H,rho,v0 within 1%/0.01"] = np.mean((err[:, 0] < 0.01) & (rel[:, 4] < 0.01) & (rel[:, 5] < 0.01))
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(OUTX / "e1_summary_synthetic.csv", index=False)
    print(df.round(4).T.to_string())


def offline():
    secs = 0
    for f in ("tal_mkt_design_ht.log", "tal_mkt_design_ht_signed.log"):
        for line in open(OUT / f):
            g = re.search(r"\((\d+)s\)$", line.strip())
            if g and "init=" in line:
                secs += int(g.group(1))
    R = np.load(OUT / "rules_mkt_design.npy", allow_pickle=True).item()
    tb = {m: sum(R[c][m]["t_BL2"] for c in R) for m in (2, 3, 4)}
    print(f"\noffline: task-aligned market table = {secs/3600:.2f} GPU h of fits (m=1..4, positive + signed; "
          f"task reference prices extra); BL2 table = BL2 rules on the same {len(R)} cells, CPU s "
          + ", ".join(f"m={m}: {v:.0f}" for m, v in tb.items()))


if __name__ == "__main__":
    real(); synthetic(); offline()
