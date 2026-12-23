"""RQ4 (b): amortised calibration with the task-aligned lift.

Every weekly SPX date is recalibrated with the m-state amortised TAL (market-range
table; pure numpy lift engine) from the same starting points and bounds as the exact
calibration (spx_calibrate.py). Reported: the exact-pricer RMSE at the lift-calibrated
parameters vs the exact calibration (paired gap), parameter agreement, and the
per-date calibration speedup, timed with both engines in the same worker on every 6th
date. Also the per-smile engine speed (isolated, single process).
"""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, pandas as pd
from common import OUT, MKT_SPLIT, spx_calib, design_table
import market as M, rough_heston as RH
from spx_calibrate import calib, WLO, WHI, pf_frac

ap = argparse.ArgumentParser(); ap.add_argument("--m", type=int, default=4)
ap.add_argument("--workers", type=int, default=24); ap.add_argument("--tal", default="tal_mkt_design_ht.npy")
ap.add_argument("--time_every", type=int, default=6)
a = ap.parse_args()
TAB = design_table(a.tal, "mkt_design")


def pf_lift(mu, T, Kc):
    w, x = TAB(mu[0], T)[a.m]
    return RH.price(RH.HestonParams(*mu), T, Kc, mode="lift", lift=(w[0], x[0]))


def work(args):
    date, q, mu_old, timed = args
    inits = [mu_old] + M.market_inits(q)[:2]
    Ts, groups = M._groups(q)
    cl = calib(q, WLO, WHI, inits, price_fn=pf_lift)
    out = {"date": date, "mu_lift": cl["mu"], "time_lift": cl["time"], "nfev_lift": cl["nfev"],
           "rmse_lift_exact": M.rmse_bps(cl["mu"], groups, pf_frac), "timed": timed}
    if timed:
        ce = calib(q, WLO, WHI, inits)
        out.update(time_exact=ce["time"], nfev_exact=ce["nfev"])
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    C = spx_calib(); wq = M.weekly_quotes(); dates = [d for d in sorted(C) if d in wq]
    # per-smile engine speed (isolated)
    Kc = np.exp(np.linspace(-0.15, 0.10, 9)); sp = []
    for H in (0.08, 0.15, 0.25, 0.35, 0.45):
        p = RH.HestonParams(H=H, kappa=0.5, theta=0.2, nu=0.7, rho=-0.8, v0=0.02)
        w, x = TAB(H, 0.3)[a.m]
        tf = time.time(); [RH.price(p, 0.3, Kc, mode="frac") for _ in range(5)]; tf = (time.time() - tf) / 5
        tl = time.time(); [RH.price(p, 0.3, Kc, mode="lift", lift=(w[0], x[0])) for _ in range(5)]; tl = (time.time() - tl) / 5
        sp.append({"H": H, "frac_ms": 1e3 * tf, "lift_ms": 1e3 * tl, "speedup": tf / tl})
    sp = pd.DataFrame(sp); print(sp.round(2).to_string(index=False), flush=True)
    jobs = [(d, wq[d], C[d]["mu_old"], i % a.time_every == 0) for i, d in enumerate(dates)]
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(work, jobs, chunksize=1))
    res = {r["date"]: r for r in R}
    np.save(OUT / f"spx_amortized_m{a.m}.npy", {"res": res, "engine_speed": sp}, allow_pickle=True)
    re = np.array([C[d]["rmse"] for d in dates]); rl = np.array([res[d]["rmse_lift_exact"] for d in dates])
    gap = rl - re
    me = np.array([C[d]["mu"] for d in dates]); ml = np.array([res[d]["mu_lift"] for d in dates])
    tm = [res[d] for d in dates if res[d]["timed"]]
    spd = np.array([r["time_exact"] / r["time_lift"] for r in tm])
    post = np.array([d >= MKT_SPLIT for d in dates])
    print(f"{len(dates)} dates in {(time.time()-t0)/60:.1f} min; amortised TAL m={a.m}")
    print(f"exact-pricer RMSE at lift-calibrated params - exact calibration RMSE (bps): median {np.median(gap):.3f}, "
          f"median |gap| {np.median(np.abs(gap)):.3f}, q90 |gap| {np.percentile(np.abs(gap), 90):.3f}; "
          f"|gap| < 1bp on {np.mean(np.abs(gap) < 1):.3f} (pre-2019 {np.mean(np.abs(gap[~post]) < 1):.3f}, "
          f"post-2019 {np.mean(np.abs(gap[post]) < 1):.3f})")
    print("median |param diff| lift vs exact: " + " ".join(f"{n}={np.median(np.abs(ml[:, i] - me[:, i])):.4f}"
                                                         for i, n in enumerate(M.PNAMES)))
    print(f"per-date calibration speedup (timed subset n={len(spd)}): median {np.median(spd):.2f}x "
          f"[q10 {np.percentile(spd, 10):.2f}, q90 {np.percentile(spd, 90):.2f}]")
