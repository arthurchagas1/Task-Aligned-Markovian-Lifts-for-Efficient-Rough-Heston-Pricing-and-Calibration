"""RQ4(a): weekly rough-Heston recalibration of the SPX surfaces with widened bounds, and
an H profile.

(1) every weekly date, widened bounds (WLO, WHI), warm-started from the calibration with
    the earlier, narrower bounds (results/spx_calib_paperbounds.npz, produced by
    spx_calibrate_paperbounds.py), so the new fit is never worse;
(2) is H identified? -> profile the calibration RMSE over a grid of fixed H values on
    every 6th week.
Engine: the fractional-Adams pricer (rough_heston.price, mode='frac').
Outputs results/spx_calib_wide.npy and spx_profile.npy (+ summary in the log).
Requires the licensed SPX panel (see DATA_AVAILABILITY.md)."""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from common import OUT, ROOT
import market as M, rough_heston as RH

WLO = np.array([0.01, 0.01, 0.005, 0.05, -0.99, 0.005])
WHI = np.array([0.499, 10.0, 1.000, 2.50, -0.05, 0.500])
H_GRID = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.499]
PROFILE_EVERY = 6


def pf_frac(mu, T, Kc):
    return RH.price(RH.HestonParams(*mu), T, Kc, mode="frac")


def calib(quotes, lo, hi, inits, fixed_H=None, max_nfev=70, price_fn=None):
    """market.calibrate with explicit bounds, optionally H fixed and another engine."""
    price_fn = price_fn or pf_frac
    from scipy.optimize import least_squares
    Ts, groups = M._groups(quotes)
    free = np.ones(6, bool)
    if fixed_H is not None:
        free[0] = False

    def unpack(z):
        mu = np.empty(6); mu[free] = lo[free] + (hi - lo)[free] / (1.0 + np.exp(-z))
        if fixed_H is not None:
            mu[0] = fixed_H
        return mu

    def pack(mu):
        u = np.clip((np.asarray(mu) - lo) / (hi - lo), 1e-3, 1 - 1e-3)
        return np.log(u / (1 - u))[free]

    def resid(z):
        mi = M.model_iv(unpack(z), groups, price_fn)
        r = []
        for T, g in groups.items():
            w = np.sqrt(g["vega"].values); w = w / w.mean()
            r.append(w * (mi[T] - g["iv"].values))
        r = np.concatenate(r); r[~np.isfinite(r)] = 1.0
        return r

    t0 = time.time(); best = None; nfev = 0
    for mu0 in inits:
        mu0 = np.clip(np.asarray(mu0, float), lo + 1e-4 * (hi - lo), hi - 1e-4 * (hi - lo))
        if fixed_H is not None:
            mu0[0] = fixed_H
        sol = least_squares(resid, pack(mu0), max_nfev=max_nfev, diff_step=3e-2)
        nfev += sol.nfev
        mu = unpack(sol.x); r = M.rmse_bps(mu, groups, price_fn)
        if best is None or r < best[1]:
            best = (mu, r)
    return {"mu": best[0], "rmse": best[1], "nfev": nfev, "time": time.time() - t0}


def w_full(args):
    date, q, mu_old = args
    inits = [mu_old] + M.market_inits(q)[:2]
    out = calib(q, WLO, WHI, inits)
    out["date"] = date
    return out


def w_prof(args):
    date, q, mu_new, mu_old, H = args
    out = calib(q, WLO, WHI, [mu_new, mu_old], fixed_H=H)
    return date, H, out["rmse"], out["mu"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--skip_profile", action="store_true")
    ap.add_argument("--profile_only", action="store_true", help="reuse spx_calib_wide.npy, run only the H profile (resumable)")
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    wq = M.weekly_quotes(); dates = list(wq)
    old = {r["date"]: r for r in np.load(OUT / "spx_calib_paperbounds.npz", allow_pickle=True)["R"]}
    dates = [d for d in dates if d in old]
    if a.limit:
        dates = dates[:a.limit]
    print(f"{len(dates)} weekly dates ({dates[0]}..{dates[-1]}), quotes built in {time.time()-t0:.0f}s", flush=True)

    # (1) all weeks, widened bounds, warm start from the narrower-bounds solution
    fpath = OUT / f"spx_calib_wide{'_test' if a.limit else ''}.npy"
    t1 = time.time()
    if a.profile_only:
        res = np.load(fpath, allow_pickle=True).item()
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            R = list(ex.map(w_full, [(d, wq[d], old[d]["mu_frac"]) for d in dates], chunksize=1))
        res = {r["date"]: {**r, "mu_old": old[r["date"]]["mu_frac"], "rmse_old": old[r["date"]]["rmse_frac"]} for r in R}
        np.save(fpath, res, allow_pickle=True)
    mu_n = np.array([res[d]["mu"] for d in dates]); mu_o = np.array([res[d]["mu_old"] for d in dates])
    rn = np.array([res[d]["rmse"] for d in dates]); ro = np.array([res[d]["rmse_old"] for d in dates])
    print(f"(1) widened-bounds calibration: {len(dates)} dates in {(time.time()-t1)/60:.1f} min", flush=True)
    print(f"    RMSE bps median old {np.median(ro):.1f} -> new {np.median(rn):.1f}; median improvement "
          f"{np.median(ro - rn):.2f} bps; new <= old on {np.mean(rn <= ro + 1e-6):.2f}", flush=True)
    for lab, mu, lo, hi in (("old (paper bounds)", mu_o, M.BLO, M.BHI), ("new (wide bounds)", mu_n, WLO, WHI)):
        rg = hi - lo; atl = (mu - lo) / rg < 0.005; ath = (hi - mu) / rg < 0.005
        print(f"    {lab}: any param at bound {np.mean((atl | ath).any(1)):.2f}; " +
              " ".join(f"{n}:lo{atl[:, i].mean():.2f}/hi{ath[:, i].mean():.2f}" for i, n in enumerate(M.PNAMES)), flush=True)
        print(f"      median [q05,q95]: " + " ".join(
            f"{n}={np.median(mu[:, i]):.3f}[{np.percentile(mu[:, i], 5):.3f},{np.percentile(mu[:, i], 95):.3f}]"
            for i, n in enumerate(M.PNAMES)) + f" kappa*theta={np.median(mu[:, 1] * mu[:, 2]):.4f}", flush=True)
    if a.skip_profile:
        raise SystemExit

    # (2) H profile on every 6th week
    sub = dates[::PROFILE_EVERY]
    ppath = OUT / f"spx_profile{'_test' if a.limit else ''}.npy"
    prof = np.load(ppath, allow_pickle=True).item()["profile"] if ppath.exists() else {}
    jobs = [(d, wq[d], res[d]["mu"], res[d]["mu_old"], H) for d in sub for H in H_GRID
            if not (d in prof and H in prof[d])]
    print(f"(2) H profile: {len(jobs)} (date, H) jobs to run ({sum(len(v) for v in prof.values())} cached)", flush=True)
    t2 = time.time()
    save = lambda: np.save(ppath, {"H_grid": H_GRID, "profile": prof,
                                   "free": {d: (res[d]["mu"][0], res[d]["rmse"]) for d in sub}}, allow_pickle=True)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(w_prof, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            d, H, r, mu = f.result()
            prof.setdefault(d, {})[H] = (r, mu)
            if i % 50 == 49:
                save(); print(f"    {i+1}/{len(jobs)} profile fits ({(time.time()-t2)/60:.0f} min)", flush=True)
    save()
    Rm = np.array([[prof[d][H][0] for H in H_GRID] for d in sub])            # [dates, H]
    best = np.array([min(Rm[i].min(), res[d]["rmse"]) for i, d in enumerate(sub)])
    print(f"(2) H profile: {len(sub)} dates x {len(H_GRID)} H in {(time.time()-t2)/60:.1f} min", flush=True)
    for j, H in enumerate(H_GRID):
        dlt = Rm[:, j] - best
        print(f"    H={H:<5}: RMSE - best, median {np.median(dlt):6.2f} bps, q90 {np.percentile(dlt, 90):6.2f}; "
              f"within 1 bp of best on {np.mean(dlt <= 1.0):.2f} of dates", flush=True)
    print(f"done ({(time.time()-t0)/60:.1f} min)")
