"""Warm start for RQ4(a): weekly rough-Heston calibration of every SPX surface with the
earlier, narrower parameter bounds (market.BLO / market.BHI), fractional-Adams pricer,
2 restarts, 70 function evaluations. Writes results/spx_calib_paperbounds.npz with one
record per week: date, mu_frac, rmse_frac. Requires the licensed SPX panel."""
import argparse, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import OUT
import market as M, rough_heston as RH


def pf_frac(mu, T, Kc):
    return RH.price(RH.HestonParams(*mu), T, Kc, mode="frac")


def work(args):
    date, quotes = args
    c = M.calibrate(quotes, pf_frac, n_restarts=2, max_nfev=70)
    return {"date": date, "mu_frac": c["mu"], "rmse_frac": c["rmse"], "time_frac": c["time"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    t0 = time.time(); wq = M.weekly_quotes()
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(work, list(wq.items()), chunksize=1))
    np.savez(OUT / "spx_calib_paperbounds.npz", R=np.array(R, dtype=object))
    print(f"{len(R)} weeks calibrated in {(time.time() - t0) / 60:.1f} min; "
          f"median RMSE {np.median([r['rmse_frac'] for r in R]):.1f} bps")
