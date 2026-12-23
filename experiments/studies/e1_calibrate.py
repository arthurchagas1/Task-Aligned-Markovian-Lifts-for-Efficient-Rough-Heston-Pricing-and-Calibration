"""E1 (b): end-to-end SPX calibration, amortised task-aligned lift vs amortised BL2 vs exact.

Every weekly SPX surface (646) is calibrated with
  exact     : fractional Adams (the engine of spx_calibrate.py),
  TAL{m}    : the amortised task-aligned lift (market design table, m states),
  BL2T{m}   : the amortised BL2 lift (BL2 rules on the SAME design grid, interpolated by
              the same scheme, studies_common.bl2_table 'corrD', the better of two BL2 tables),
for m = 2, 3, 4, from the same starting points and bounds, in the same worker one after
the other (so the timings share the machine load). For each run: calibrated parameters,
in-engine RMSE, exact-pricer RMSE at the calibrated parameters, wall time, number of
smile pricings, optimiser evaluations, non-finite model prices at the solution.

--synthetic: parameter recovery. Every 6th week, the market IVs are replaced by exact
model IVs at that week's exact calibration (true parameters); the optimiser starts from
the three market-informed starting points only (no warm start), for every engine.
Resumable: finished weeks are kept in the output file.
"""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from studies_common import OUT2, OUTX, MKT_TAL, bl2_table
from common import spx_calib, design_table
import market as M, rough_heston as RH
from spx_calibrate import calib, WLO, WHI, pf_frac

MS = (2, 3, 4)
_TAB = {}
_BL2D = {}


def tables():
    if not _TAB:
        _TAB["TAL"] = design_table(MKT_TAL, "mkt_design")
        _TAB["BL2T"] = bl2_table("mkt_design", "corrD")
    return _TAB


class Engine:
    """price_fn(mu, T, Kc) with a call counter."""
    def __init__(self, name):
        self.name, self.calls = name, 0
        if name != "exact":
            self.kind, self.m = name[:-1], int(name[-1])

    def __call__(self, mu, T, Kc):
        self.calls += 1
        if self.name == "exact":
            return pf_frac(mu, T, Kc)
        if self.kind == "BL2D":                       # BL2 recomputed at every new (H, T), no table
            import kernel_rules as KR
            key = (round(float(mu[0]), 12), round(float(T), 12))
            if key not in _BL2D:
                _BL2D[key] = KR.bb_rule(float(mu[0]), self.m, float(T), "BL2")
            w, x = _BL2D[key]
            with np.errstate(all="ignore"):          # the authors' code can leave a numpy error callback set on timeout
                return RH.price(RH.HestonParams(*mu), T, Kc, mode="lift", lift=(w, x))
        w, x = tables()[self.kind](mu[0], T)[self.m]
        return RH.price(RH.HestonParams(*mu), T, Kc, mode="lift", lift=(w[0], x[0]))


ENGINES = ["exact"] + [f"{k}{m}" for m in MS for k in ("TAL", "BL2T")]


def run_week(args):
    date, q, inits, mu_true, engines, stored_exact = args
    tables()
    Ts, groups = M._groups(q)
    out = {"date": date}
    for name in engines:
        _BL2D.clear()
        if name == "exact" and stored_exact is not None:
            # deterministic: identical to spx_calibrate.py (same engine, inits, bounds); verified bit-exact
            out[name] = {"mu": stored_exact["mu"], "rmse_engine": stored_exact["rmse"], "rmse_exact": stored_exact["rmse"],
                         "time": np.nan, "nfev": stored_exact["nfev"], "pricings": np.nan, "nonfinite": np.nan,
                         "reused": True}
            continue
        eng = Engine(name)
        try:
            cl = calib(q, WLO, WHI, inits, price_fn=eng)
        except Exception as ex:                       # recorded as a calibration failure
            out[name] = {"failed": repr(ex)[:200], "time": np.nan, "pricings": eng.calls}
            continue
        mi = M.model_iv(cl["mu"], groups, eng)
        nonfin = float(np.mean(~np.isfinite(np.concatenate([mi[T] for T in groups]))))
        rec = {"mu": cl["mu"], "rmse_engine": cl["rmse"], "time": cl["time"], "nfev": cl["nfev"],
               "pricings": eng.calls, "nonfinite": nonfin}
        if name.startswith("BL2D"):
            rec["rules_built"] = len(_BL2D)
        if name == "exact":
            rec["rmse_exact"] = cl["rmse"]
        else:
            rec["rmse_exact"] = M.rmse_bps(cl["mu"], groups, pf_frac)
        out[name] = rec
    if mu_true is not None:
        out["mu_true"] = mu_true
    return out


def synthetic_quotes(q, mu):
    """market quote grid of the week, IVs replaced by exact model IVs at mu."""
    Ts, groups = M._groups(q)
    mi = M.model_iv(mu, groups, pf_frac)
    q = q.copy()
    q["iv"] = np.concatenate([mi[T] for T in Ts])
    return q[np.isfinite(q["iv"]) & (q["iv"] > 0.01)].reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--engines", default=",".join(ENGINES)); ap.add_argument("--tag", default="")
    ap.add_argument("--subset_every", type=int, default=1, help="real data: every k-th week only")
    ap.add_argument("--dates", default="", help="comma-separated weeks (overrides the subsets)")
    ap.add_argument("--exact_every", type=int, default=1,
                    help="real data: run (and time) the exact calibration every k-th week, reuse the stored one elsewhere")
    a = ap.parse_args()
    engines = a.engines.split(",")
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.time()
    C = spx_calib(); wq = M.weekly_quotes(); dates = [d for d in sorted(C) if d in wq]
    if a.synthetic:
        dates = dates[::a.every]
    elif a.subset_every > 1:
        dates = dates[::a.subset_every]
    if a.dates:
        dates = [d for d in a.dates.split(",") if d in C]
    if a.limit:
        dates = dates[:a.limit]
    path = OUTX / f"e1_calib{'_synthetic' if a.synthetic else ''}{a.tag}.npy"
    res = np.load(path, allow_pickle=True).item() if path.exists() else {}
    jobs = []
    for d in dates:
        if d in res:
            continue
        if a.synthetic:
            q = synthetic_quotes(wq[d], C[d]["mu"])
            jobs.append((d, q, M.market_inits(q)[:3], C[d]["mu"], engines, None))
        else:
            k = dates.index(d)
            jobs.append((d, wq[d], [C[d]["mu_old"]] + M.market_inits(wq[d])[:2], None, engines,
                         None if k % a.exact_every == 0 else C[d]))
    print(f"{len(dates)} weeks, {len(jobs)} to run ({len(res)} done); engines {engines}; "
          f"quotes built in {time.time()-t0:.0f}s", flush=True)
    tables()                                     # built once here; workers inherit them (no concurrent file writes)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_week, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result(); res[r["date"]] = r
            np.save(path, res, allow_pickle=True)
            if i % 10 == 9 or i == len(jobs) - 1:
                print(f"  {i+1}/{len(jobs)} weeks ({(time.time()-t0)/60:.0f} min)", flush=True)
    np.save(path, res, allow_pickle=True)
    print(f"done ({(time.time()-t0)/60:.1f} min)")
