"""Sensitivity-optimal lift (SOL, positive weights) of every configuration / design cell:
    min_{w >= 0, x > 0} || B_c(x) w - y_c ||^2    (Appendix B.2, first-order problem)
from sens_{bench}.npz (same code as e3_sol.py: cubic spline of B in ln(xT), NNLS weights,
L-BFGS-B + Nelder-Mead over the log-rates from kernel-rule, geometric, continuation and random
starts). Output sol_{bench}.npy = {m: {"w", "x", "obj", "seconds"}} (tal_fit --init_file format)."""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, nnls
from sol_common import OUT, OUT3, BENCH, benchmark

Z = {}


def problem(bench, c):
    if bench not in Z:
        z = np.load(OUT3 / f"sens_{bench}.npz"); Z[bench] = {"u": z["u"], "B": z["B"], "y": z["y"]}
    z = Z[bench]; u = z["u"]
    Bc = np.nan_to_num(z["B"][c].reshape(-1, len(u))); yc = np.nan_to_num(z["y"][c].reshape(-1))
    keep = np.abs(Bc).sum(1) > 0
    return CubicSpline(u, Bc[keep].T, axis=0), yc[keep], u[0], u[-1]


def fit_cell(args):
    bench, c, T, rules, ms = args
    sp, yc, lo, hi = problem(bench, c)
    R = max(len(yc), 1)
    rng = np.random.default_rng(c)

    def weights(s):
        A = sp(np.sort(s)).T
        w, _ = nnls(A, yc, maxiter=50 * len(s))
        return w, A

    def f(s):
        w, A = weights(s); r = A @ w - yc
        return float(r @ r / R)
    out, prev = {}, None
    for m in ms:
        t0 = time.time(); starts = []
        for key in ("BL2", "OL2+"):
            xr = rules.get(m, {}).get(key)
            if xr is not None and np.all(np.isfinite(xr)) and np.all(xr > 0):
                starts.append(np.log(np.clip(xr * T, np.exp(lo), np.exp(hi))))
        for span in (2.0, 4.0, 6.0):
            starts.append(np.log(np.geomspace(0.5, 0.5 * 10 ** (span if m > 1 else 0), m)))
        if prev is not None:
            k = m - len(prev)
            starts.append(np.concatenate([prev, prev[-1] + np.log(6.0) * np.arange(1, k + 1)]))
            starts.append(np.concatenate([prev[0] - np.log(8.0) * np.arange(k, 0, -1), prev]))
        for _ in range(4):
            starts.append(np.sort(rng.uniform(np.log(0.1), np.log(1e5), m)))
        best = None
        for s0 in starts:
            s0 = np.clip(np.sort(s0), lo + 1e-6, hi - 1e-6)
            r1 = minimize(f, s0, method="L-BFGS-B", bounds=[(lo, hi)] * m,
                          options=dict(maxiter=500, ftol=1e-15, gtol=1e-12))
            r2 = minimize(lambda s: f(np.clip(s, lo, hi)), r1.x, method="Nelder-Mead",
                          options=dict(maxiter=1500 * m, xatol=1e-8, fatol=1e-18))
            s, v = (np.clip(r2.x, lo, hi), r2.fun) if r2.fun < r1.fun else (r1.x, r1.fun)
            if best is None or v < best[0]:
                best = (v, np.sort(s))
        s = best[1]; w, _ = weights(s)
        w = np.where(w > 0, w, 1e-12 * max(w.max(), 1e-12))          # zero weights -> tiny (log-parametrised fit)
        out[m] = {"w": w, "x": np.exp(s) / T, "obj": best[0], "seconds": time.time() - t0}
        prev = s
    return c, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); ms = BENCH[a.bench]["ms"]
    P, T = benchmark(a.bench); C = np.load(OUT3 / f"sens_{a.bench}.npz")["y"].shape[0]
    Rl = np.load(OUT / f"rules_{a.bench}.npy", allow_pickle=True).item()
    jobs = [(a.bench, c, T[c], {m: {k: np.asarray(Rl[c][m][k][1], float) for k in ("BL2", "OL2+")
                                    if m in Rl[c] and k in Rl[c][m]} for m in ms}, ms) for c in range(C)]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for c, out in ex.map(fit_cell, jobs, chunksize=1):
            res[c] = out
    D = {m: {k: np.array([res[c][m][k] for c in range(C)]) for k in ("w", "x", "obj", "seconds")} for m in ms}
    np.save(OUT3 / f"sol_{a.bench}.npy", D, allow_pickle=True)
    for m in ms:
        print(f"SOL+ {a.bench} m={m}: first-order RMS (bps) median {1e4*np.sqrt(np.median(D[m]['obj'])):.4f}  "
              f"CPU s/cell median {np.median(D[m]['seconds']):.1f}", flush=True)
    print(f"done ({(time.time()-t0)/60:.1f} min)")
