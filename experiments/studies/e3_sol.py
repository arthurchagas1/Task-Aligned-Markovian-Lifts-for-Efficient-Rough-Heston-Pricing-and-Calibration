"""E3 (b): sensitivity-optimal lifts (SOL), built from the first-order problem only.

For every main configuration c and state budget m:
    min_{w, x}  (1/R) || B_c(x) w - y_c ||^2,
B_c(x)[r, j] = vega-scaled Laplace sensitivity of task-strike r at rate x_j, y_c = <g, K_H>
(e3_sens_grid.py; same tasks as the task-aligned lift). B_c(x) is a cubic spline in ln(xT)
of the 81-point grid. Variable projection: for given rates, the weights solve a linear least
squares problem, non-negative (SOL+, NNLS) or signed (SOL-signed, tiny ridge); the m log-rates
are optimised by L-BFGS-B + Nelder-Mead from kernel-rule starts (BL2, OL2+ nodes), geometric
starts, continuation from the (m-1) solution and random starts. No pricing is done here."""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, nnls
from studies_common import OUT, OUT2, benchmark

MS = [1, 2, 3, 4, 6]
Z = None


def load():
    global Z
    if Z is None:
        z = np.load(OUT2 / "e3_sens_rq2.npz")
        Z = {"u": z["u"], "B": z["B"], "y": z["y"]}
    return Z


def problem(c):
    z = load(); u = z["u"]
    Bc = np.nan_to_num(z["B"][c].reshape(-1, len(u)))                 # [R, NX]
    yc = np.nan_to_num(z["y"][c].reshape(-1))
    keep = np.abs(Bc).sum(1) > 0
    Bc, yc = Bc[keep], yc[keep]
    sp = CubicSpline(u, Bc.T, axis=0)
    return sp, yc, u[0], u[-1]


def make_obj(sp, yc, signed):
    R = len(yc)

    def weights(s):
        A = sp(np.sort(s)).T                                           # [R, m]
        if signed:
            G = A.T @ A; G = G + 1e-12 * np.trace(G) / len(s) * np.eye(len(s))
            w = np.linalg.solve(G, A.T @ yc)
        else:
            w, _ = nnls(A, yc, maxiter=50 * len(s))
        return w, A

    def f(s):
        w, A = weights(s)
        r = A @ w - yc
        return float(r @ r / R)
    return f, weights


def fit_config(args):
    c, H, T, rules = args
    sp, yc, lo, hi = problem(c)
    out = {}
    rng = np.random.default_rng(c)
    for signed in (False, True):
        f, weights = make_obj(sp, yc, signed)
        prev = None
        for m in MS:
            t0 = time.time()
            starts = []
            for key in ("BL2", "OL2+"):
                if key in rules[m]:
                    starts.append(np.log(np.clip(rules[m][key][1] * T, np.exp(lo), np.exp(hi))))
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
            out[("SOL-signed" if signed else "SOL+", m)] = {"w": w * 1.0, "x": np.exp(s) / T, "obj": best[0],
                                                             "seconds": time.time() - t0}
            prev = s
    return c, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    P, T = benchmark("rq2"); C = len(T)
    R = np.load(OUT / "rules_rq2.npy", allow_pickle=True).item()
    jobs = [(c, P[c, 0], T[c], {m: {k: R[c][m][k] for k in ("BL2", "OL2+") if k in R[c][m]} for m in MS})
            for c in range(C)]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for c, out in ex.map(fit_config, jobs, chunksize=1):
            res[c] = out
    D = {}
    for var in ("SOL+", "SOL-signed"):
        D[var] = {m: {"w": np.array([res[c][(var, m)]["w"] for c in range(C)]),
                      "x": np.array([res[c][(var, m)]["x"] for c in range(C)]),
                      "obj": np.array([res[c][(var, m)]["obj"] for c in range(C)]),
                      "seconds": np.array([res[c][(var, m)]["seconds"] for c in range(C)])} for m in MS}
        np.save(OUT2 / f"e3_{var.replace('+', 'pos').replace('-', '_')}.npy", D[var], allow_pickle=True)
    for var in D:
        for m in MS:
            d = D[var][m]
            print(f"{var:10s} m={m}: first-order RMS (bps) median {1e4*np.sqrt(np.median(d['obj'])):.4f}  "
                  f"neg-weight {np.mean((d['w'] < 0).any(1)):.2f}  CPU s/config median {np.median(d['seconds']):.1f}",
                  flush=True)
    print(f"done ({(time.time()-t0)/60:.1f} min)")
