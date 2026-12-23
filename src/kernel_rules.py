r"""Kernel-level Markovian-lift rules on [0,T] with exact (closed-form) L2 error.

For the fractional kernel K(t) = t^{alpha-1}/Gamma(alpha), alpha = H + 1/2, and an
SOE  K_m(t) = sum_j w_j e^{-x_j t}:

    ||K - K_m||^2_{L2(0,T)} = T^{2H}/(2H Gamma(alpha)^2)
                              - 2 sum_j w_j x_j^{-alpha} P(alpha, x_j T)
                              + sum_{ij} w_i w_j (1 - e^{-(x_i+x_j)T})/(x_i+x_j),

with P the regularised lower incomplete gamma function (cf. Bayer & Breneis 2023,
QF, Prop. 2.11). For fixed nodes the optimal weights solve a quadratic programme;
we solve it exactly with or without the non-negativity constraint (NNLS on the
Cholesky factor), i.e. *variable projection*: only the m nodes are optimised.

Rules provided
  * ``ol2_rule(H,m,T, positive=True)``: our exact-L2 optimal rule (multi-start +
    continuation in m), positive weights by default (admissible lifted model).
  * ``bb_rule(H,m,T, mode)``: the authors' reference implementation of Bayer &
    Breneis (BL2 = ``european_rule``, OL2, AE) loaded from external/ (not vendored).
  * ``bl2_plus(H,m,T)``: BL2 nodes with NNLS (non-negative) weights.
  * ``sinc_rule(H,T)``: dense, exponentially convergent quadrature of the
    Laplace representation (x = e^s, midpoint rule in s, plus a node at x=0 for
    the lower tail). Used as an independent high-accuracy reference kernel.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import gamma, gammainc

ROOT = Path(__file__).resolve().parents[1]
BB_REPO = Path(os.environ.get("BB_REPO", ROOT / "external" / "bb_approximations"))


# --------------------------------------------------------------------------
# exact L2 pieces
# --------------------------------------------------------------------------
def k_norm2(H, T):
    a = H + 0.5
    return T ** (2 * H) / (2 * H * gamma(a) ** 2)


def _b_vec(H, T, x):
    """b_j = int_0^T K(t) e^{-x_j t} dt = x^{-a} P(a, xT); x=0 -> T^a/Gamma(a+1)."""
    a = H + 0.5
    x = np.asarray(x, float)
    out = np.empty_like(x)
    z = x < 1e-12
    out[z] = T ** a / gamma(a + 1)
    xz = x[~z]
    out[~z] = xz ** (-a) * gammainc(a, xz * T)
    return out


def _G_mat(T, x):
    """G_ij = int_0^T e^{-(x_i+x_j)t} dt."""
    s = np.asarray(x, float)[:, None] + np.asarray(x, float)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        G = np.where(s * T < 1e-10, T - 0.5 * s * T * T, -np.expm1(-s * T) / s)
    return G


def l2_err2(H, T, w, x):
    """Exact squared L2 error on [0,T]."""
    w = np.asarray(w, float)
    return k_norm2(H, T) - 2 * w @ _b_vec(H, T, x) + w @ _G_mat(T, x) @ w


def rel_l2(H, T, w, x):
    return float(np.sqrt(max(l2_err2(H, T, w, x), 0.0) / k_norm2(H, T)))


def opt_weights(H, T, x, positive=True, ridge=1e-13):
    """Optimal weights for given nodes (exact QP). Returns (w, err2)."""
    x = np.asarray(x, float)
    G = _G_mat(T, x); b = _b_vec(H, T, x)
    G = G + ridge * np.trace(G) / len(x) * np.eye(len(x))
    if not positive:
        w = np.linalg.solve(G, b)
    else:
        try:
            R = np.linalg.cholesky(G).T            # G = R^T R
        except np.linalg.LinAlgError:
            ev, V = np.linalg.eigh(G); ev = np.clip(ev, 1e-300, None)
            R = (V * np.sqrt(ev)).T
        y = np.linalg.solve(R.T, b)                # min |R w - y|^2  <=>  w'Gw - 2 b'w
        w, _ = nnls(R, y, maxiter=50 * len(x))
    return w, l2_err2(H, T, w, x)


# --------------------------------------------------------------------------
# our exact-L2 rule (variable projection over log-nodes)
# --------------------------------------------------------------------------
def _vp_obj(H, T, positive):
    kn = k_norm2(H, T)

    def f(s):
        x = np.exp(np.sort(s))
        _, e2 = opt_weights(H, T, x, positive)
        return max(e2, 0.0) / kn
    return f


def ol2_rule(H, m, T, positive=True, x_max=None, n_starts=6, seed=0, prev=None):
    """Exact relative-L2-optimal SOE with m nodes (positive weights by default).

    ``x_max`` optionally bounds the nodes (BL2-style); ``prev`` = (w,x) of the
    (m-1)-rule for continuation. Returns (w, x) sorted by x."""
    rng = np.random.default_rng(seed)
    f = _vp_obj(H, T, positive)
    lo = np.log(1e-4 / T)
    hi = np.log(x_max) if x_max is not None else np.log(1e9 / T)
    starts = []
    for span in (2.0, 4.0, 6.0, 8.0):
        starts.append(np.log(np.geomspace(0.5 / T, 0.5 / T * 10 ** (span * (m - 1) / max(m - 1, 1) if m > 1 else 0), m)))
    if prev is not None:
        xp = np.sort(np.asarray(prev[1], float))
        starts.append(np.log(np.concatenate([xp, [xp[-1] * 8.0]])))
        starts.append(np.log(np.concatenate([[max(xp[0] / 8.0, 1e-3 / T)], xp])))
    while len(starts) < n_starts + 2:
        starts.append(np.sort(rng.uniform(np.log(0.1 / T), np.log(1e5 / T), m)))
    best = None
    for s0 in starts:
        s0 = np.clip(s0, lo + 1e-6, hi - 1e-6)
        r = minimize(f, s0, method="L-BFGS-B", bounds=[(lo, hi)] * m,
                     options=dict(maxiter=2000, ftol=1e-15, gtol=1e-12))
        r2 = minimize(f, r.x, method="Nelder-Mead",
                      options=dict(maxiter=4000 * m, xatol=1e-9, fatol=1e-16))
        s = r2.x if r2.fun < r.fun else r.x
        val = min(r.fun, r2.fun)
        if best is None or val < best[0]:
            best = (val, s)
    x = np.exp(np.sort(np.clip(best[1], lo, hi)))
    w, _ = opt_weights(H, T, x, positive)
    return w, x


def ol2_path(H, m_max, T, positive=True, **kw):
    """Rules for m = 1..m_max using continuation. Returns {m: (w, x)}."""
    out, prev = {}, None
    for m in range(1, m_max + 1):
        out[m] = ol2_rule(H, m, T, positive=positive, prev=prev, **kw)
        prev = out[m]
    return out


# --------------------------------------------------------------------------
# authors' reference rules (Bayer & Breneis), loaded from external/
# --------------------------------------------------------------------------
_RK = None


def _load_bb():
    global _RK
    if _RK is None:
        for name in ("orthopy", "quadpy", "mlfr"):      # unused by the rules we call
            if name not in sys.modules:
                mod = types.ModuleType(name); mod.mittag_leffler = None; sys.modules[name] = mod
        spec = importlib.util.spec_from_file_location("bb_RoughKernel", BB_REPO / "RoughKernel.py")
        RK = importlib.util.module_from_spec(spec)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec.loader.exec_module(RK)
        _RK = RK
    return _RK


def bb_rule(H, m, T, mode="BL2"):
    """Authors' rule, robust. Returns (w, x) sorted by x (see bb_rule_info)."""
    w, x, _ = bb_rule_info(H, m, T, mode)
    return w, x


BB_TIMEOUT = float(os.environ.get("BB_TIMEOUT", 30.0))   # s; a normal call takes < 1.5 s (m <= 6)
_BB_FAIL = {}                                              # (mode, H, T) -> smallest m that failed/hung


class _BBTimeout(Exception):
    pass


def _with_timeout(fn, sec):
    """Run fn() with a SIGALRM wall-clock limit (main thread of a process only)."""
    import signal, threading
    if not sec or not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        return fn()

    def _h(signum, frame):
        raise _BBTimeout()
    old = signal.signal(signal.SIGALRM, _h)
    signal.setitimer(signal.ITIMER_REAL, sec)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def bb_rule_info(H, m, T, mode="BL2"):
    """Authors' rule with a documented fallback for the cases where their optimiser
    fails: singular linear algebra near H = 1/2 (e.g. always at H = 0.499 for m >= 2),
    or a non-terminating node-bound search (their inner `while increase_N < 2` loop),
    caught by a BB_TIMEOUT wall-clock limit. Retry at H - d (d = 1e-3, 3e-3, 1e-2);
    else the (m-1)-node rule padded with a zero-weight node. Returns (w, x, flag) with
    flag in {"ok", "H-d", "m-1"}. Identical to the authors' rule wherever their
    optimiser terminates. european_rule builds N = 1, 2, ..., m sequentially, so a
    failure at (H, T, m') implies failure for every m > m' (memoised in _BB_FAIL)."""
    for d, flag in ((0.0, "ok"), (1e-3, "H-d"), (3e-3, "H-d"), (1e-2, "H-d")):
        key = (mode, round(H - d, 12), round(float(T), 12))
        if mode == "BL2" and _BB_FAIL.get(key, 10 ** 9) <= m:
            continue
        try:
            w, x = _with_timeout(lambda: _bb_rule_raw(H - d, m, T, mode), BB_TIMEOUT)
            if np.all(np.isfinite(w)) and np.all(np.isfinite(x)) and len(x) == m:
                return w, x, flag
        except Exception:
            pass
        _BB_FAIL[key] = min(_BB_FAIL.get(key, 10 ** 9), m)
    if m == 1:
        raise RuntimeError(f"authors' rule failed at H={H}, m=1, T={T}")
    w, x, _ = bb_rule_info(H, m - 1, T, mode)
    return np.append(w, 0.0), np.append(x, 10.0 * x[-1]), "m-1"


def _bb_rule_raw(H, m, T, mode="BL2"):
    """Authors' rule. mode in {BL2, OL2, AE}. Returns (w, x) sorted by x."""
    RK = _load_bb()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if mode == "BL2":
            x, w = RK.european_rule(H, m, T)
        elif mode == "OL2":
            x0 = np.geomspace(1.0 / T, 10.0 ** (m - 1) / T, m)
            _, x, w = RK.optimize_error_l2(H=H, N=m, T=T, init_nodes=x0)
        elif mode == "AE":
            x, w = RK.AbiJaberElEuch_quadrature_rule(H, m, T)
        else:
            raise ValueError(mode)
    x = np.asarray(x, float); w = np.asarray(w, float)
    o = np.argsort(x)
    return w[o], x[o]


def bl2_plus(H, m, T):
    """BL2 nodes, exact non-negative weights (admissible lifted model)."""
    _, x = bb_rule(H, m, T, "BL2")
    w, _ = opt_weights(H, T, x, positive=True)
    return w, x


# --------------------------------------------------------------------------
# dense high-accuracy reference kernel
# --------------------------------------------------------------------------
def sinc_rule(H, T, h=0.4, xmin_T=1e-10, xmax_T=1e12):
    """K(t) = c_a int_R e^{(1-a)s} exp(-e^s t) ds, a=H+1/2, midpoint rule in s on
    [log(xmin_T/T), log(xmax_T/T)] + a node at x=0 carrying the lower tail mass.
    Quadrature error ~ exp(-pi^2/h); tail errors ~ xmin_T and xmax_T^{-a}."""
    a = H + 0.5
    ca = 1.0 / (gamma(a) * gamma(1.0 - a))
    s0, s1 = np.log(xmin_T / T), np.log(xmax_T / T)
    n = int(np.ceil((s1 - s0) / h))
    s = s0 + (np.arange(n) + 0.5) * h
    w = ca * h * np.exp((1.0 - a) * s)
    x = np.exp(s)
    w0 = ca * np.exp((1.0 - a) * s0) / (1.0 - a)
    return np.concatenate([[w0], w]), np.concatenate([[0.0], x])
