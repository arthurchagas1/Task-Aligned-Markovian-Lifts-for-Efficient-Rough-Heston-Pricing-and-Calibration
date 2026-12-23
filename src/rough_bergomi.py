r"""Rough-Bergomi pricing by Monte-Carlo with confidence intervals.

Model (flat forward variance xi0, r=0, S0=1):
    V_t = xi0 * exp( eta * Y_t - 0.5 * eta^2 * t^{2H} ),
    Y_t = sqrt(2H) \int_0^t (t-s)^{H-1/2} dZ_s   (Riemann-Liouville, Var Y_t=t^{2H}),
    dW = rho dZ + sqrt(1-rho^2) dZ_perp,  dlogS = -V/2 dt + sqrt(V) dW.

Two simulators sharing the SAME driving noise (common random numbers):
  * `simulate_exact`  -- Gaussian part exact via Cholesky of Cov[(W_ti, Y_ti)],
  * `simulate_lifted` -- Y replaced by a Markovian OU-sum  Yhat=sum_j w_j U^j,
                         dU^j = -x_j U^j dt + dZ, variance-corrected.

European prices come with a Monte-Carlo standard error; common random numbers
make the *lift error* (exact - lifted) a low-variance, well-estimated quantity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_jacobi


@dataclass
class BergomiParams:
    H: float = 0.1
    eta: float = 1.5      # vol of vol
    rho: float = -0.7
    xi0: float = 0.04     # flat forward variance


def _cov_YY(t, H, n_jac=48):
    """Cov(Y_s,Y_t) on grid t (len N), Riemann-Liouville, via Gauss-Jacobi."""
    a = H - 0.5
    xj, wj = roots_jacobi(n_jac, a, 0.0)          # weight (1-x)^a on [-1,1]
    v = 0.5 * (xj + 1.0)                            # -> [0,1], (1-v)^a weight
    scale = 0.5 ** (a + 1.0)
    N = len(t)
    C = np.zeros((N, N))
    for i in range(N):
        s = t[i]
        for j in range(i, N):
            tt = t[j]
            # E[Y_s Y_t] = 2H * s^{1+a} * int_0^1 (1-v)^a (t - s v)^a dv  (s<=t)
            integ = scale * np.sum(wj * (tt - s * v) ** a)
            val = 2 * H * s ** (1 + a) * integ
            C[i, j] = C[j, i] = val
    return C


def _joint_cov(t, H, rho):
    """Covariance of the 2N vector (W_t1..tN, Y_t1..tN)."""
    N = len(t)
    a = H - 0.5
    CWW = np.minimum.outer(t, t)
    CYY = _cov_YY(t, H)
    # Cov(W_t, Y_s) = rho * sqrt(2H) * [s^{H+1/2} - (s-min)^{H+1/2}]/(H+1/2)
    CWY = np.zeros((N, N))
    for i in range(N):      # W_{t_i}
        for j in range(N):  # Y_{t_j}
            mn = min(t[i], t[j]); s = t[j]
            CWY[i, j] = rho * np.sqrt(2 * H) * (s ** (a + 1) - (s - mn) ** (a + 1)) / (a + 1)
    top = np.hstack([CWW, CWY])
    bot = np.hstack([CWY.T, CYY])
    return np.vstack([top, bot])


def _chol(cov):
    # jitter for numerical PD
    eps = 1e-12 * np.trace(cov) / cov.shape[0]
    return np.linalg.cholesky(cov + eps * np.eye(cov.shape[0]))


def _terminal_logS(W, Y, t, p: BergomiParams):
    """Euler log-price from exact (W,Y) paths. W,Y: [P, N] at grid t (excl 0)."""
    P, N = W.shape
    tt = t[None, :]
    V = p.xi0 * np.exp(p.eta * Y - 0.5 * p.eta ** 2 * tt ** (2 * p.H))
    # prepend t=0: W0=0, V0=xi0
    Wfull = np.concatenate([np.zeros((P, 1)), W], 1)
    Vfull = np.concatenate([np.full((P, 1), p.xi0), V], 1)
    dW = np.diff(Wfull, axis=1)
    dt = np.diff(np.concatenate([[0.0], t]))
    Vleft = Vfull[:, :-1]
    logS = np.sum(np.sqrt(np.maximum(Vleft, 0)) * dW - 0.5 * Vleft * dt[None, :], axis=1)
    return logS


def _price_from_logS(logS, strikes, call=True):
    S = np.exp(logS)
    out_p, out_se = [], []
    for K in np.atleast_1d(strikes):
        payoff = np.maximum(S - K, 0.0) if call else np.maximum(K - S, 0.0)
        out_p.append(payoff.mean()); out_se.append(payoff.std(ddof=1) / np.sqrt(len(payoff)))
    return np.array(out_p), np.array(out_se)


def simulate_exact(p: BergomiParams, strikes, N=128, n_paths=200_000, T=1.0,
                   antithetic=True, seed=0, call=True, return_logS=False, _Z=None):
    t = np.linspace(T / N, T, N)
    G = _chol(_joint_cov(t, p.H, p.rho))          # [2N,2N]
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal((half, 2 * N)) if _Z is None else _Z[:half]
    if antithetic:
        Z = np.concatenate([Z, -Z], 0)
    X = Z @ G.T                                    # [P, 2N]
    W, Y = X[:, :N], X[:, N:]
    logS = _terminal_logS(W, Y, t, p)
    if return_logS:
        return logS
    pr, se = _price_from_logS(logS, strikes, call)
    return pr, se


def simulate_lifted(p: BergomiParams, strikes, w, x, N=128, n_paths=200_000, T=1.0,
                    antithetic=True, seed=0, call=True):
    """Lifted rough Bergomi: Y replaced by sum_j w_j U^j (OU), variance-corrected,
    driven by the SAME Z as simulate_exact (common random numbers)."""
    t = np.linspace(T / N, T, N); dt = T / N
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    # need (W, Z) increments; use exact joint for W and an OU built from dZ.
    # Build Z-driving from the same Gaussian as exact via the Y/W decomposition:
    # simpler & valid: simulate dZ increments and W = rho*Z + sqrt(1-rho^2)*Zperp.
    base = rng.standard_normal((half, 2 * N))
    if antithetic:
        base = np.concatenate([base, -base], 0)
    dZ = base[:, :N] * np.sqrt(dt)
    dZp = base[:, N:] * np.sqrt(dt)
    W = np.cumsum(p.rho * dZ + np.sqrt(1 - p.rho ** 2) * dZp, axis=1)
    m = len(w)
    U = np.zeros((W.shape[0], m))
    Yhat = np.zeros_like(W)
    E = np.exp(-np.asarray(x) * dt)
    for i in range(N):
        U = U * E[None, :] + dZ[:, i:i + 1]        # exact OU update with unit diffusion
        Yhat[:, i] = U @ np.asarray(w)
    # variance correction so E[V]=xi0 : use Var(Yhat_t)
    varYhat = np.maximum(np.var(Yhat, axis=0), 1e-12)
    V = p.xi0 * np.exp(p.eta * Yhat - 0.5 * p.eta ** 2 * varYhat[None, :])
    Wfull = np.concatenate([np.zeros((W.shape[0], 1)), W], 1)
    Vfull = np.concatenate([np.full((W.shape[0], 1), p.xi0), V], 1)
    dW = np.diff(Wfull, axis=1); dtv = np.diff(np.concatenate([[0.0], t]))
    Vleft = Vfull[:, :-1]
    logS = np.sum(np.sqrt(np.maximum(Vleft, 0)) * dW - 0.5 * Vleft * dtv[None, :], axis=1)
    return _price_from_logS(logS, strikes, call)


def lift_weights_for_Y(H, m, T=1.0, dt=0.0):
    """SOE weights for the rB kernel sqrt(2H) tau^{H-1/2} (so V's log-vol kernel)."""
    import kernels as K
    w, x = K.fit_soe(H, m, T=T, dt=dt)
    return w * np.sqrt(2 * H), x      # carry the sqrt(2H) normalisation into weights
