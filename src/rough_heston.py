r"""Rough-Heston pricing: a *unified* characteristic-function pricer that handles
the true fractional kernel and any Markovian-lift (SOE) kernel with the SAME
formula, plus an independent closed-form classical-Heston reference and the COS
Fourier pricer.

Model (r=0, S0=1, forward=1):
    dS/S = sqrt(V) dW,
    V_t  = v0 + (K * [kappa(theta - V)]) (t) + (K * [nu sqrt(V)]) dB,  d<W,B>=rho dt,
with kernel K. For K=K_alpha (alpha=H+1/2) this is rough Heston; for
K(tau)=sum_j w_j e^{-x_j tau} it is the m-factor Markovian lift.

Unified CF.  Let a=iu and F(u,x)=1/2(a^2-a)+(rho*nu*a-kappa)x+(nu^2/2)x^2.
Solve the Riccati-Volterra  h = K * F(u,h)  (h(0)=0); then
    log phi(u,T) = kappa*theta * \int_0^T h(s) ds + v0 * \int_0^T F(u,h(s)) ds.
Since h = I^alpha F(h) for the fractional kernel, \int_0^T F(h) = I^{1-alpha} h,
recovering the El Euch--Rosenbaum CF; at alpha=1 it reduces to classical Heston
(verified numerically against the closed form).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gamma


@dataclass
class HestonParams:
    H: float = 0.1
    kappa: float = 1.0     # mean reversion
    theta: float = 0.04    # long-run variance
    nu: float = 0.3        # vol of vol
    rho: float = -0.7
    v0: float = 0.04

    @property
    def alpha(self):
        return self.H + 0.5


def _F(u, x, p: HestonParams):
    a = 1j * u
    return 0.5 * (a * a - a) + (p.rho * p.nu * a - p.kappa) * x + 0.5 * p.nu ** 2 * x * x


# --------------------------------------------------------------------------
# Riccati solvers -> h(t) on a uniform grid, vectorised over the Fourier grid u
# --------------------------------------------------------------------------
def _h_classical(u, p, T, N):
    """alpha=1 ODE  h'=F(h)  (RK4). u:[nu] real. Returns t[N+1], h[N+1,nu]."""
    t = np.linspace(0, T, N + 1); dt = T / N
    h = np.zeros((N + 1, len(u)), complex)
    for k in range(N):
        hk = h[k]
        k1 = _F(u, hk, p)
        k2 = _F(u, hk + 0.5 * dt * k1, p)
        k3 = _F(u, hk + 0.5 * dt * k2, p)
        k4 = _F(u, hk + dt * k3, p)
        h[k + 1] = hk + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, h


def _h_lift(u, p, T, N, w, x):
    """Multifactor lift:  psi_j' = -x_j psi_j + F(hbar), hbar=sum_j w_j psi_j.
    Integrated with an exponential time-differencing RK2 scheme (Cox--Matthews):
    the stiff linear part -x_j psi_j is solved exactly, so the scheme is stable for
    arbitrarily large rates x_j (needed for short maturities / near-singular fits)."""
    t = np.linspace(0, T, N + 1); dt = T / N
    m, nu = len(w), len(u)
    w = np.asarray(w, float)[:, None]; x = np.asarray(x, float)[:, None]
    L = -x                                   # linear coefficient [m,1]
    z = L * dt
    E = np.exp(z)
    # phi1 = (E-1)/z ; phi2 = (E-1-z)/z^2 ; numerically stable small-z limits
    small = np.abs(z) < 1e-7
    phi1 = np.where(small, 1.0 + z / 2, (E - 1) / np.where(small, 1.0, z))
    phi2 = np.where(small, 0.5 + z / 6, (E - 1 - z) / np.where(small, 1.0, z * z))
    psi = np.zeros((m, nu), complex)
    h = np.zeros((N + 1, nu), complex)
    Nn = _F(u, (w * psi).sum(0), p)[None, :]
    for k in range(N):
        a = E * psi + dt * phi1 * Nn
        Na = _F(u, (w * a).sum(0), p)[None, :]
        psi = a + dt * phi2 * (Na - Nn)
        hbar = (w * psi).sum(0)
        h[k + 1] = hbar
        Nn = _F(u, hbar, p)[None, :]
    return t, h


def _adams_weights(alpha, N):
    """Diethelm fractional Adams predictor/corrector weights (autonomous f)."""
    j = np.arange(N + 1)
    # predictor b_{j} for step k: b[k,j] = (k+1-j)^a - (k-j)^a  (times h^a/a applied later)
    # corrector a_{j} for step k: standard product-trapezoid weights
    return j  # placeholder; weights computed inline below for clarity


def _h_fractional(u, p, T, N):
    """True rough Heston: D^alpha h = F(h), h(0)=0, via fractional Adams (vectorised in u)."""
    a = p.alpha
    dt = T / N
    nu = len(u)
    h = np.zeros((N + 1, nu), complex)
    f = np.zeros((N + 1, nu), complex)
    f[0] = _F(u, h[0], p)
    ga = gamma(a)
    dta = dt ** a
    # precompute corrector a-weights rows are built incrementally; predictor b too
    for k in range(N):
        kk = k + 1
        js = np.arange(kk)                       # 0..k
        # predictor weights b_{j} = (k+1-j)^a - (k-j)^a
        b = (kk - js) ** a - (k - js) ** a       # length kk
        pred = (b[:, None] * f[:kk]).sum(0) * dta / a
        h_pred = h[0] + pred / ga
        f_pred = _F(u, h_pred, p)
        # corrector weights A_{j}, j=0..k  (Diethelm)
        A = np.empty(kk)
        # j=0
        A0 = (k ** (a + 1) - (k - a) * (kk) ** a)
        A[0] = A0
        if kk > 1:
            jj = np.arange(1, kk)
            A[1:] = ((kk - jj + 1) ** (a + 1) + (kk - jj - 1) ** (a + 1)
                     - 2 * (kk - jj) ** (a + 1))
        corr = (A[:, None] * f[:kk]).sum(0)
        h[kk] = h[0] + dta / gamma(a + 2) * (f_pred + corr)
        f[kk] = _F(u, h[kk], p)
    t = np.linspace(0, T, N + 1)
    return t, h, f


def char_function(u, p: HestonParams, T, mode="frac", lift=None, N=300):
    """Unified CF phi(u,T). mode in {classical, lift, frac}. Returns complex[nu]."""
    u = np.atleast_1d(np.asarray(u, float))
    if mode == "classical":
        t, h = _h_classical(u, p, T, N); f = _F(u, h, p)
    elif mode == "lift":
        w, x = lift; t, h = _h_lift(u, p, T, N, w, x); f = _F(u, h, p)
    elif mode == "frac":
        t, h, f = _h_fractional(u, p, T, N)
    else:
        raise ValueError(mode)
    I1 = np.trapezoid(h, t, axis=0)
    I2 = np.trapezoid(f, t, axis=0)
    return np.exp(p.kappa * p.theta * I1 + p.v0 * I2)


# --------------------------------------------------------------------------
# Closed-form classical Heston CF (independent reference; Albrecher trap form)
# --------------------------------------------------------------------------
def heston_cf_closed(u, p: HestonParams, T):
    u = np.atleast_1d(np.asarray(u, float)) + 0j
    kappa, theta, nu, rho, v0 = p.kappa, p.theta, p.nu, p.rho, p.v0
    xi = kappa - rho * nu * 1j * u
    d = np.sqrt(xi ** 2 + nu ** 2 * (u ** 2 + 1j * u))
    g = (xi - d) / (xi + d)
    edt = np.exp(-d * T)
    C = kappa * theta / nu ** 2 * ((xi - d) * T - 2 * np.log((1 - g * edt) / (1 - g)))
    D = (xi - d) / nu ** 2 * (1 - edt) / (1 - g * edt)
    return np.exp(C + D * v0)


# --------------------------------------------------------------------------
# COS Fourier pricer (Fang & Oosterlee 2008)
# --------------------------------------------------------------------------
def _chi_psi(k, a, b, c, d):
    om = k * np.pi / (b - a)
    chi = (1.0 / (1 + om ** 2)) * (
        np.cos(om * (d - a)) * np.exp(d) - np.cos(om * (c - a)) * np.exp(c)
        + om * np.sin(om * (d - a)) * np.exp(d) - om * np.sin(om * (c - a)) * np.exp(c))
    psi = np.where(k == 0, d - c,
                   (np.sin(om * (d - a)) - np.sin(om * (c - a))) / np.where(k == 0, 1, om))
    return chi, psi


def cos_price(cf, T, strikes, S0=1.0, r=0.0, call=True, N=256, L=12.0,
              var_proxy=0.04):
    """Price European options from a CF of X=log(S_T/S0). cf: callable(u)->complex[nu]."""
    strikes = np.atleast_1d(np.asarray(strikes, float))
    # truncation range from a robust cumulant proxy
    c1 = r * T
    c2 = var_proxy * T
    a = c1 - L * np.sqrt(abs(c2) + 1e-12)
    b = c1 + L * np.sqrt(abs(c2) + 1e-12)
    k = np.arange(N)
    om = k * np.pi / (b - a)
    phi = cf(om)                                  # CF of log(S_T/S0)
    # payoff coefficients (per strike): x = log(S0/K)
    out = np.empty(len(strikes))
    chi0, psi0 = _chi_psi(k, a, b, 0.0, b)        # call: integrate y in [0,b]
    Uk_call = 2.0 / (b - a) * (chi0 - psi0)
    chi1, psi1 = _chi_psi(k, a, b, a, 0.0)        # put: y in [a,0]
    Uk_put = 2.0 / (b - a) * (-chi1 + psi1)
    for i, K in enumerate(strikes):
        x0 = np.log(S0 / K)
        fac = np.real(phi * np.exp(1j * om * (x0 - a)))
        fac[0] *= 0.5
        if call:
            val = K * np.exp(-r * T) * np.sum(fac * Uk_call)
        else:
            val = K * np.exp(-r * T) * np.sum(fac * Uk_put)
        out[i] = val
    return out


def price(p: HestonParams, T, strikes, mode="frac", lift=None, N=None, cos_N=160,
          L=10.0, call=True, robust=True, N_max=6400):
    """Robust European price. Auto-scales the Riccati step count N with the
    Fourier-grid stiffness and retries (doubling N) if the ODE overflows, so the
    reference is reliable down to short maturities / many factors."""
    var_proxy = 0.5 * (p.v0 + p.theta)
    if N is None:
        # explicit-RK stability heuristic: dt * max|F| must stay moderate.
        b = L * np.sqrt(var_proxy * T + 1e-12)
        u_max = cos_N * np.pi / (2 * b)
        N = int(max(400, np.ceil(2.0 * u_max ** 2 * T / 50.0)))
    while True:
        cf = lambda u: char_function(u, p, T, mode=mode, lift=lift, N=N)
        out = cos_price(cf, T, strikes, call=call, N=cos_N, L=L, var_proxy=var_proxy)
        if not robust or np.all(np.isfinite(out)) or N >= N_max:
            return out
        N *= 2
