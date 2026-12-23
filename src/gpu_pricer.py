r"""Batched, differentiable rough-Heston / Markovian-lift pricers in torch (float64).

Everything is batched over configurations b = 1..B, each with its own parameters
mu_b = (H, kappa, theta, nu, rho, v0), maturity T_b, COS grid and strikes.

  * ``frac_cf``  : true fractional kernel, Diethelm fractional-Adams predictor-
                   corrector on a uniform grid (port of rough_heston._h_fractional).
  * ``lift_cf``  : any sum-of-exponentials kernel sum_j w_j e^{-x_j tau}, ETD-RK2
                   (Cox--Matthews) on a uniform *or graded* grid t_n = T (n/N)^g.
                   With g=1 it reproduces rough_heston._h_lift exactly.
  * ``cos_prices``: COS inversion (Fang--Oosterlee). Prices OTM options
                   (puts for K<F, calls for K>=F) or calls, per strike.

Model (r=0, S0=F=1): log phi(u,T) = kappa theta \int_0^T h + v0 \int_0^T F(u,h),
h = K * F(u,h). The same code path prices the reference (frac) and every lift,
so lift errors are isolated from Fourier/payoff error.
"""
from __future__ import annotations

import math

import numpy as np
import torch

DT = torch.float64
CT = torch.complex128


def default_device():
    if torch.cuda.is_available():
        # pick the GPU with most free memory
        best, free_best = 0, -1
        for i in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(i)
            if free > free_best:
                best, free_best = i, free
        return torch.device(f"cuda:{best}")
    return torch.device("cpu")


def as_t(a, device, dtype=DT):
    return torch.as_tensor(np.asarray(a, float) if not torch.is_tensor(a) else a,
                           dtype=dtype, device=device)


# --------------------------------------------------------------------------
# COS grid
# --------------------------------------------------------------------------
def cos_grid(params, T, cos_N=160, L=10.0):
    """params [B,6], T [B] (tensors). Returns om [B,nu], a [B], b [B]."""
    v0, theta = params[:, 5], params[:, 2]
    var_proxy = 0.5 * (v0 + theta)
    b = L * torch.sqrt(var_proxy * T + 1e-12)
    a = -b
    k = torch.arange(cos_N, dtype=DT, device=params.device)
    om = k[None, :] * math.pi / (b - a)[:, None]
    return om, a, b


def default_N(params, T, cos_N=160, L=10.0, N_min=400):
    """Same step heuristic as rough_heston.price (per config)."""
    v0, theta = params[:, 5], params[:, 2]
    var_proxy = 0.5 * (v0 + theta)
    b = L * torch.sqrt(var_proxy * T + 1e-12)
    u_max = cos_N * math.pi / (2 * b)
    N = torch.clamp(torch.ceil(2.0 * u_max ** 2 * T / 50.0), min=N_min)
    return N


def _F(a, h, prm):
    """a = i*u [B,nu] complex; h [B,nu] complex; prm dict of [B,1] tensors."""
    return 0.5 * (a * a - a) + (prm["rho"] * prm["nu"] * a - prm["kappa"]) * h + 0.5 * prm["nu"] ** 2 * h * h


def _prm(params):
    keys = ["H", "kappa", "theta", "nu", "rho", "v0"]
    return {k: params[:, i:i + 1].to(CT) for i, k in enumerate(keys)}


# --------------------------------------------------------------------------
# Lifted CF (ETD-RK2, optionally graded grid)
# --------------------------------------------------------------------------
def time_grid(T, N, grade=1.0):
    """t [B,N+1] with t_n = T (n/N)^grade."""
    s = torch.linspace(0.0, 1.0, N + 1, dtype=DT, device=T.device)
    return T[:, None] * s[None, :] ** grade


def lift_cf(om, w, x, params, T, N=400, grade=1.0):
    """phi [B,nu] for SOE kernels w,x [B,m] (differentiable in w, x, params).

    ETD-RK2 for psi_j' = -x_j psi_j + F(sum_j w_j psi_j); trapezoid for the
    two time integrals (identical to the numpy reference when grade=1)."""
    prm = _prm(params)
    a = 1j * om.to(CT)                                     # [B,nu]
    t = time_grid(T, N, grade)                              # [B,N+1]
    dts = (t[:, 1:] - t[:, :-1])                            # [B,N]
    wc = w.to(CT)[:, :, None]                               # [B,m,1]
    B, m = w.shape
    nu = om.shape[1]
    psi = torch.zeros((B, m, nu), dtype=CT, device=om.device)
    hbar = torch.zeros((B, nu), dtype=CT, device=om.device)
    Fn = _F(a, hbar, prm)                                   # [B,nu]
    h_int = torch.zeros_like(hbar); f_int = torch.zeros_like(hbar)
    uniform = grade == 1.0
    if uniform:
        dt = dts[:, :1]                                     # [B,1]
        z = -x * dt                                         # [B,m]
        E, p1, p2 = _etd_coefs(z)
    for n in range(N):
        if not uniform:
            dt = dts[:, n:n + 1]
            E, p1, p2 = _etd_coefs(-x * dt)
        dtc = dt.to(CT)[:, :, None]                         # [B,1,1]
        a_ = E * psi + dtc * p1 * Fn[:, None, :]
        Na = _F(a, (wc * a_).sum(1), prm)
        psi = a_ + dtc * p2 * (Na - Fn)[:, None, :]
        h_new = (wc * psi).sum(1)
        F_new = _F(a, h_new, prm)
        half = 0.5 * dt.to(CT)
        h_int = h_int + half * (hbar + h_new)
        f_int = f_int + half * (Fn + F_new)
        hbar, Fn = h_new, F_new
    return torch.exp(prm["kappa"] * prm["theta"] * h_int + prm["v0"] * f_int)


def _etd_coefs(z):
    """z [B,m] real -> complex [B,m,1] E, phi1, phi2 with stable small-z limits."""
    small = z.abs() < 1e-7
    zs = torch.where(small, torch.ones_like(z), z)
    E = torch.exp(z)
    p1 = torch.where(small, 1.0 + z / 2, (E - 1) / zs)
    p2 = torch.where(small, 0.5 + z / 6, (E - 1 - z) / (zs * zs))
    return E.to(CT)[:, :, None], p1.to(CT)[:, :, None], p2.to(CT)[:, :, None]


# --------------------------------------------------------------------------
# Fractional CF (Diethelm fractional Adams, uniform grid)
# --------------------------------------------------------------------------
@torch.no_grad()
def frac_cf(om, params, T, N=400):
    """phi [B,nu] for the true fractional kernel (alpha = H + 1/2)."""
    prm = _prm(params)
    a_iu = 1j * om.to(CT)
    B, nu = om.shape
    alpha = (params[:, 0] + 0.5)[:, None]                   # [B,1] real
    dt = (T / N)[:, None]                                   # [B,1]
    dta = dt ** alpha                                       # [B,1]
    g_a = torch.exp(torch.lgamma(alpha))                    # Gamma(alpha)
    g_a2 = torch.exp(torch.lgamma(alpha + 2))               # Gamma(alpha+2)
    h = torch.zeros((B, N + 1, nu), dtype=CT, device=om.device)
    f = torch.zeros((B, N + 1, nu), dtype=CT, device=om.device)
    f[:, 0] = _F(a_iu, h[:, 0], prm)
    jj_all = torch.arange(N + 1, dtype=DT, device=om.device)
    for k in range(N):
        kk = k + 1
        js = jj_all[:kk][None, :]                           # [1,kk]
        bw = (kk - js) ** alpha - (k - js) ** alpha         # [B,kk]
        pred = torch.einsum("bj,bjn->bn", bw.to(CT), f[:, :kk]) * (dta / alpha).to(CT)
        h_pred = pred / g_a.to(CT)
        f_pred = _F(a_iu, h_pred, prm)
        A = torch.empty((B, kk), dtype=DT, device=om.device)
        A[:, 0] = (k ** (alpha[:, 0] + 1) - (k - alpha[:, 0]) * kk ** alpha[:, 0])
        if kk > 1:
            j1 = jj_all[1:kk][None, :]
            A[:, 1:] = ((kk - j1 + 1) ** (alpha + 1) + (kk - j1 - 1) ** (alpha + 1)
                        - 2 * (kk - j1) ** (alpha + 1))
        corr = torch.einsum("bj,bjn->bn", A.to(CT), f[:, :kk])
        h[:, kk] = (dta / g_a2).to(CT) * (f_pred + corr)
        f[:, kk] = _F(a_iu, h[:, kk], prm)
    dtc = dt.to(CT)
    I1 = dtc * (h.sum(1) - 0.5 * (h[:, 0] + h[:, -1]))
    I2 = dtc * (f.sum(1) - 0.5 * (f[:, 0] + f[:, -1]))
    return torch.exp(prm["kappa"] * prm["theta"] * I1 + prm["v0"] * I2)


# --------------------------------------------------------------------------
# COS inversion
# --------------------------------------------------------------------------
def _chi_psi(om, a, b, c, d):
    """om [B,nu]; a,b,c,d [B,1] (c,d may be tensors) -> chi, psi [B,nu]."""
    ed, ec = torch.exp(d), torch.exp(c)
    chi = (1.0 / (1 + om ** 2)) * (torch.cos(om * (d - a)) * ed - torch.cos(om * (c - a)) * ec
                                   + om * torch.sin(om * (d - a)) * ed - om * torch.sin(om * (c - a)) * ec)
    oms = torch.where(om == 0, torch.ones_like(om), om)
    psi = torch.where(om == 0, (d - c).expand_as(om),
                      (torch.sin(om * (d - a)) - torch.sin(om * (c - a))) / oms)
    return chi, psi


def cos_prices(phi, om, a, b, strikes, otm=True):
    """phi,om [B,nu]; a,b [B]; strikes [B,K] (S0=F=1, r=0).
    otm=True: put for K<1, call for K>=1; otm=False: calls everywhere."""
    a1, b1 = a[:, None], b[:, None]
    chi0, psi0 = _chi_psi(om, a1, b1, torch.zeros_like(a1), b1)
    Uc = 2.0 / (b1 - a1) * (chi0 - psi0)                    # [B,nu]
    chi1, psi1 = _chi_psi(om, a1, b1, a1, torch.zeros_like(a1))
    Up = 2.0 / (b1 - a1) * (-chi1 + psi1)
    x0 = torch.log(1.0 / strikes)                           # [B,K]
    fac = (phi[:, None, :] * torch.exp(1j * om[:, None, :].to(CT)
                                       * (x0[:, :, None] - a1[:, :, None]).to(CT))).real
    fac = torch.cat([0.5 * fac[..., :1], fac[..., 1:]], dim=-1)
    if otm:
        U = torch.where((strikes < 1.0)[:, :, None], Up[:, None, :], Uc[:, None, :])
    else:
        U = Uc[:, None, :].expand_as(fac)
    return strikes * (fac * U).sum(-1)


# --------------------------------------------------------------------------
# Convenience: price a batch
# --------------------------------------------------------------------------
def price_batch(params, T, strikes, mode="lift", w=None, x=None, N=None, cos_N=160,
                L=10.0, grade=1.0, otm=True, device=None):
    """params [B,6], T [B], strikes [B,K] (numpy or torch). Returns torch prices [B,K]."""
    device = device or default_device()
    params = as_t(params, device); T = as_t(T, device); strikes = as_t(strikes, device)
    if strikes.dim() == 1:
        strikes = strikes[None, :].expand(params.shape[0], -1)
    om, a, b = cos_grid(params, T, cos_N, L)
    if N is None:
        N = int(default_N(params, T, cos_N, L).max().item())
    if mode == "frac":
        phi = frac_cf(om, params, T, N)
    elif mode == "lift":
        w = as_t(w, device) if not torch.is_tensor(w) else w
        x = as_t(x, device) if not torch.is_tensor(x) else x
        phi = lift_cf(om, w, x, params, T, N, grade)
    else:
        raise ValueError(mode)
    return cos_prices(phi, om, a, b, strikes, otm=otm)


def otm_iv(prices, strikes, T):
    """numpy OTM implied vols [B,K] from OTM prices (S0=F=1, r=0)."""
    import iv as IV
    prices = np.asarray(prices, float); strikes = np.asarray(strikes, float)
    T = np.asarray(T, float)
    out = np.full(prices.shape, np.nan)
    for b in range(prices.shape[0]):
        K = strikes[b]; call = K >= 1.0
        if call.any():
            out[b, call] = IV.implied_vol(prices[b, call], K[call], T[b], call=True)
        if (~call).any():
            out[b, ~call] = IV.implied_vol(prices[b, ~call], K[~call], T[b], call=False)
    return out
