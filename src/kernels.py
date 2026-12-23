r"""Fractional kernel and its sum-of-exponentials (SOE) / Markovian-lift approximations.

Rough volatility uses the fractional kernel
    K_H(tau) = tau^{H-1/2} / Gamma(H+1/2),     alpha := H+1/2 in (1/2,1),  H<1/2.
A Markovian *lift* approximates it by a sum of exponentials
    K_H(tau) ~ sum_j w_j exp(-x_j tau),   w_j>0, x_j>0,
which turns the Volterra dynamics into an (m)-factor Markov system.

We provide:
  * the exact kernel and a completely-monotone integral representation,
  * the standard *fixed* geometric-interval quadrature (Abi Jaber--El Euch 2019),
  * a *learned* SOE (weighted L2 fit, ordered/positive parametrisation, torch),
  * a hybrid *singular split* K = K_short (exact near 0) + K_history (SOE),
  * weighted L^p kernel-error metrics.

The completely-monotone representation used for the fixed quadrature is
    K_H(tau) = c_alpha * \int_0^infty e^{-x tau} x^{-alpha} dx,
    c_alpha = 1 / (Gamma(alpha) Gamma(1-alpha)),
since \int_0^infty x^{-alpha} e^{-x tau} dx = Gamma(1-alpha) tau^{alpha-1}.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gamma

try:
    import torch
    TORCH = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:  # pragma: no cover
    TORCH = False
    DEVICE = "cpu"


def alpha_of(H):
    return H + 0.5


def frac_kernel(tau, H):
    """K_H(tau) = tau^{H-1/2}/Gamma(H+1/2).  tau>0."""
    a = alpha_of(H)
    tau = np.asarray(tau, float)
    return np.where(tau > 0, np.power(np.clip(tau, 1e-300, None), a - 1.0) / gamma(a), np.inf)


def soe_eval(w, x, tau):
    """sum_j w_j exp(-x_j tau).  w,x: [m]; tau: [...] -> [...]"""
    w = np.asarray(w, float); x = np.asarray(x, float); tau = np.asarray(tau, float)
    return (w[None, :] * np.exp(-np.outer(tau.ravel(), x))).sum(1).reshape(tau.shape)


# --------------------------------------------------------------------------
# Fixed geometric-interval quadrature (Abi Jaber & El Euch, 2019)
# --------------------------------------------------------------------------
def _quad_from_range(H, m, r_min, r_max):
    a = alpha_of(H)
    eta = r_min * (r_max / r_min) ** (np.arange(m + 1) / m)   # geometric nodes
    ca = 1.0 / (gamma(a) * gamma(1.0 - a))
    lo, hi = eta[:-1], eta[1:]
    int0 = (hi ** (1 - a) - lo ** (1 - a)) / (1 - a)          # int x^{-a}
    int1 = (hi ** (2 - a) - lo ** (2 - a)) / (2 - a)          # int x^{1-a}
    return ca * int0, int1 / int0                            # w, x


def quadrature_soe(H, m, r_min=None, r_max=None, T=1.0, dt=0.0, tune=True):
    """Geometric-interval quadrature of the completely-monotone measure
    (Abi Jaber--El Euch). With ``tune=True`` (default) the geometric range
    (r_min, r_max) is optimised to minimise the same relative-L2 kernel error
    used for the learned lift, giving a *strong, fair* fixed baseline."""
    if not tune and r_min is not None and r_max is not None:
        return _quad_from_range(H, m, r_min, r_max)
    lo_grid = np.geomspace(1e-3 / T, 5.0 / T, 10)
    hi_grid = np.geomspace(5.0 / T, 5e4 / T, 16)
    best = None
    for rmn in lo_grid:
        for rmx in hi_grid:
            if rmx <= rmn:
                continue
            w, x = _quad_from_range(H, m, rmn, rmx)
            e = kernel_lp_error(w, x, H, T=T, dt=dt)
            if best is None or e < best[0]:
                best = (e, w, x)
    return best[1], best[2]


# --------------------------------------------------------------------------
# Learned SOE  (weighted L2 fit; ordered & positive parametrisation)
# --------------------------------------------------------------------------
def _ordered_positive(raw_q, raw_p):
    """raw -> (w>0, x>0 increasing) via softplus + cumulative softplus (numpy/torch)."""
    if TORCH and isinstance(raw_q, torch.Tensor):
        sp = torch.nn.functional.softplus
        x = torch.cumsum(sp(raw_p), dim=-1)
        w = sp(raw_q)
        return w, x
    sp = lambda z: np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)
    x = np.cumsum(sp(raw_p)); w = sp(raw_q)
    return w, x


def fit_soe(H, m, T=1.0, dt=0.0, n_grid=400, weight="unit", norm=2, iters=3000, lr=0.05,
            n_restarts=4, seed=0, device=DEVICE, return_restarts=False):
    """Learn (w,x) minimising a weighted L^norm kernel error on [max(dt,T/300), T]
    via Adam on an ordered/positive parametrisation (norm=2: L2; norm=1: an L1 /
    weak-error-style objective). Rates are capped, gradients clipped, and the
    result falls back to the fixed quadrature if a restart diverges. Returns
    (w, x); if return_restarts, also the per-restart final objective values."""
    assert TORCH, "torch required for fit_soe"
    a = alpha_of(H)
    lo = max(dt, T / 300.0)
    x_cap = 60.0 / lo                       # no rate finer than the resolution
    tau = torch.tensor(np.geomspace(lo, T, n_grid), dtype=torch.float64, device=device)
    Ktrue = (tau ** (a - 1.0)) / gamma(a)
    if weight == "rel":
        wgt = 1.0 / Ktrue ** 2              # relative error (scale-balanced)
    elif weight == "unit":
        wgt = torch.ones_like(tau)
    elif weight == "gauss":
        wgt = torch.exp(-(tau / (0.3 * T)))
    else:
        wgt = torch.as_tensor(weight, dtype=torch.float64, device=device)
    dtau = torch.zeros_like(tau)
    dtau[1:-1] = 0.5 * (tau[2:] - tau[:-2]); dtau[0] = 0.5 * (tau[1] - tau[0]); dtau[-1] = 0.5 * (tau[-1] - tau[-2])
    qd = wgt * dtau
    pw = float(norm)
    obj = lambda Kh: (torch.abs(Kh - Ktrue) ** pw * qd).sum()
    # fixed-quadrature reference (fallback + yardstick)
    w_fb, x_fb = quadrature_soe(H, m, T=T)
    Kfb = torch.as_tensor(soe_eval(w_fb, x_fb, tau.cpu().numpy()), device=device)
    best = (float(obj(Kfb)), w_fb, x_fb)
    restart_errs = []
    for r in range(n_restarts):
        g = torch.Generator(device=device); g.manual_seed(seed + r)
        raw_q = torch.tensor(np.log(np.expm1(np.clip(w_fb, 1e-6, None))), dtype=torch.float64, device=device)
        dx = np.diff(np.concatenate([[0.0], np.sort(x_fb)]))
        raw_p = torch.tensor(np.log(np.expm1(np.clip(dx, 1e-6, None))), dtype=torch.float64, device=device)
        raw_q = (raw_q + 0.1 * torch.randn(m, generator=g, dtype=torch.float64, device=device)).requires_grad_(True)
        raw_p = (raw_p + 0.1 * torch.randn(m, generator=g, dtype=torch.float64, device=device)).requires_grad_(True)
        opt = torch.optim.Adam([raw_q, raw_p], lr=lr)
        for it in range(iters):
            opt.zero_grad()
            w, x = _ordered_positive(raw_q, raw_p)
            x = torch.clamp(x, max=x_cap)
            Khat = (w[None, :] * torch.exp(-tau[:, None] * x[None, :])).sum(1)
            err = obj(Khat)
            if not torch.isfinite(err):
                break
            err.backward()
            torch.nn.utils.clip_grad_norm_([raw_q, raw_p], 10.0)
            opt.step()
        with torch.no_grad():
            w, x = _ordered_positive(raw_q, raw_p)
            x = torch.clamp(x, max=x_cap)
            Khat = (w[None, :] * torch.exp(-tau[:, None] * x[None, :])).sum(1)
            final = float(obj(Khat))
        restart_errs.append(final)
        if np.isfinite(final) and final < best[0]:
            best = (final, w.detach().cpu().numpy(), np.clip(x.detach().cpu().numpy(), 0, x_cap))
    _, w, x = best
    o = np.argsort(x)
    if return_restarts:
        return np.asarray(w)[o], np.asarray(x)[o], np.array(restart_errs)
    return np.asarray(w)[o], np.asarray(x)[o]


# --------------------------------------------------------------------------
# Singular split:  exact short part + SOE history
# --------------------------------------------------------------------------
def short_integral(H, dt):
    r"""\int_0^{dt} K_H(s) ds = dt^{alpha}/(alpha Gamma(alpha)) -- mass of the singular head."""
    a = alpha_of(H)
    return dt ** a / (a * gamma(a))


# --------------------------------------------------------------------------
# Error metrics
# --------------------------------------------------------------------------
def kernel_lp_error(w, x, H, T=1.0, dt=0.0, p=2, n_grid=2000, relative=True):
    """Weighted L^p kernel error on [max(dt,eps), T]."""
    a = alpha_of(H)
    lo = max(dt, T * 1e-4)
    tau = np.geomspace(lo, T, n_grid)
    Kt = tau ** (a - 1.0) / gamma(a)
    Kh = soe_eval(w, x, tau)
    diff = np.abs(Kt - Kh) ** p
    num = np.trapezoid(diff, tau) ** (1.0 / p)
    if relative:
        den = np.trapezoid(np.abs(Kt) ** p, tau) ** (1.0 / p)
        return num / den
    return num


def kernel_l1_error(w, x, H, T=1.0, dt=0.0, **kw):
    return kernel_lp_error(w, x, H, T=T, dt=dt, p=1, **kw)
