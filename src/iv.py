"""Black-Scholes price / implied-vol inversion / Greeks (vectorised, r=0, S0=1)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def bs_price(K, T, sigma, call=True, S0=1.0, r=0.0):
    K = np.asarray(K, float); sigma = np.asarray(sigma, float)
    sT = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / sT
    d2 = d1 - sT
    disc = np.exp(-r * T)
    if call:
        return S0 * norm.cdf(d1) - K * disc * norm.cdf(d2)
    return K * disc * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def bs_vega(K, T, sigma, S0=1.0, r=0.0):
    sT = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / sT
    return S0 * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, K, T, call=True, S0=1.0, r=0.0, n_iter=80, lo0=1e-6, hi0=5.0):
    """Vectorised implied vol via *pure bisection* (monotone in sigma, so it is
    guaranteed to converge to the unique root -- no spurious solutions)."""
    price = np.asarray(price, float); K = np.asarray(K, float)
    disc = np.exp(-r * T)
    intrinsic = np.maximum(S0 - K * disc, 0.0) if call else np.maximum(K * disc - S0, 0.0)
    upper = S0 if call else K * disc                    # price bounds for a valid IV
    lo = np.full(np.broadcast(price, K).shape, lo0, float)
    hi = np.full_like(lo, hi0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pm = bs_price(K, T, mid, call, S0, r)
        too_low = pm < price
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    sig = 0.5 * (lo + hi)
    sig = np.where((price <= intrinsic + 1e-12) | (price >= upper - 1e-12), np.nan, sig)
    return sig
