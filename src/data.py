"""Parameter sampling (in-distribution / OOD) and reference IV-surface dataset
generation for the amortized rough-Heston pricing operator.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import rough_heston as RH
import iv as IV

CACHE = Path(__file__).resolve().parents[1] / "results" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

# In-distribution rough-Heston parameter ranges (rough regime H<1/2)
RANGES = dict(H=(0.05, 0.25), kappa=(0.3, 3.0), theta=(0.02, 0.08),
              nu=(0.2, 0.5), rho=(-0.90, -0.30), v0=(0.02, 0.08))
# Out-of-distribution stress ranges
OOD_RANGES = dict(H=(0.02, 0.05), kappa=(0.3, 3.0), theta=(0.02, 0.08),
                  nu=(0.2, 0.6), rho=(-0.99, -0.90), v0=(0.02, 0.08))

PARAM_KEYS = ["H", "kappa", "theta", "nu", "rho", "v0"]


def sample_params(n, ranges=RANGES, seed=0):
    rng = np.random.default_rng(seed)
    cols = {k: rng.uniform(*ranges[k], n) for k in PARAM_KEYS}
    return np.stack([cols[k] for k in PARAM_KEYS], 1)   # [n, 6]


def normalize_params(P, ranges=RANGES):
    lo = np.array([ranges[k][0] for k in PARAM_KEYS])
    hi = np.array([ranges[k][1] for k in PARAM_KEYS])
    return (np.asarray(P, float) - lo) / (hi - lo)


def maturity_strike_grid(n_T=8, n_k=11, T_range=(0.1, 2.0), k_abs=0.3):
    T = np.linspace(T_range[0], T_range[1], n_T)
    k = np.linspace(-k_abs, k_abs, n_k)           # log-moneyness
    return T, k


def _price_one(args):
    """Price one parameter set over the (T,k) grid -> IV surface [n_T,n_k]."""
    pvec, T_grid, k_grid = args
    p = RH.HestonParams(*pvec)
    ivs = np.full((len(T_grid), len(k_grid)), np.nan)
    for it, T in enumerate(T_grid):
        K = np.exp(k_grid)                         # S0=1
        try:
            px = RH.price(p, T, K, mode="frac", call=True)
            ivs[it] = IV.implied_vol(px, K, T, call=True)
        except Exception:
            pass
    return ivs


def build_reference_dataset(n, ranges=RANGES, n_T=8, n_k=11, T_range=(0.1, 2.0),
                            k_abs=0.3, seed=0, max_workers=32, tag="train"):
    """Generate (params, IV-surface) pairs with the exact fractional pricer."""
    P = sample_params(n, ranges, seed)
    T_grid, k_grid = maturity_strike_grid(n_T, n_k, T_range, k_abs)
    args = [(P[i], T_grid, k_grid) for i in range(n)]
    out = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for r in ex.map(_price_one, args, chunksize=8):
            out.append(r)
    IVs = np.array(out)                            # [n, n_T, n_k]
    path = CACHE / f"refdata_{tag}.npz"
    np.savez_compressed(path, params=P, ivs=IVs, T_grid=T_grid, k_grid=k_grid,
                        ranges=np.array([RANGES[k] for k in PARAM_KEYS]))
    finite = np.mean(np.isfinite(IVs))
    print(f"[{tag}] {n} surfaces, finite IV frac={finite:.3f} -> {path}")
    return path


def load_reference_dataset(tag="train"):
    z = np.load(CACHE / f"refdata_{tag}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------
# Rough-Bergomi reference dataset (Monte-Carlo) for the generality experiment
# --------------------------------------------------------------------------
RB_RANGES = dict(H=(0.05, 0.25), eta=(0.8, 2.5), rho=(-0.90, -0.30), xi0=(0.02, 0.08))
RB_KEYS = ["H", "eta", "rho", "xi0"]


def sample_rb_params(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(*RB_RANGES[k], n) for k in RB_KEYS], 1)


def _rb_price_one(args):
    pvec, k_grid, T, N, npaths, seed = args
    import rough_bergomi as RB
    p = RB.BergomiParams(*pvec)
    K = np.exp(k_grid)
    try:
        pr, se = RB.simulate_exact(p, K, N=N, n_paths=npaths, T=T, seed=seed)
        import iv as IV
        return IV.implied_vol(pr, K, T, call=True)
    except Exception:
        return np.full(len(k_grid), np.nan)


def build_rbergomi_dataset(n, T=1.0, n_k=9, k_abs=0.25, N=100, npaths=120_000,
                           seed=0, max_workers=16, tag="rb_train"):
    P = sample_rb_params(n, seed)
    k_grid = np.linspace(-k_abs, k_abs, n_k)
    args = [(P[i], k_grid, T, N, npaths, seed + i) for i in range(n)]
    out = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for r in ex.map(_rb_price_one, args, chunksize=4):
            out.append(r)
    IVs = np.array(out)
    path = CACHE / f"refdata_{tag}.npz"
    np.savez_compressed(path, params=P, ivs=IVs, k_grid=k_grid, T=T)
    print(f"[{tag}] {n} rB smiles (T={T}), finite={np.mean(np.isfinite(IVs)):.3f} -> {path}")
    return path


def load_rb_dataset(tag="rb_train"):
    z = np.load(CACHE / f"refdata_{tag}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}
