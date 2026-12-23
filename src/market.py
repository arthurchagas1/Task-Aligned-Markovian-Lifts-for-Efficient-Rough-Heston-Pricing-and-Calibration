r"""Real SPX option data -> calibration-ready market implied-vol quotes.

Reads the OPRA SPX option panel in ``data/spx`` (or $SPX_DATA) and turns a trading date into a
set of out-of-the-money market quotes ``(T, k, iv_mkt)`` suitable for calibrating
a rough-volatility model:

  * forward ``F`` per expiry by put-call parity (captures dividends), discount from
    the vendor risk-free rate;
  * log-moneyness ``k = log(K/F)``;
  * the vendor Black-Scholes implied vol ``IVOL`` as the market quote, kept only for
    liquid OTM contracts near the money.

No smoothing/SVI is applied: we calibrate to the actual quotes. A separate helper
returns a gridded smile per maturity purely for plotting.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = os.environ.get("SPX_DATA", os.path.join(os.path.dirname(__file__), "..", "data", "spx"))
_COLS = ["date", "type", "expiration", "exercise", "close", "volume",
         "UND", "RFR", "IVOL"]


@lru_cache(maxsize=1)
def load_spx() -> pd.DataFrame:
    """Load the SPX call+put panel with maturities in years (cached)."""
    ca = pd.read_csv(os.path.join(ROOT, "SPX_callOptions.csv"), usecols=_COLS)
    pu = pd.read_csv(os.path.join(ROOT, "SPX_putOptions.csv"), usecols=_COLS)
    df = pd.concat([ca, pu], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["expiration"] = pd.to_datetime(df["expiration"])
    df["T"] = (df["expiration"] - df["date"]).dt.days / 365.0
    return df


def _forward(cc: pd.DataFrame, pp: pd.DataFrame, disc: float):
    """Parity forward from common strikes: F = K + (C-P)/disc, robust near-ATM."""
    m = cc.merge(pp, on="exercise", suffixes=("_c", "_p"))
    if len(m) < 4:
        return None
    spot = m["UND_c"].iloc[0]
    near = m[(m["exercise"] > 0.85 * spot) & (m["exercise"] < 1.15 * spot)]
    if len(near) < 4:
        near = m
    f = near["exercise"].values + (near["close_c"].values - near["close_p"].values) / disc
    # robust centre (drop tails from stale quotes)
    return float(np.median(f))


def build_quotes(date, df=None, T_lo=0.04, T_hi=1.5, k_max=0.16,
                 max_T=6, max_per_T=14, min_per_T=5):
    """Market OTM quotes for one trading ``date``.

    Returns a DataFrame with columns ``T, k, iv, K, F, vega`` (one row per liquid
    OTM contract), selecting up to ``max_T`` maturities in ``[T_lo, T_hi]``.
    """
    df = load_spx() if df is None else df
    date = pd.Timestamp(date)
    day = df[df["date"] == date]
    if len(day) == 0:
        raise ValueError(f"no SPX data on {date.date()}")
    rfr = float(day["RFR"].iloc[0])
    exps = np.sort(day["expiration"].unique())
    rows = []
    chosen = []
    for e in exps:
        sub = day[day["expiration"] == e]
        T = float(sub["T"].iloc[0])
        if not (T_lo <= T <= T_hi):
            continue
        cc = sub[sub["type"] == "call"]; pp = sub[sub["type"] == "put"]
        disc = np.exp(-rfr * T)
        F = _forward(cc, pp, disc)
        if F is None:
            continue
        # OTM: calls above forward, puts below
        otm = pd.concat([cc[cc["exercise"] >= F], pp[pp["exercise"] < F]])
        otm = otm[np.isfinite(otm["IVOL"]) & (otm["IVOL"] > 0.03) & (otm["IVOL"] < 1.5)]
        otm = otm[otm["volume"] > 0]
        otm = otm.assign(k=np.log(otm["exercise"] / F))
        otm = otm[otm["k"].abs() <= k_max]
        if len(otm) < min_per_T:
            continue
        # thin to max_per_T points spread across k
        if len(otm) > max_per_T:
            otm = otm.sort_values("k")
            idx = np.linspace(0, len(otm) - 1, max_per_T).round().astype(int)
            otm = otm.iloc[np.unique(idx)]
        chosen.append((T, e, F, otm))
    if not chosen:
        raise ValueError(f"no usable expiries on {date.date()}")
    # spread the chosen maturities across the available range
    chosen.sort(key=lambda z: z[0])
    if len(chosen) > max_T:
        idx = np.linspace(0, len(chosen) - 1, max_T).round().astype(int)
        chosen = [chosen[i] for i in np.unique(idx)]
    for T, e, F, otm in chosen:
        iv = otm["IVOL"].values.astype(float)
        k = otm["k"].values.astype(float)
        # Black-Scholes-ish vega weight (forward measure, S0=1) to favour ATM
        from iv import bs_vega
        vg = bs_vega(np.exp(k), T, iv, S0=1.0)
        for ki, ivi, vgi, Ki in zip(k, iv, vg, otm["exercise"].values):
            rows.append({"T": T, "k": ki, "iv": ivi, "K": float(Ki),
                         "F": F, "vega": float(max(vgi, 1e-6))})
    q = pd.DataFrame(rows)
    q.attrs["date"] = date
    q.attrs["spot"] = float(day["UND"].iloc[0])
    q.attrs["rfr"] = rfr
    return q


# ---------------------------------------------------------------------------
# Calibration of rough Heston to a date's market quotes
# ---------------------------------------------------------------------------
PNAMES = ["H", "kappa", "theta", "nu", "rho", "v0"]
BLO = np.array([0.02, 0.30, 0.005, 0.10, -0.95, 0.005])
BHI = np.array([0.49, 5.00, 0.160, 1.00, -0.10, 0.090])


def _unpack(z):
    return BLO + (BHI - BLO) / (1.0 + np.exp(-z))


def _pack(mu):
    u = np.clip((np.asarray(mu) - BLO) / (BHI - BLO), 1e-3, 1 - 1e-3)
    return np.log(u / (1.0 - u))


def _groups(quotes):
    Ts = np.sort(quotes["T"].unique())
    return Ts, {T: quotes[quotes["T"] == T] for T in Ts}


def model_iv(mu, groups, price_fn):
    """Model implied vols per maturity. ``price_fn(mu, T, Kc) -> prices``."""
    from iv import implied_vol
    out = {}
    for T, g in groups.items():
        Kc = np.exp(g["k"].values)
        out[T] = implied_vol(price_fn(mu, T, Kc), Kc, T)
    return out


def rmse_bps(mu, groups, price_fn):
    mi = model_iv(mu, groups, price_fn)
    e = np.concatenate([mi[T] - groups[T]["iv"].values for T in groups])
    return 1e4 * float(np.sqrt(np.nanmean(e ** 2)))


def market_inits(quotes):
    """Three market-informed starting points for the optimiser."""
    Ts, groups = _groups(quotes)
    atm = lambda T: float(np.interp(0.0, groups[T]["k"].values, groups[T]["iv"].values))
    v_s, v_l = atm(Ts[0]) ** 2, atm(Ts[-1]) ** 2
    return [np.array([0.09, 1.5, v_l, 0.40, -0.70, v_s]),
            np.array([0.15, 1.0, 1.2 * v_l, 0.60, -0.55, 0.9 * v_s]),
            np.array([0.06, 2.5, 0.8 * v_l, 0.30, -0.80, 1.1 * v_s])]


def calibrate(quotes, price_fn, inits=None, n_restarts=3, max_nfev=70):
    """Calibrate rough Heston to ``quotes`` via vega-weighted IV least squares.

    ``price_fn(mu, T, Kc) -> prices``. Returns dict with ``mu`` (best params),
    ``rmse`` (in-sample, bps), ``nfev`` and ``time`` (seconds).
    """
    import time as _time
    from scipy.optimize import least_squares
    Ts, groups = _groups(quotes)
    inits = (inits or market_inits(quotes))[:n_restarts]

    def resid(z):
        mu = _unpack(z)
        mi = model_iv(mu, groups, price_fn)
        r = []
        for T, g in groups.items():
            w = np.sqrt(g["vega"].values); w = w / w.mean()
            ri = w * (mi[T] - g["iv"].values)
            r.append(ri)
        r = np.concatenate(r)
        r[~np.isfinite(r)] = 1.0          # penalise failed prices, keep LS finite
        return r

    t0 = _time.time(); best = None; nfev = 0
    for mu0 in inits:
        z0 = _pack(np.clip(mu0, BLO + 1e-4, BHI - 1e-4))
        sol = least_squares(resid, z0, max_nfev=max_nfev, diff_step=3e-2)
        nfev += sol.nfev
        mu = _unpack(sol.x); r = rmse_bps(mu, groups, price_fn)
        if best is None or r < best[1]:
            best = (mu, r)
    return {"mu": best[0], "rmse": best[1], "nfev": int(nfev),
            "time": _time.time() - t0}


def weekly_quotes(df=None, min_T=4, T_lo=0.06, T_hi=1.5, k_max=0.16):
    """Market quotes for one trading date per ISO week with a rich-enough surface.

    Returns an ordered dict ``{date_str: quotes}`` over the whole 2013--2025 span;
    weekly sampling keeps the sample large while limiting day-to-day autocorrelation.
    """
    df = load_spx() if df is None else df
    d = pd.Series(np.sort(df["date"].unique()))
    iso = d.dt.isocalendar()
    picks = d.groupby([iso["year"].values, iso["week"].values]).max().values
    out = {}
    for dt in pd.to_datetime(np.sort(picks)):
        try:
            q = build_quotes(dt, df=df, T_lo=T_lo, T_hi=T_hi, k_max=k_max)
        except ValueError:
            continue
        if q["T"].nunique() >= min_T:
            out[str(pd.Timestamp(dt).date())] = q
    return out


def liquid_dates(df=None, n=12, T_lo=0.04, T_hi=1.5, min_T=4, seed=0):
    """Pick ``n`` trading dates spread across the sample with rich surfaces."""
    df = load_spx() if df is None else df
    dates = np.sort(df["date"].unique())
    # quarterly candidates spread over the whole span, then keep the richest
    cand = dates[:: max(1, len(dates) // (4 * n))]
    good = []
    for d in cand:
        try:
            q = build_quotes(d, df=df, T_lo=T_lo, T_hi=T_hi)
        except ValueError:
            continue
        if q["T"].nunique() >= min_T:
            good.append((pd.Timestamp(d), q["T"].nunique(), len(q)))
    good.sort(key=lambda z: z[0])
    if len(good) > n:
        idx = np.linspace(0, len(good) - 1, n).round().astype(int)
        good = [good[i] for i in np.unique(idx)]
    return [g[0] for g in good]
