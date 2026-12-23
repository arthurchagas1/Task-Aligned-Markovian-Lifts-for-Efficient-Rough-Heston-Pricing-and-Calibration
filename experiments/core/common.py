"""Shared definitions: benchmarks, strike grids, SPX inputs and the amortised (H, log T) table.

Outputs of the core pipeline go to results/core/ (results root: environment variable QF_RESULTS)."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import data as D

RESULTS = Path(os.environ.get("QF_RESULTS", ROOT / "results")).resolve()   # results root
OUT = RESULTS / "core"                                                   # core pipeline outputs
OUT.mkdir(parents=True, exist_ok=True)

# strike grids (K/F): fit / validation / test are pairwise disjoint
FIT_K = np.exp(np.array([-0.17, -0.125, -0.08, -0.035, 0.01, 0.055, 0.10, 0.145]))
VAL_K = np.exp(np.array([-0.15, -0.05, 0.03, 0.13]))
TEST_K = np.exp(np.array([-0.20, -0.11, -0.06, -0.02, 0.0, 0.04, 0.085, 0.16]))
M_GRID = [1, 2, 3, 4, 6]


def rq2_configs():
    """Main family: 150 configurations (parameters seed 101, maturities rng(7))."""
    P = D.sample_params(150, D.RANGES, seed=101)
    rng = np.random.default_rng(7)
    T = np.exp(rng.uniform(np.log(0.1), np.log(2.0), 150))
    return P, T


def ood_configs():
    """Stress family: 50 configurations (small H, rho near -1, short T; seed 22)."""
    rng = np.random.default_rng(22)
    P = D.sample_params(50, D.OOD_RANGES, seed=22)
    T = np.exp(rng.uniform(np.log(0.03), np.log(0.10), 50))
    return P, T


def design_grid(nH=11, nT=13, H_range=(0.04, 0.26), T_range=(0.09, 2.2)):
    """Regular (H, log T) design for amortisation (only H and T matter in TAL-(H,T);
    the other parameters are placeholders at the prior midpoint)."""
    Hs = np.linspace(*H_range, nH); Ts = np.exp(np.linspace(np.log(T_range[0]), np.log(T_range[1]), nT))
    HH, TT = np.meshgrid(Hs, Ts, indexing="ij")
    mid = [np.mean(D.RANGES[k]) for k in D.PARAM_KEYS]
    P = np.tile(mid, (HH.size, 1)); P[:, 0] = HH.ravel()
    return P, TT.ravel()


def benchmark(name):
    return {"rq2": rq2_configs, "ood": ood_configs, "design": design_grid,
            "mkt_design": lambda: mkt_design_grid()}[name]()


# ---------------------------------------------------------------------------
# SPX (RQ4): recalibrated surfaces, market-range design and empirical task prior
# ---------------------------------------------------------------------------
MKT_SPLIT = "2019-01-01"          # task prior uses weeks before; later weeks are out-of-time for TAL


def spx_calib():
    """{date: record} of the widened-bounds exact calibration (spx_calibrate.py)."""
    return np.load(OUT / "spx_calib_wide.npy", allow_pickle=True).item()


def mkt_prior_pool():
    R = spx_calib()
    return np.array([R[d]["mu"] for d in sorted(R) if d < MKT_SPLIT])


def mkt_prior_sample(n, seed, H=None, knn=0):
    """Empirical market prior: bootstrap of calibrated parameter vectors (pre-2019 weeks);
    keeps the joint structure (e.g. the kappa-theta ridge). H is overwritten by the caller.
    knn > 0 (diagnostic): draw only from the knn pool weeks whose calibrated H is closest
    to H, i.e. an empirical conditional prior Pi(eta | H)."""
    pool = mkt_prior_pool(); rng = np.random.default_rng(seed)
    if knn and H is not None:
        pool = pool[np.argsort(np.abs(pool[:, 0] - H), kind="stable")[:knn]]
    return pool[rng.integers(0, len(pool), n)].copy()


def mkt_design_grid(nH=12, nT=10, H_range=(0.02, 0.499), T_range=(0.06, 1.5)):
    """Market-range (H, log T) design covering what the SPX calibrator can reach."""
    Hs = np.linspace(*H_range, nH); Ts = np.exp(np.linspace(np.log(T_range[0]), np.log(T_range[1]), nT))
    HH, TT = np.meshgrid(Hs, Ts, indexing="ij")
    P = np.tile(np.median(mkt_prior_pool(), 0), (HH.size, 1)); P[:, 0] = HH.ravel()
    return P, TT.ravel()


def spx_smiles(max_k=14):
    """All (date, maturity) smiles of the recalibrated SPX surfaces, cached.
    Returns dict: date [S], P [S,6] (calibrated params), T [S], K [S,max_k] (K/F, padded
    with 1.0), kmask [S,max_k] (real quote), iv_mkt [S,max_k]."""
    path = OUT / "spx_smiles.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
    import market as M
    R = spx_calib(); wq = M.weekly_quotes()
    rows = []
    for d in sorted(R):
        q = wq[d]
        for T, g in q.groupby("T"):
            k = g["k"].values[:max_k]; n = len(k)
            K = np.ones(max_k); K[:n] = np.exp(k); km = np.zeros(max_k, bool); km[:n] = True
            iv = np.full(max_k, np.nan); iv[:n] = g["iv"].values[:max_k]
            rows.append((d, R[d]["mu"], float(T), K, km, iv))
    out = {"date": np.array([r[0] for r in rows]), "P": np.array([r[1] for r in rows]),
           "T": np.array([r[2] for r in rows]), "K": np.array([r[3] for r in rows]),
           "kmask": np.array([r[4] for r in rows]), "iv_mkt": np.array([r[5] for r in rows])}
    np.savez(path, **out)
    return out


def design_table(tal_file, design="design", scheme="corrD", tau=0.1):
    """Amortised TAL over a regular (H, log T) design of TAL fits. Returns
    f(H[n], T[n]) -> {m: (w[n,m], x[n,m])}.

    Scaled units x~ = x T, w~ = w T^{1/2-H} (an exact T-rescaling of a rule is the
    identity in these units).  scheme:
      "corrD" (default): nodes = bilinear interpolation of log x~; weights = the exact
          L2-optimal weights of those nodes at the query (H, T) (closed form,
          kernel_rules.opt_weights, unconstrained) + bilinear interpolation of the cells'
          task corrections w~_TAL - w~_L2.  Only branch-consistent corners are combined:
          valid fits with the same active-node structure (no / one collapsed weight) whose
          nodes are within `tau` decades of the nearest valid corner; weights renormalised.
      "theta": plain bilinear interpolation of (log w~, log x~) (kept for comparison).
      "naive": plain bilinear interpolation of the unscaled (log w, log x); this is the
          "naive table" of the paper (Table RQ3), no branch handling.
    Invalid cells (non-finite or val_loss >= 1e-3) are never used (except by "naive")."""
    if scheme == "naive":
        return _naive_table(tal_file, design)
    import kernel_rules as KR
    Pd, Td = benchmark(design)
    Hs = np.unique(Pd[:, 0]); lTs = np.unique(np.log(Td)); nH, nT = len(Hs), len(lTs)
    D = np.load(OUT / tal_file, allow_pickle=True).item()
    Hc, Tc = Pd[:, 0], Td
    l2w = lambda H, T, x: KR.opt_weights(H, T, x, positive=False, ridge=1e-14)[0]
    cells, labels = {}, {}
    for m in D:
        w, x = np.asarray(D[m]["w"], float), np.asarray(D[m]["x"], float)
        vl = np.asarray(D[m]["val_loss"], float)
        valid = np.isfinite(vl) & (vl < 1e-3) & np.isfinite(w).all(1) & np.isfinite(x).all(1)
        collapsed = np.abs(w).min(1) < 1e-6 * np.abs(w).max(1)
        labels[m] = np.where(valid, collapsed.astype(int).astype(str), "invalid").reshape(nH, nT)
        w = np.where(valid[:, None], w, 1.0); x = np.where(valid[:, None], x, 1.0)
        sc = Tc[:, None] ** (0.5 - Hc[:, None])
        lx = np.log(x * Tc[:, None])
        if scheme == "theta":
            g = np.concatenate([np.log(np.clip(w * sc, 1e-12, None)), lx], 1)
        else:
            wl = np.stack([l2w(Hc[c], Tc[c], x[c]) for c in range(len(Tc))]) * sc
            g = np.concatenate([w * sc - wl, lx], 1)
        cells[m] = g.reshape(nH, nT, -1)

    def f(H, T):
        H = np.atleast_1d(np.asarray(H, float)); T = np.atleast_1d(np.asarray(T, float)); lT = np.log(T)
        h = np.clip(np.interp(H, Hs, np.arange(nH)), 0, nH - 1 - 1e-9)
        t = np.clip(np.interp(lT, lTs, np.arange(nT)), 0, nT - 1 - 1e-9)
        i, j = h.astype(int), t.astype(int); fh, ft = h - i, t - j
        corners = [(i, j, (1 - fh) * (1 - ft)), (i + 1, j, fh * (1 - ft)), (i, j + 1, (1 - fh) * ft),
                   (i + 1, j + 1, fh * ft)]
        n = len(H); out = {}
        for m, g in cells.items():
            cw = np.stack([c[2] for c in corners], 1)                                   # [n,4]
            if scheme == "theta":
                th = sum(cw[:, k:k + 1] * g[c[0], c[1]] for k, c in enumerate(corners))
                w = np.exp(th[:, :m]) * T[:, None] ** (H[:, None] - 0.5)
            else:
                cl = np.stack([labels[m][c[0], c[1]] for c in corners], 1)
                ref = np.where(cl == "invalid", -1.0, cw).argmax(1)
                gc = np.stack([g[c[0], c[1]][:, m:] for c in corners], 1)               # [n,4,m]
                keep = ((cl == cl[np.arange(n), ref][:, None]) & (cl != "invalid")
                        & (np.abs(gc - gc[np.arange(n), ref][:, None]).max(2) < tau * np.log(10)))
                cw = np.where(keep, cw, 0.0); cw = cw / np.clip(cw.sum(1, keepdims=True), 1e-300, None)
                th = sum(cw[:, k:k + 1] * g[c[0], c[1]] for k, c in enumerate(corners))
                none = ~keep.any(1)                                # all corners invalid: nearest valid cell
                if none.any():
                    vi, vj = np.where(labels[m] != "invalid")
                    for k in np.where(none)[0]:
                        q = np.argmin((vi - h[k]) ** 2 + (vj - t[k]) ** 2)
                        th[k] = g[vi[q], vj[q]]
            x = np.exp(th[:, m:]) / T[:, None]
            if scheme != "theta":
                w = (np.stack([l2w(H[k], T[k], x[k]) for k in range(n)])
                     + th[:, :m] * T[:, None] ** (H[:, None] - 0.5))
            o = np.argsort(x, 1)
            out[m] = (np.take_along_axis(w, o, 1), np.take_along_axis(x, o, 1))
        return out
    return f


def _naive_table(tal_file, design="design"):
    """Naive amortisation: bilinear interpolation of theta = (log w, log x) over the regular
    (H, log T) design (clamped to the box)."""
    Pd, Td = benchmark(design)
    Hs = np.unique(Pd[:, 0]); lTs = np.unique(np.log(Td)); nH, nT = len(Hs), len(lTs)
    D = np.load(OUT / tal_file, allow_pickle=True).item()
    grids = {m: np.concatenate([np.log(np.clip(D[m]["w"], 1e-12, None)), np.log(D[m]["x"])], 1).reshape(nH, nT, -1)
             for m in D}

    def f(H, T):
        H = np.atleast_1d(np.asarray(H, float)); lT = np.log(np.atleast_1d(np.asarray(T, float)))
        h = np.clip(np.interp(H, Hs, np.arange(nH)), 0, nH - 1 - 1e-9)
        t = np.clip(np.interp(lT, lTs, np.arange(nT)), 0, nT - 1 - 1e-9)
        i, j = h.astype(int), t.astype(int); fh, ft = (h - i)[:, None], (t - j)[:, None]
        out = {}
        for m, g in grids.items():
            th = ((1 - fh) * (1 - ft) * g[i, j] + fh * (1 - ft) * g[i + 1, j]
                  + (1 - fh) * ft * g[i, j + 1] + fh * ft * g[i + 1, j + 1])
            w = np.exp(th[:, :m]); x = np.exp(th[:, m:]); o = np.argsort(x, 1)
            out[m] = (np.take_along_axis(w, o, 1), np.take_along_axis(x, o, 1))
        return out
    return f
