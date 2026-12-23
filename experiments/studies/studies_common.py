"""Shared helpers for the second-round revision experiments (results/studies/)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "core")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from common import OUT, benchmark, design_table  # noqa: E402

OUT2 = OUT.parent / "studies"
OUT2.mkdir(parents=True, exist_ok=True)


def bl2_design_file(bench="mkt_design", ms=(1, 2, 3, 4, 6)):
    """Write the BL2 rules of a design grid in the format of a TAL design file, so that
    the same interpolation code (common.design_table) can amortise BL2."""
    R = np.load(OUT / f"rules_{bench}.npy", allow_pickle=True).item()
    C = len(R)
    D = {}
    for m in ms:
        W = np.array([R[c][m]["BL2"][0] for c in range(C)]); X = np.array([R[c][m]["BL2"][1] for c in range(C)])
        ok = np.isfinite(W).all(1) & np.isfinite(X).all(1)
        D[m] = {"w": W, "x": X, "val_loss": np.where(ok, 0.0, np.inf)}
    path = OUT2 / f"bl2_{bench}.npy"
    np.save(path, D, allow_pickle=True)
    return path


def bl2_table(bench="mkt_design", scheme="corrD"):
    """Amortised BL2: the BL2 rules of the design grid interpolated over (H, log T).
    scheme 'corrD' = the interpolation used for the task-aligned table;
    scheme 'lin'   = plain bilinear interpolation of (w T^{1/2-H}, log x T)."""
    path = bl2_design_file(bench)
    if scheme == "corrD":
        return design_table(str(path), bench)
    Pd, Td = benchmark(bench)
    Hs = np.unique(Pd[:, 0]); lTs = np.unique(np.log(Td)); nH, nT = len(Hs), len(lTs)
    D = np.load(path, allow_pickle=True).item()
    cells = {}
    for m in D:
        sc = Td[:, None] ** (0.5 - Pd[:, :1])
        cells[m] = np.concatenate([D[m]["w"] * sc, np.log(D[m]["x"] * Td[:, None])], 1).reshape(nH, nT, -1)

    def f(H, T):
        H = np.atleast_1d(np.asarray(H, float)); T = np.atleast_1d(np.asarray(T, float))
        h = np.clip(np.interp(H, Hs, np.arange(nH)), 0, nH - 1 - 1e-9)
        t = np.clip(np.interp(np.log(T), lTs, np.arange(nT)), 0, nT - 1 - 1e-9)
        i, j = h.astype(int), t.astype(int); fh, ft = (h - i)[:, None], (t - j)[:, None]
        out = {}
        for m, g in cells.items():
            th = ((1 - fh) * (1 - ft) * g[i, j] + fh * (1 - ft) * g[i + 1, j] + (1 - fh) * ft * g[i, j + 1]
                  + fh * ft * g[i + 1, j + 1])
            w = th[:, :m] * T[:, None] ** (H[:, None] - 0.5); x = np.exp(th[:, m:]) / T[:, None]
            o = np.argsort(x, 1)
            out[m] = (np.take_along_axis(w, o, 1), np.take_along_axis(x, o, 1))
        return out
    return f


# ---------------------------------------------------------------------------
# first-order (Laplace) sensitivities of the vega-scaled prices
# ---------------------------------------------------------------------------
def lift_prices(P, T, K, w, x, N, cos_N, L, grade, dev):
    """torch prices [B,k] of SOE kernels (w, x [B,m]) for rows (P [B,6], T [B], K [B,k])."""
    import gpu_pricer as G
    Pt, Tt, Kt = G.as_t(P, dev), G.as_t(T, dev), G.as_t(K, dev)
    om, a, b = G.cos_grid(Pt, Tt, cos_N, L)
    return G.cos_prices(G.lift_cf(om, G.as_t(w, dev), G.as_t(x, dev), Pt, Tt, N, grade), om, a, b, Kt)


def jvp_sens(P, T, K, wb, xb, x_new=None, N=1600, cos_N=256, L=12.0, grade=2.0, dev=None, chunk=4000):
    """d price / d eps at eps = 0 for the kernel  K_base + eps * e^{-x_new tau}  (x_new [B]),
    or, with x_new=None, for (1 + eps) K_base (the 'y' of the first-order problem).
    Exact forward-mode derivative of the discrete pricer. Returns numpy [B,k]."""
    import torch
    from torch.func import jvp
    import gpu_pricer as G
    out = []
    for s in range(0, len(T), chunk):
        sl = slice(s, min(len(T), s + chunk))
        Pt, Tt, Kt = G.as_t(P[sl], dev), G.as_t(T[sl], dev), G.as_t(K[sl], dev)
        om, a, b = G.cos_grid(Pt, Tt, cos_N, L)
        wbt, xbt = G.as_t(wb[sl], dev), G.as_t(xb[sl], dev)
        if x_new is None:
            f = lambda e: G.cos_prices(G.lift_cf(om, wbt * (1 + e[:, None]), xbt, Pt, Tt, N, grade), om, a, b, Kt)
        else:
            xe = torch.cat([xbt, G.as_t(x_new[sl], dev)[:, None]], 1)
            f = lambda e: G.cos_prices(G.lift_cf(om, torch.cat([wbt, e[:, None]], 1), xe, Pt, Tt, N, grade),
                                       om, a, b, Kt)
        e0 = torch.zeros(len(Tt), dtype=G.DT, device=dev)
        _, d = jvp(f, (e0,), (torch.ones_like(e0),))
        out.append(d.cpu().numpy())
    return np.concatenate(out, 0)


# ---------------------------------------------------------------------------
# SOL_START=1: rerun with the task-aligned lifts started from the sensitivity-optimal lift
# (merged by validation, results/core/tal_*_htsol.npy); outputs go to results/sol
# ---------------------------------------------------------------------------
import os  # noqa: E402
SOL_START = os.environ.get("QF_SOL_START", "1") == "1"
OUTX = (OUT.parent / "sol") if SOL_START else OUT2
OUTX.mkdir(parents=True, exist_ok=True)
MKT_TAL = "tal_mkt_design_htsol.npy" if SOL_START else "tal_mkt_design_htfinal.npy"
