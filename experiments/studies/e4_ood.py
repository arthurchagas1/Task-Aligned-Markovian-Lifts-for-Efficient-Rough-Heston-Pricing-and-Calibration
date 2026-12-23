"""E4: out-of-distribution generalisation without retraining.

The lift is the amortised task-aligned lift of RQ3 (corrD table of the design-grid fits),
trained only under the main prior (H 0.05-0.25, kappa 0.3-3, theta 0.02-0.08, nu 0.2-0.5,
rho -0.9..-0.3, v0 0.02-0.08) on the design (H, T) in [0.04, 0.26] x [0.09, 2.2]. It is
evaluated, unchanged, on families where ONE quantity is moved progressively away:
  eta shifts (training-prior misspecification; H, T stay inside the design):
      rho, nu, v0 fixed at values from the edge of the main range to far outside;
  extrapolation in H or T (outside the design; the table clamps to its edge cells):
      H fixed (0.02 .. 0.45) or T fixed (0.025 .. 5).
All other parameters are drawn from the main prior; N_CFG configurations per level.
Also: the stress family (50 configurations) priced with the main-trained table.
BL2 is computed at every configuration (it needs no training).
Reference: certified as in certify_ref.py (Adams COS 512/L 16, 1x and 2x, sinc cross-check,
OTM price floor 1e-7). Error: worst-strike IV error on TEST strikes (bps).

--stage rules : configurations + BL2 rules (CPU)
--stage ref   : certified references (GPU)
--stage eval  : errors and summary (GPU)"""
import argparse, os, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")               # before numpy: one BLAS thread per process
import numpy as np, pandas as pd
from studies_common import OUT, OUT2, benchmark, design_table
from common import TEST_K
import data as D

N_CFG = 40
LEVELS = ([("rho", v) for v in (-0.90, -0.95, -0.99, -0.30, -0.15, 0.0)]
          + [("nu", v) for v in (0.5, 0.7, 1.0, 1.5)]
          + [("v0", v) for v in (0.08, 0.15, 0.3, 0.5, 0.02, 0.01)]
          + [("H", v) for v in (0.25, 0.30, 0.35, 0.40, 0.45, 0.05, 0.03, 0.02)]
          + [("T", v) for v in (2.0, 3.0, 4.0, 5.0, 0.1, 0.06, 0.04, 0.025)])
IN_RANGE = {"rho": (-0.90, -0.30), "nu": (0.2, 0.5), "v0": (0.02, 0.08), "H": (0.05, 0.25), "T": (0.1, 2.0)}
# file variant: SOL_START=1 -> task-aligned lifts started from the sensitivity-optimal lift (results/sol)
V = ({"design": "tal_design_htsol.npy", "rq3_eval": "eval_rq2_solT.npy", "rq3_name": "NET-tableS",
      "ood_eval": "eval_ood_sol.npy", "ood_name": "TAL-htsol", "out": OUT2.parent / "sol"}
     if os.environ.get("QF_SOL_START", "1") == "1" else
     {"design": "tal_design_ht_multi.npy", "rq3_eval": "eval_rq2_tableD.npy", "rq3_name": "NET-tableD",
      "ood_eval": "eval_ood_final.npy", "ood_name": "TAL-htfinal", "out": OUT2})
MS_TAB, MS_BL2 = [1, 2, 3, 4], [1, 2, 3, 4, 6]


def configs():
    P, T, lev = [], [], []
    for li, (k, v) in enumerate(LEVELS):
        p = D.sample_params(N_CFG, D.RANGES, seed=9000 + li)
        t = np.exp(np.random.default_rng(9500 + li).uniform(np.log(0.1), np.log(2.0), N_CFG))
        if k == "T":
            t[:] = v
        else:
            p[:, D.PARAM_KEYS.index(k)] = v
        P.append(p); T.append(t); lev += [li] * N_CFG
    return np.concatenate(P), np.concatenate(T), np.array(lev)


def rule_one(args):
    import kernel_rules as KR
    i, H, T = args
    out = {}
    for m in MS_BL2:
        w, x, flag = KR.bb_rule_info(H, m, T, "BL2")
        out[m] = (w, x, flag)
    return i, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="rules")
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--chunk", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    P, T, lev = configs(); C = len(T); Kt = np.tile(TEST_K, (C, 1))
    if a.stage == "rules":
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = "1"
        os.environ.setdefault("BB_TIMEOUT", "20")
        from concurrent.futures import ProcessPoolExecutor
        R = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for i, out in ex.map(rule_one, [(i, P[i, 0], T[i]) for i in range(C)], chunksize=4):
                R[i] = out
        np.save(OUT2 / "e4_rules.npy", R, allow_pickle=True)
        fl = np.array([[R[i][m][2] != "ok" for m in MS_BL2] for i in range(C)])
        print(f"{C} configs, BL2 rules in {time.time()-t0:.0f}s; fallback share by m {fl.mean(0).round(3)}")
        raise SystemExit

    import gpu_pricer as G, kernel_rules as KR
    dev = G.default_device()
    COS, LL = 512, 16.0
    if a.stage == "ref":
        Nh = G.default_N(G.as_t(P, dev), G.as_t(T, dev), COS, LL).cpu().numpy(); order = np.argsort(Nh)
        res = {}
        for mult in (1, 2):
            pr = np.full(Kt.shape, np.nan)
            for s in range(0, C, a.chunk):
                b = order[s:s + a.chunk]
                pr[b] = G.price_batch(P[b], T[b], Kt[b], mode="frac", N=int(Nh[b].max()) * mult, cos_N=COS, L=LL,
                                      device=dev).cpu().numpy()
            res[f"frac_x{mult}"] = pr; print(f"frac x{mult} ({time.time()-t0:.0f}s)", flush=True)
        pr = np.full(Kt.shape, np.nan)
        for s in range(0, C, 25):
            b = order[s:s + 25]
            rr = [KR.sinc_rule(P[i, 0], T[i]) for i in b]
            pr[b] = G.price_batch(P[b], T[b], Kt[b], mode="lift", w=np.array([r[0] for r in rr]),
                                  x=np.array([r[1] for r in rr]), N=6400, grade=2.0, cos_N=COS, L=LL,
                                  device=dev).cpu().numpy()
        res["sinc_N6400"] = pr; print(f"sinc ({time.time()-t0:.0f}s)", flush=True)
        iv = {k: G.otm_iv(v, Kt, T) for k, v in res.items()}
        mask = (res["frac_x2"] >= 1e-7) & np.isfinite(iv["frac_x2"])
        us = 1e4 * np.maximum(np.abs(iv["frac_x2"] - iv["frac_x1"]), np.abs(iv["frac_x2"] - iv["sinc_N6400"]))
        np.savez(OUT2 / "e4_ref.npz", ref_iv=iv["frac_x2"], ref_price=res["frac_x2"], mask=mask, u_strike=us,
                 **{f"iv_{k}": v for k, v in iv.items()})
        print(f"done ({time.time()-t0:.0f}s); masked {1-mask.mean():.3f}")
        raise SystemExit

    # ---------------------------------------------------------------- eval
    Z = np.load(OUT2 / "e4_ref.npz")
    cert = Z["mask"] & (Z["u_strike"] <= 0.1)               # strikes whose reference is certified to 0.1 bp
    ref = np.where(cert, Z["ref_iv"], np.nan)
    u = np.nanmax(np.where(cert, Z["u_strike"], np.nan), 1)
    R = np.load(OUT2 / "e4_rules.npy", allow_pickle=True).item()
    tab = design_table(V["design"], "design")(P[:, 0], T)
    Nh = G.default_N(G.as_t(P, dev), G.as_t(T, dev), COS, LL).cpu().numpy(); order = np.argsort(Nh)

    def price(Pp, Tp, Kp, W, X, Nhp, ordp):
        out = np.full(Kp.shape, np.nan)
        for s in range(0, len(Tp), 50):
            b = ordp[s:s + 50]
            out[b] = G.price_batch(Pp[b], Tp[b], Kp[b], mode="lift", w=W[b], x=X[b], N=2 * int(Nhp[b].max()),
                                   cos_N=COS, L=LL, device=dev).cpu().numpy()
        return G.otm_iv(out, Kp, Tp)

    def pad(rl):
        m = max(len(w) for w, *_ in rl); W = np.zeros((len(rl), m)); X = np.ones((len(rl), m))
        for i, (w, x, *_) in enumerate(rl):
            W[i, :len(w)] = w; X[i, :len(x)] = x
        return W, X

    E = {}
    for m in MS_TAB:
        E[("TAL-table", m)] = np.nanmax(1e4 * np.abs(price(P, T, Kt, *tab[m], Nh, order) - ref), 1)
    for m in MS_BL2:
        E[("BL2", m)] = np.nanmax(1e4 * np.abs(price(P, T, Kt, *pad([R[i][m] for i in range(C)]), Nh, order) - ref), 1)
    print(f"priced ({time.time()-t0:.0f}s)", flush=True)
    # in-distribution baseline: the 150 main configurations (same table, same BL2)
    Eb = np.load(OUT / V["rq3_eval"], allow_pickle=True).item()["E"]
    Ef = np.load(OUT / "eval_rq2_final.npy", allow_pickle=True).item()["E"]
    base = {("TAL-table", m): Eb[(V["rq3_name"], m)] for m in MS_TAB}
    base.update({("BL2", m): Ef[("BL2", m)] for m in MS_BL2})
    # stress family with the main-trained table (no retraining) vs the stress-retrained lift
    Po, To = benchmark("ood"); Ko = np.tile(TEST_K, (len(To), 1))
    Zo = np.load(OUT / "ref_certified_ood.npz"); refo = np.where(Zo["mask"], Zo["ref_iv"], np.nan)
    tabo = design_table(V["design"], "design")(Po[:, 0], To)
    Nho = G.default_N(G.as_t(Po, dev), G.as_t(To, dev), COS, LL).cpu().numpy(); oo = np.argsort(Nho)
    Eo = np.load(OUT / V["ood_eval"], allow_pickle=True).item()["E"]
    stress = {("TAL-table (main-trained)", m): np.nanmax(1e4 * np.abs(price(Po, To, Ko, *tabo[m], Nho, oo) - refo), 1)
              for m in MS_TAB}
    stress.update({("TAL stress-retrained", m): Eo[(V["ood_name"], m)] for m in MS_TAB})
    stress.update({("BL2", m): Eo[("BL2", m)] for m in MS_TAB})
    np.save(V["out"] / "e4_eval.npy", {"E": E, "lev": lev, "levels": LEVELS, "u": u, "stress": stress, "P": P, "T": T},
            allow_pickle=True)

    rows = []
    groups = [("main (in-distribution, 150)", None)] + [(f"{k}={v:g}", li) for li, (k, v) in enumerate(LEVELS)]
    for gname, li in groups:
        for m in MS_TAB:
            et = base[("TAL-table", m)] if li is None else E[("TAL-table", m)][lev == li]
            eb = base[("BL2", m)] if li is None else E[("BL2", m)][lev == li]
            ok = np.isfinite(et) & np.isfinite(eb)
            k = gname.split("=")[0]
            rows.append({"level": gname, "axis": "main" if li is None else k,
                         "inside_training": li is None or (IN_RANGE[k][0] <= LEVELS[li][1] <= IN_RANGE[k][1]),
                         "m": m, "n": int(ok.sum()), "TAL_median": np.nanmedian(et), "TAL_q90": np.nanpercentile(et, 90),
                         "BL2_median": np.nanmedian(eb), "BL2_q90": np.nanpercentile(eb, 90),
                         "win_vs_BL2": np.mean(et[ok] < eb[ok]), "TAL<=1bp": np.mean(et[ok] <= 1),
                         "BL2<=1bp": np.mean(eb[ok] <= 1), "TAL<=0.1bp": np.mean(et[ok] <= 0.1),
                         "BL2<=0.1bp": np.mean(eb[ok] <= 0.1)})
    df = pd.DataFrame(rows)
    b = df[df.axis == "main"].set_index("m")["TAL_median"]
    df["TAL_degradation_x"] = df["TAL_median"] / df["m"].map(b)
    df.to_csv(V["out"] / "e4_eval.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    print(df.round(4).to_string(index=False))
    rs = []
    for (name, m), e in stress.items():
        rs.append({"method": name, "m": m, "median": np.nanmedian(e), "q90": np.nanpercentile(e, 90),
                   "win_vs_BL2": np.mean(e < stress[("BL2", m)]) if name != "BL2" else np.nan,
                   "<=1bp": np.mean(e <= 1)})
    rs = pd.DataFrame(rs).sort_values(["m", "method"]); rs.to_csv(V["out"] / "e4_stress.csv", index=False)
    print("\nstress family (50): main-trained table vs stress-retrained lift vs BL2")
    print(rs.round(4).to_string(index=False))
    print(f"reference u (bps): median {np.nanmedian(u):.4f} q90 {np.nanpercentile(u, 90):.4f}; "
          f"configs with no certified strike: {np.mean(~np.isfinite(u)):.3f}")
