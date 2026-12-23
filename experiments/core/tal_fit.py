"""Fit task-aligned lifts (TAL) for every benchmark config and m.

  --mode ht   : TAL-(H,T). Conditions only on (H,T), like BL2. Tasks are n_train
                fresh draws of the remaining parameters from the family prior (same
                H, T as the config); validation on n_val other draws and VAL strikes.
                The benchmark config itself is never used (fair vs BL2).
  --mode inst : TAL-instance (oracle diagnostic). Fit on the config's own parameters
                at FIT strikes, select on VAL strikes; test strikes stay held out.

Initialisations: BL2+ and OL2+ (from build_rules); the better by validation wins.
"""
import argparse, time
from pathlib import Path
import numpy as np, torch
from common import OUT, FIT_K, VAL_K, M_GRID, benchmark, mkt_prior_sample
import data as D, gpu_pricer as G, task_lift as TL, iv as IV, kernel_rules as KR

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default="rq2"); ap.add_argument("--mode", default="ht")
ap.add_argument("--n_train", type=int, default=24); ap.add_argument("--n_val", type=int, default=8)
ap.add_argument("--iters", type=int, default=40); ap.add_argument("--ref_mult", type=int, default=4)
ap.add_argument("--chunk", type=int, default=50); ap.add_argument("--m", default=",".join(map(str, M_GRID)))
ap.add_argument("--inits", default="BL2+,OL2+"); ap.add_argument("--tag", default="")
ap.add_argument("--cos", type=int, default=256); ap.add_argument("--L", type=float, default=12.0)
ap.add_argument("--N", type=int, default=800); ap.add_argument("--signed", action="store_true")
ap.add_argument("--grade", type=float, default=1.0, help="time-grid grading of the training solver (2 = graded)")
ap.add_argument("--N_m", default="", help="per-m solver steps, e.g. 4:2000,6:3000 (default --N)")
ap.add_argument("--cont_from", default="", help="FILE:M - continuation start from the m=M solution in a saved tal file")
ap.add_argument("--prep_only", action="store_true", help="only build the cached task reference prices")
ap.add_argument("--price_floor", type=float, default=0.0, help="drop task strikes with reference OTM price below this (OOD)")
ap.add_argument("--cont", action="store_true", help="also initialise m from the (m-1) TAL solution + node"); ap.add_argument("--ref_N", type=int, default=3200)
ap.add_argument("--prior_knn", type=int, default=0, help="mkt_design: conditional prior from the k pool weeks nearest in H (diagnostic)")
ap.add_argument("--init_file", default="", help="extra initialisation: .npy dict {m: {'w': [C,m], 'x': [C,m]}} (init name FILE)")
ap.add_argument("--out_dir", default="", help="write the fitted lifts here instead of results/core")
a = ap.parse_args()
dev = G.default_device(); print("device", dev, flush=True)
P, T = benchmark(a.bench); C = len(T)
prior = D.OOD_RANGES if a.bench == "ood" else D.RANGES
rules = np.load(OUT / f"rules_{a.bench}.npy", allow_pickle=True).item()


def tasks_for(mode, n, seed, strikes):
    """params [C,n,6]; strikes [C,k]."""
    if mode == "inst":
        Pt = P[:, None, :].copy()
    else:
        rng = np.random.default_rng(seed)
        draw = (lambda n_, s_, h_: mkt_prior_sample(n_, s_, h_, a.prior_knn)) if a.bench == "mkt_design" else \
               (lambda n_, s_, h_: D.sample_params(n_, prior, seed=s_))
        Pt = np.stack([draw(n, int(rng.integers(1 << 31)), P[c, 0]) for c in range(C)], 0)
        Pt[:, :, 0] = P[:, None, 0]                    # same H as the config
    return Pt, np.tile(strikes, (C, 1))


def ref_prices(Pt, strikes):
    """Reference OTM prices + vegas [C,n,k] from the dense sinc-quadrature lift
    (independent of the fractional-Adams engine used to certify the TEST reference;
    the two agree to ~1e-3 bps on the benchmark)."""
    Cn, n = Pt.shape[:2]
    Pf = Pt.reshape(-1, 6); Tf = np.repeat(T, n); Kf = np.repeat(strikes, n, 0)
    out = np.empty((len(Pf), strikes.shape[1]))
    for s in range(0, len(Pf), 96):
        sl = range(s, min(len(Pf), s + 96))
        rr = [KR.sinc_rule(Pf[i, 0], Tf[i]) for i in sl]
        W = np.array([r[0] for r in rr]); X = np.array([r[1] for r in rr])
        sl = slice(s, min(len(Pf), s + 96))
        out[sl] = G.price_batch(Pf[sl], Tf[sl], Kf[sl], mode="lift", w=W, x=X, N=a.ref_N, grade=2.0,
                                cos_N=a.cos, L=a.L, device=dev).cpu().numpy()
    ivs = G.otm_iv(out, Kf, Tf)
    veg = np.array([IV.bs_vega(Kf[i], Tf[i], np.nan_to_num(ivs[i], nan=0.2)) for i in range(len(Kf))])
    return out.reshape(Cn, n, -1), veg.reshape(Cn, n, -1)


t0 = time.time()
cache = OUT / f"taltasks_{a.bench}_{a.mode}_n{a.n_train}_{a.n_val}_c{a.cos}{f'_knn{a.prior_knn}' if a.prior_knn else ''}.npz"
if cache.exists():
    z = np.load(cache); Ptr, Pva = z["Ptr"], z["Pva"]; prf, vtr, prv, vva = z["prf"], z["vtr"], z["prv"], z["vva"]
else:
    Ptr, Ktr = tasks_for(a.mode, a.n_train, 1000, FIT_K)
    Pva, Kva = tasks_for(a.mode, a.n_val, 2000, VAL_K)
    prf, vtr = ref_prices(Ptr, Ktr); prv, vva = ref_prices(Pva, Kva)
    np.savez(cache, Ptr=Ptr, Pva=Pva, prf=prf, vtr=vtr, prv=prv, vva=vva)
print(f"reference task prices ready ({time.time()-t0:.0f}s)", flush=True)
if a.prep_only:
    raise SystemExit
nf_tr, nf_va = ~np.isfinite(prf), ~np.isfinite(prv)    # non-finite task references (extreme prior draws): masked
if nf_tr.any() or nf_va.any():
    print(f"masking non-finite task references: {nf_tr.mean():.4f} train / {nf_va.mean():.4f} val", flush=True)
    prf = np.where(nf_tr, 0.0, prf); vtr = np.where(nf_tr, np.inf, vtr)
    prv = np.where(nf_va, 0.0, prv); vva = np.where(nf_va, np.inf, vva)
if a.price_floor > 0:                                   # zero residual on ill-posed (deep-wing) strikes
    print(f"price floor {a.price_floor:g}: masking {np.mean(prf < a.price_floor):.3f} train / "
          f"{np.mean(prv < a.price_floor):.3f} val task-strikes", flush=True)
    vtr = np.where(prf < a.price_floor, np.inf, vtr); vva = np.where(prv < a.price_floor, np.inf, vva)

train = TL.TaskSet(Ptr, T, np.tile(FIT_K, (C, 1)), prf, vtr, dev, N=a.N, cos_N=a.cos, L=a.L, grade=a.grade, signed=a.signed)
val = TL.TaskSet(Pva, T, np.tile(VAL_K, (C, 1)), prv, vva, dev, N=a.N, cos_N=a.cos, L=a.L, grade=a.grade, signed=a.signed)
N_m = {int(k): int(v) for k, v in (kv.split(":") for kv in a.N_m.split(",") if kv)}
ok = np.isfinite(prf).all((1, 2)) & np.isfinite(prv).all((1, 2))
print(f"valid configs {ok.sum()}/{C}; train N={train.N}, val N={val.N}", flush=True)

def cont_init(prev, m):
    """Continuation: previous TAL solution (m' < m nodes) + extra nodes placed beyond the
    fastest rate with small weights (a 'node insertion' step)."""
    w, x = prev["w"], prev["x"]
    k = m - w.shape[1]
    xs = [x]; ws = [w]
    for j in range(k):
        xs.append(x[:, -1:] * 6.0 ** (j + 1)); ws.append(np.maximum(w[:, -1:], 1e-6) * 0.3 ** (j + 1))
    return np.concatenate(ws, 1), np.concatenate(xs, 1)


out = {}
prev_sol = None
if a.cont_from:
    f_, m_ = a.cont_from.split(":")
    prev_sol = np.load(OUT / f_, allow_pickle=True).item()[int(m_)]
    print(f"continuation start: {f_} m={m_}", flush=True)
for m in [int(v) for v in a.m.split(",")]:
    train.N = val.N = N_m.get(m, a.N)
    print(f"m={m}: solver N={train.N} grade={a.grade}", flush=True)
    best = None; allsol = {}
    inits = [v for v in a.inits.split(",") if v] + (["CONT"] if (a.cont and prev_sol is not None) else [])
    if a.init_file:
        inits.append("FILE")
    for init in inits:
        if init == "CONT":
            wc_, xc_ = cont_init(prev_sol, m)
            th0 = np.stack([TL.wx_to_theta(wc_[c], xc_[c], signed=a.signed) for c in range(C)], 0)
        elif init == "FILE":
            F_ = np.load(a.init_file, allow_pickle=True).item()[m]
            th0 = np.stack([TL.wx_to_theta(F_["w"][c], F_["x"][c], signed=a.signed) for c in range(C)], 0)
        else:
            th0 = np.stack([TL.wx_to_theta(*rules[c][m][init], signed=a.signed) for c in range(C)], 0)
        t1 = time.time()
        th, hist = TL.lm_fit(train, val, th0, iters=a.iters, chunk=a.chunk)
        v_end = hist["val"][-1]; v0 = hist["val"][0]
        print(f"m={m} init={init}: med val loss {np.median(v0):.3e} -> {np.median(v_end):.3e} "
              f"({time.time()-t1:.0f}s)", flush=True)
        wi, xi = TL.theta_to_wx(th, signed=a.signed)
        allsol[init] = {"w": wi, "x": xi, "val_loss": v_end, "val_hist": np.array(hist["val"]),
                        "seconds": time.time() - t1}            # every init kept (branch-consistent tables)
        if best is None:
            best = (th, v_end, np.full(C, init, dtype=object))
        else:
            better = v_end < best[1]
            best = (np.where(better[:, None], th, best[0]), np.where(better, v_end, best[1]),
                    np.where(better, init, best[2]))
    w, x = TL.theta_to_wx(best[0], signed=a.signed)
    out[m] = {"w": w, "x": x, "val_loss": best[1], "init": best[2], "N": train.N, "grade": a.grade, "all": allsol}
    prev_sol = out[m]
    np.save((Path(a.out_dir) if a.out_dir else OUT) / f"tal_{a.bench}_{a.mode}{a.tag}.npy", out, allow_pickle=True)
print(f"done ({time.time()-t0:.0f}s)")
