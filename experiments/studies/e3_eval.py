"""E3 (c): compare kernel-optimal, sensitivity-optimal and task-aligned lifts on the main
family (150 configurations, held-out TEST strikes, certified reference).

  kernel-optimal : BL2 (authors' code), L2+ (OL2+, exact L2, positive weights)
  sensitivity-opt: SOL+ (positive), SOL-signed            (e3_sol.py)
  task-aligned   : TAL+ standard (positive, inits BL2+/OL2+/continuation; tal_rq2_ht m1-2,
                   tal_rq2_ht_cont m3-4, tal_rq2_ht_cont6 m6), TAL final (validation-selected
                   positive/signed), TAL+ from SOL+ (single initialisation, tal_fit --init_file)
Reported: test error, kernel relative L2 error, first-order objective (same interpolated
sensitivities for every lift), states needed, optimisation cost."""
import re
import numpy as np, pandas as pd
from studies_common import OUT, OUT2, benchmark
from common import TEST_K
import gpu_pricer as G, kernel_rules as KR, metrics as MET
from e3_sol import problem

dev = G.default_device()
P, T = benchmark("rq2"); C = len(T); Kt = np.tile(TEST_K, (C, 1))
Z = np.load(OUT / "ref_certified_rq2.npz"); ref = np.where(Z["mask"], Z["ref_iv"], np.nan)
COS, LL = int(Z["cos"]), float(Z["L"])
MS = [1, 2, 3, 4, 6]
R = np.load(OUT / "rules_rq2.npy", allow_pickle=True).item()
ld = lambda f: np.load(f, allow_pickle=True).item()
lifts = {"BL2": {m: [R[c][m]["BL2"] for c in range(C)] for m in MS},
         "L2+": {m: [R[c][m]["OL2+"] for c in range(C)] for m in MS}}
for name, f in (("SOL+", OUT2 / "e3_SOLpos.npy"), ("SOL-signed", OUT2 / "e3_SOL_signed.npy"),
                ("TAL+ from SOL+", OUT2 / "tal_rq2_ht_fromSOL.npy"), ("TAL final", OUT / "tal_rq2_htfinal.npy")):
    d = ld(f); lifts[name] = {m: [(d[m]["w"][c], d[m]["x"][c]) for c in range(C)] for m in d}
std = {1: ("tal_rq2_ht.npy", "TAL-ht"), 2: ("tal_rq2_ht.npy", "TAL-ht"), 3: ("tal_rq2_ht_cont.npy", "TAL-ht_cont"),
       4: ("tal_rq2_ht_cont.npy", "TAL-ht_cont"), 6: ("tal_rq2_ht_cont6.npy", "TAL-ht_cont6")}
lifts["TAL+ standard"] = {m: [(ld(OUT / f)[m]["w"][c], ld(OUT / f)[m]["x"][c]) for c in range(C)]
                          for m, (f, _) in std.items()}
Ev = ld(OUT / "eval_rq2_final.npy")["E"]


def price_rules(rl):
    m = max(len(w) for w, _ in rl)
    W = np.zeros((C, m)); X = np.ones((C, m))
    for c, (w, x) in enumerate(rl):
        W[c, :len(w)] = w; X[c, :len(x)] = x
    iv = np.full((C, len(TEST_K)), np.nan)
    for s in range(0, C, 50):
        sl = slice(s, min(C, s + 50))
        N = int(G.default_N(G.as_t(P[sl], dev), G.as_t(T[sl], dev), COS, LL).max().item()) * 2
        pr = G.price_batch(P[sl], T[sl], Kt[sl], mode="lift", w=W[sl], x=X[sl], N=N, cos_N=COS, L=LL,
                           device=dev).cpu().numpy()
        iv[sl] = G.otm_iv(pr, Kt[sl], T[sl])
    return iv


PB = [problem(c) for c in range(C)]


def first_order_rms(w, x, c):
    sp, yc, lo, hi = PB[c]
    A = sp(np.clip(np.log(np.asarray(x) * T[c]), lo, hi)).T
    r = A @ np.asarray(w) - yc
    return 1e4 * np.sqrt(r @ r / len(yc))


E = {}
for name, per_m in lifts.items():
    for m, rl in per_m.items():
        if name == "BL2":
            E[(name, m)] = Ev[("BL2", m)]
        elif name == "TAL final":
            E[(name, m)] = Ev[("TAL-htfinal", m)]
        elif name == "TAL+ standard":
            E[(name, m)] = Ev[(std[m][1], m)]
        elif name == "L2+":
            E[(name, m)] = Ev[("OL2+", m)]
        else:
            E[(name, m)] = np.nanmax(1e4 * np.abs(price_rules(rl) - ref), 1)
    print("evaluated", name, flush=True)
np.save(OUT2 / "e3_eval.npy", {"E": E}, allow_pickle=True)

# optimisation cost
sens = np.load(OUT2 / "e3_sens_rq2.npz"); t_grid = float(sens["seconds"]) / C


def log_times(f):
    out = {}
    for line in open(OUT / f):
        g = re.match(r"m=(\d+) init=(\S+): med val loss (\S+) -> (\S+) \((\d+)s\)", line.strip())
        if g:
            out.setdefault(int(g.group(1)), []).append((g.group(2), float(g.group(3)), float(g.group(4)), int(g.group(5))))
    return out


lt = {**log_times("tal_rq2_ht.log"), **log_times("tal_rq2_ht_cont.log"), **log_times("tal_rq2_ht_cont6.log")}
fs = ld(OUT2 / "tal_rq2_ht_fromSOL.npy")
sol = {"SOL+": ld(OUT2 / "e3_SOLpos.npy"), "SOL-signed": ld(OUT2 / "e3_SOL_signed.npy")}
rows = []
for (name, m), e in E.items():
    rl = lifts[name][m]
    row = {"method": name, "m": m, "median": np.nanmedian(e), "q90": np.nanpercentile(e, 90),
           "frac<=0.1bp": np.mean(e <= 0.1), "frac<=0.01bp": np.mean(e <= 0.01),
           "relL2": np.median([KR.rel_l2(P[c, 0], T[c], *rl[c]) for c in range(C)]),
           "first_order_rms": np.median([first_order_rms(*rl[c], c) for c in range(C)]),
           "neg_w": np.mean([np.min(rl[c][0]) < 0 for c in range(C)])}
    if name != "BL2":
        pc = MET.paired_comparison(e, E[("BL2", m)])
        row.update(win_vs_BL2=pc["win_rate_a_better"], ratio_BL2=pc["median_speedup_x"])
    if name != "TAL+ standard" and ("TAL+ standard", m) in E:
        row["win_vs_TAL+std"] = np.mean(e < E[("TAL+ standard", m)])
    if name in sol:
        row["cost"] = f"{t_grid:.0f} s GPU (grid, all m) + {np.median(sol[name][m]['seconds']):.1f} s CPU"
    elif name == "TAL+ standard":
        row["cost"] = f"{sum(v[3] for v in lt.get(m, [])) / C:.1f} s GPU ({len(lt.get(m, []))} inits)"
    elif name == "TAL+ from SOL+":
        a = fs[m]["all"]["FILE"]
        row["cost"] = (f"SOL + {a['seconds'] / C:.1f} s GPU (1 init); val loss {np.median(a['val_hist'][0]):.2e}"
                       f" -> {np.median(a['val_hist'][-1]):.2e}")
    rows.append(row)
tab = pd.DataFrame(rows).sort_values(["m", "median"])
tab.to_csv(OUT2 / "e3_eval.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 80)
print(tab.round(4).to_string(index=False))
print("\nstandard TAL inits (median val loss start -> end, seconds for 150 configs):")
for m, v in sorted(lt.items()):
    print(f"  m={m}: " + "; ".join(f"{i}: {a:.2e} -> {b:.2e} ({s}s)" for i, a, b, s in v))
print("\nstates needed (median over configs; inf = not reached with m<=6):")
for thr in (1.0, 0.1, 0.01):
    line = []
    for name in lifts:
        ms = sorted(m for (n_, m) in E if n_ == name)
        need = np.array([min([m for m in ms if E[(name, m)][c] <= thr], default=np.inf) for c in range(C)])
        line.append(f"{name} {np.median(need):g}")
    print(f"  {thr:g} bp: " + ", ".join(line))
