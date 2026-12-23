"""Computational cost of pricing with a lift versus the exact fractional pricer.

Accuracy-cost frontier on the main family (150 configurations, test strikes):
  * fractional Adams on a uniform grid with N steps;
  * lifted Riccati (ETD-RK2) with N steps on a uniform (grade 1) or graded (grade 2)
    grid, for BL2, the task-aligned lift (TAL-htfinal) and the amortised lift (tableD).
Accuracy is the worst-strike IV error (bps) against the certified reference, on the
reference Fourier grid (COS 512, L = 16), so it contains only the time-stepping and the
kernel error. Cost is the wall time to price one smile (8 strikes) on one CPU thread,
measured on the reference Fourier grid and on the default one (COS 160, L = 10), plus
the batched throughput on a GPU.

    python cost_bench.py --stage acc  --workers 24     # accuracy, parallel over configurations
    python cost_bench.py --stage time                  # single-thread CPU timing (sequential)
    python cost_bench.py --stage gpu                   # batched GPU throughput
    python cost_bench.py --stage summary               # frontier, time to accuracy, set-up costs
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd

from common import OUT, TEST_K, benchmark

# SOL_START=1: task-aligned lift started from the sensitivity-optimal lift (merged by validation) and its table
SOL_START = os.environ.get("QF_SOL_START", "1") == "1"
SUF = "_sol" if SOL_START else ""

NS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
NS_ADAMS = [n for n in NS if n <= 4096]     # O(N^2): 8192 adds little and dominates the run
MS = [1, 2, 3, 4, 6]
GRADES = [1.0, 2.0]
LIFTS = {"BL2": MS, "TAL": MS, "Amortised": [1, 2, 3, 4]}


def load_lifts(C):
    """{(method, m): (W [C,m], X [C,m])}"""
    rules = np.load(OUT / "rules_rq2.npy", allow_pickle=True).item()
    tal = np.load(OUT / ("tal_rq2_htsol.npy" if SOL_START else "tal_rq2_htfinal.npy"), allow_pickle=True).item()
    net = np.load(OUT / ("net_rq2_tableS.npy" if SOL_START else "net_rq2_tableD.npy"), allow_pickle=True).item()
    out = {}
    for m in MS:
        W = np.zeros((C, m)); X = np.ones((C, m))
        for c in range(C):
            w, x = rules[c][m]["BL2"]; W[c, :len(w)] = w; X[c, :len(x)] = x
        out[("BL2", m)] = (W, X)
        out[("TAL", m)] = (np.array([tal[m]["w"][c] for c in range(C)]), np.array([tal[m]["x"][c] for c in range(C)]))
    for m in LIFTS["Amortised"]:
        out[("Amortised", m)] = (np.array([net[m]["w"][c] for c in range(C)]), np.array([net[m]["x"][c] for c in range(C)]))
    return out


def worst_err(iv, ref, mask):
    """worst-strike error (bps) per row; a failed inversion at a valid strike counts as inf."""
    bad = mask & ~np.isfinite(iv)
    e = np.where(mask, np.abs(iv - ref), np.nan) * 1e4
    e = np.nanmax(np.where(bad, np.inf, e), axis=1)
    return e


def acc_worker(c):
    import torch
    torch.set_num_threads(1)
    import gpu_pricer as G
    P, T = benchmark("rq2"); C = len(T)
    Z = np.load(OUT / "ref_certified_rq2.npz"); COS, LL = int(Z["cos"]), float(Z["L"])
    ref, mask = Z["ref_iv"][c:c + 1], Z["mask"][c:c + 1]
    K = TEST_K[None, :]
    L = load_lifts(C); keys = list(L)
    mmax = max(L[k][0].shape[1] for k in keys)
    W = np.zeros((len(keys), mmax)); X = np.ones((len(keys), mmax))
    for i, k in enumerate(keys):                        # zero-weight padding leaves the lift unchanged
        w, x = L[k][0][c], L[k][1][c]; W[i, :len(w)] = w; X[i, :len(x)] = x
    B = len(keys)
    res = {}
    for N in NS:
        with np.errstate(all="ignore"):
            if N in NS_ADAMS:
                pr = G.price_batch(P[c:c + 1], T[c:c + 1], K, mode="frac", N=N, cos_N=COS, L=LL, device="cpu").numpy()
                res[("Adams", 0, N, 1.0)] = float(worst_err(G.otm_iv(pr, K, T[c:c + 1]), ref, mask)[0])
            for g in GRADES:
                pr = G.price_batch(np.repeat(P[c:c + 1], B, 0), np.repeat(T[c:c + 1], B), np.repeat(K, B, 0),
                                   mode="lift", w=W, x=X, N=N, cos_N=COS, L=LL, grade=g, device="cpu").numpy()
                e = worst_err(G.otm_iv(pr, np.repeat(K, B, 0), np.repeat(T[c:c + 1], B)), np.repeat(ref, B, 0), np.repeat(mask, B, 0))
                for i, (name, m) in enumerate(keys):
                    res[(name, m, N, g)] = float(e[i])
    return c, res


def stage_acc(a):
    from concurrent.futures import ProcessPoolExecutor
    P, T = benchmark("rq2"); C = len(T)
    t0 = time.time(); A = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (c, r) in enumerate(ex.map(acc_worker, range(C), chunksize=1)):
            for k, v in r.items():
                A.setdefault(k, np.full(C, np.nan))[c] = v
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{C} configurations ({time.time() - t0:.0f}s)", flush=True)
    np.save(OUT / f"cost_acc_rq2{SUF}.npy", A, allow_pickle=True)
    print(f"accuracy done in {time.time() - t0:.0f}s -> cost_acc_rq2.npy")


def _timeit(fn, min_total=0.2, min_rep=3, max_rep=30):
    t = time.perf_counter(); fn(); t1 = time.perf_counter() - t   # warm-up; a call over 1 s is timed once
    if t1 > 1.0:
        return t1
    ts = []
    while len(ts) < min_rep or (sum(ts) < min_total and len(ts) < max_rep):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
        if ts[-1] > 5 and len(ts) >= 1:
            break
    return float(np.median(ts))


def stage_time(a):
    import torch
    torch.set_num_threads(1)
    import gpu_pricer as G
    P, T = benchmark("rq2"); C = len(T)
    L = load_lifts(C); K = TEST_K[None, :]
    cs = [int(np.argsort(T)[C // 2])]                  # cost does not depend on the parameters at fixed N and COS grid
    rows = []
    for cos_N, LL in ((512, 16.0), (160, 10.0)):
        for N in NS:
            for c in cs:
                if N in NS_ADAMS:
                    f = lambda: G.price_batch(P[c:c + 1], T[c:c + 1], K, mode="frac", N=N, cos_N=cos_N, L=LL, device="cpu")
                    rows.append(dict(method="Adams", m=0, N=N, grade=1.0, cos=cos_N, c=c, sec=_timeit(f)))
                for m in MS:
                    w, x = L[("TAL", m)][0][c:c + 1], L[("TAL", m)][1][c:c + 1]
                    for g in GRADES:
                        f = lambda: G.price_batch(P[c:c + 1], T[c:c + 1], K, mode="lift", w=w, x=x, N=N, cos_N=cos_N,
                                                  L=LL, grade=g, device="cpu")
                        rows.append(dict(method="lift", m=m, N=N, grade=g, cos=cos_N, c=c, sec=_timeit(f)))
            print(f"  cos {cos_N} N {N}: Adams {np.median([r['sec'] for r in rows if r['method'] == 'Adams' and r['N'] == N and r['cos'] == cos_N] or [np.nan]) * 1e3:.2f} ms, "
                  f"lift m=4 {np.median([r['sec'] for r in rows if r['method'] == 'lift' and r['m'] == 4 and r['N'] == N and r['cos'] == cos_N]) * 1e3:.2f} ms", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_time_cpu.csv", index=False)
    # set-up cost of the amortised lift: one table lookup per (H, T)
    from common import design_table
    tab = design_table("tal_design_ht_multi.npy", "design")
    Hq, Tq = P[:, 0], T
    t = time.perf_counter(); [tab(Hq[i:i + 1], Tq[i:i + 1]) for i in range(C)]; tl = (time.perf_counter() - t) / C
    print(f"amortised lift lookup: {tl * 1e3:.3f} ms per (H, T) (all m at once)")
    np.save(OUT / "cost_lookup.npy", {"lookup_sec": tl}, allow_pickle=True)


def stage_gpu(a):
    import torch
    import gpu_pricer as G
    dev = G.default_device(); assert dev.type == "cuda" if hasattr(dev, "type") else str(dev).startswith("cuda")
    P, T = benchmark("rq2"); C = len(T)
    L = load_lifts(C); Kt = np.tile(TEST_K, (C, 1))
    free = torch.cuda.mem_get_info()[0]
    rows = []
    sub = 30                                            # configurations used for the Adams throughput
    for cos_N, LL in ((512, 16.0), (160, 10.0)):
        for N in (256, 1024, 4096):
            bs = max(1, min(sub, int(0.25 * free / ((N + 1) * cos_N * 16 * 4))))   # h, f and temporaries of the Adams solver

            def frac():
                for s in range(0, sub, bs):
                    G.price_batch(P[s:s + bs], T[s:s + bs], Kt[s:s + bs], mode="frac", N=N, cos_N=cos_N, L=LL, device=dev)
                torch.cuda.synchronize()
            rows.append(dict(method="Adams", m=0, N=N, cos=cos_N, batch=bs, sec_per_smile=_timeit(frac, 0.5, 1, 3) / sub))
            for m in MS:
                W, X = L[("TAL", m)]

                def lift():
                    G.price_batch(P, T, Kt, mode="lift", w=W, x=X, N=N, cos_N=cos_N, L=LL, grade=2.0, device=dev)
                    torch.cuda.synchronize()
                rows.append(dict(method="lift", m=m, N=N, cos=cos_N, batch=C, sec_per_smile=_timeit(lift, 0.5, 2, 5) / C))
            print(f"  gpu cos {cos_N} N {N}: Adams {rows[-len(MS) - 1]['sec_per_smile'] * 1e3:.3f} ms/smile (batch {bs}), "
                  f"lift m=4 {rows[-2]['sec_per_smile'] * 1e3:.4f} ms/smile", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cost_time_gpu.csv", index=False)


def tal_fit_seconds(log):
    """total optimisation time (s) per m in a tal_fit log."""
    out = {}
    for line in open(OUT / log):
        mm = re.match(r"m=(\d+) init=.*\((\d+)s\)", line.strip())
        if mm:
            out[int(mm.group(1))] = out.get(int(mm.group(1)), 0) + int(mm.group(2))
    return out


def stage_summary(a):
    A = np.load(OUT / f"cost_acc_rq2{SUF}.npy", allow_pickle=True).item()
    tc = pd.read_csv(OUT / "cost_time_cpu.csv")
    tcpu = tc.groupby(["method", "m", "N", "grade", "cos"])["sec"].median()

    def cpu_sec(method, m, N, g, cos=512):
        return float(tcpu[("Adams", 0, N, 1.0, cos)] if method == "Adams" else tcpu[("lift", m, N, g, cos)])

    rows = []
    for (name, m, N, g), e in A.items():
        rows.append(dict(method=name, m=m, N=N, grade=g, median=np.median(e), q90=np.percentile(e, 90),
                         max=np.max(e), cpu_ms=1e3 * cpu_sec(name, m, N, g), cpu_ms_cos160=1e3 * cpu_sec(name, m, N, g, 160)))
    F = pd.DataFrame(rows).sort_values(["method", "m", "grade", "N"])
    F.to_csv(OUT / f"cost_frontier_rq2{SUF}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("== accuracy (worst-strike bps vs certified reference) and single-thread CPU ms per smile (COS 512)")
    for (name, g), d in F.groupby(["method", "grade"]):
        piv = d.pivot(index="m", columns="N", values="median")
        print(f"\n-- {name}, grade {g}: median worst-strike error (bps) by N")
        print(piv.map(lambda v: f"{v:.3g}").to_string())
    print("\n-- CPU ms per smile (COS 512 / COS 160)")
    print(tc.groupby(["method", "m", "grade", "cos", "N"])["sec"].median().unstack("N").mul(1e3).round(3).to_string())
    u = np.load(OUT / "ref_certified_rq2.npz")["u"]
    print(f"\nreference uncertainty u: median {np.median(u):.4f} bps, q90 {np.percentile(u, 90):.4f}")

    # time to accuracy: cheapest (N, grade) of each engine reaching median and q90 targets
    out = []
    for stat in ("median", "q90"):
        for eps in (1.0, 0.1, 0.03, 0.01):
            ok = F[F[stat] <= eps]
            for name in ["Adams", "BL2", "TAL", "Amortised"]:
                for m in ([0] if name == "Adams" else LIFTS[name]):
                    d = ok[(ok.method == name) & (ok.m == m)]
                    if len(d):
                        r = d.loc[d.cpu_ms.idxmin()]
                        out.append(dict(stat=stat, eps=eps, method=name, m=m, N=int(r.N), grade=r.grade, cpu_ms=r.cpu_ms,
                                        cpu_ms_cos160=r.cpu_ms_cos160, err=r[stat]))
    TA = pd.DataFrame(out)
    TA.to_csv(OUT / f"cost_time_to_accuracy_rq2{SUF}.csv", index=False)
    print("\n== cheapest setting reaching the target (single-thread CPU ms per smile, COS 512)")
    for (stat, eps), d in TA.groupby(["stat", "eps"], sort=False):
        best = d.loc[d.cpu_ms.idxmin()]
        ad = d[d.method == "Adams"]
        line = ", ".join(f"{r.method}{'' if r.m == 0 else f' m={r.m}'} {r.cpu_ms:.2f}ms (N={r.N}, g={r.grade:g})" for r in d.itertuples())
        sp = f" | speed-up best lift vs Adams {ad.cpu_ms.iloc[0] / d[d.method != 'Adams'].cpu_ms.min():.1f}x" if len(ad) and (d.method != "Adams").any() else ""
        print(f"{stat} <= {eps:g} bps: {line}{sp}")

    # set-up costs
    rules = np.load(OUT / "rules_rq2.npy", allow_pickle=True).item(); C = len(rules)
    print("\n== set-up cost per (H, T)")
    for m in MS:
        tb = np.array([rules[c][m]["t_BL2"] for c in range(C)])
        print(f"  m={m}: BL2 (authors' code, CPU) median {np.median(tb):.3f}s max {tb.max():.2f}s; "
              f"L2+ median {np.median([rules[c][m]['t_OL2+'] for c in range(C)]):.1f}s")
    for log, n in (("tal_rq2_ht.log", 150), ("tal_rq2_ht_cont.log", 150), ("tal_design_ht_multi.log", 143)):
        if (OUT / log).exists():
            s = tal_fit_seconds(log)
            print(f"  {log}: GPU optimisation seconds per m (all {n} (H,T) at once): {s}; per (H,T): "
                  + ", ".join(f"m={m} {v / n:.1f}s" for m, v in s.items()))
    if (OUT / "cost_lookup.npy").exists():
        print(f"  amortised lift lookup: {np.load(OUT / 'cost_lookup.npy', allow_pickle=True).item()['lookup_sec'] * 1e3:.3f} ms per (H, T)")
    if (OUT / "cost_time_gpu.csv").exists():
        g = pd.read_csv(OUT / "cost_time_gpu.csv")
        print("\n== GPU batched ms per smile")
        print(g.groupby(["method", "m", "cos", "N"])["sec_per_smile"].median().unstack("N").mul(1e3).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["acc", "time", "gpu", "summary"])
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    {"acc": stage_acc, "time": stage_time, "gpu": stage_gpu, "summary": stage_summary}[a.stage](a)
