"""Final task-aligned lift of a family: for every (H,T) and m, the candidate with the smallest
VALIDATION loss among all fitted lifts (old starts BL2+/L2+/continuation, signed variant from
BL2, and the new start from the sensitivity-optimal lift). All candidates are re-evaluated on the
validation tasks with ONE common solver per m (the family's training solver), so the losses are
comparable. Test data are never used. Output: results/core/tal_{bench}_{name}.npy."""
import argparse, time
from pathlib import Path
import numpy as np, torch
from sol_common import OUT, OUT3, BENCH, benchmark, task_data
from common import VAL_K
import gpu_pricer as G, task_lift as TL

ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True)
ap.add_argument("--cands", required=True, help="comma list of tal files (relative to results/core or absolute)")
ap.add_argument("--name", default="htsol"); ap.add_argument("--chunk", type=int, default=50)
a = ap.parse_args()
s = BENCH[a.bench]; dev = G.default_device(); t0 = time.time()
P, T = benchmark(a.bench); C = len(T)
_, Pva, _, prv, _, vva = task_data(a.bench)
N_m = dict(kv.split(":") for kv in s["tal"].split("--N_m ")[1].split()[0].split(","))
N0 = int(s["tal"].split("--N ")[1].split()[0])
val = TL.TaskSet(Pva, T, np.tile(VAL_K, (C, 1)), prv, vva, dev, N=N0, cos_N=s["cos"], L=s["L"], grade=2.0, signed=True)
files = [Path(f) if f.startswith("/") else OUT / f for f in a.cands.split(",")]
F = {f.stem: np.load(f, allow_pickle=True).item() for f in files}
out = {}
for m in s["ms"]:
    val.N = int(N_m.get(str(m), N0))
    names, losses, W, X = [], [], [], []
    for nm, D in F.items():
        if m not in D:
            continue
        w, x = np.asarray(D[m]["w"], float), np.asarray(D[m]["x"], float)
        th = np.concatenate([w, np.log(np.clip(x, 1e-10, None))], 1)
        with torch.no_grad():
            r = val.residual_rep(G.as_t(th, dev)[None], a.chunk)[0]
        v = (r ** 2).sum(1).cpu().numpy()
        v = np.where(np.isfinite(v) & np.isfinite(th).all(1), v, np.inf)
        names.append(nm); losses.append(v); W.append(w); X.append(x)
    L = np.stack(losses); best = L.argmin(0)
    out[m] = {"w": np.stack([W[best[c]][c] for c in range(C)]), "x": np.stack([X[best[c]][c] for c in range(C)]),
              "val_loss": L[best, np.arange(C)], "source": np.array([names[b] for b in best]),
              "cand_val": {nm: L[i] for i, nm in enumerate(names)}, "N": val.N, "grade": 2.0}
    neg = np.mean((out[m]["w"] < 0).any(1))
    print(f"m={m}: solver N={val.N}; chosen " + ", ".join(f"{nm}: {np.mean(best == i):.2f}" for i, nm in enumerate(names))
          + f"; signed (a negative weight) {neg:.2f}; median val loss "
          + ", ".join(f"{nm} {np.median(L[i]):.3e}" for i, nm in enumerate(names)) + f" -> final {np.median(L[best, np.arange(C)]):.3e}",
          flush=True)
np.save(OUT / f"tal_{a.bench}_{a.name}.npy", out, allow_pickle=True)
print(f"saved tal_{a.bench}_{a.name}.npy ({time.time()-t0:.0f}s)")
