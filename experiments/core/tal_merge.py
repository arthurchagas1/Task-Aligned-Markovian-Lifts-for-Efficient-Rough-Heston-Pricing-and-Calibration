"""Final TAL-(H,T) per benchmark: for each m take the most accurate training solver
available (largest N; graded grid), and within it choose per configuration between the
positive and the signed fit by VALIDATION loss (never by test error).
Writes tal_{bench}_htfinal.npy with a per-config 'source'."""
import argparse
import numpy as np
from common import OUT

ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="rq2")
ap.add_argument("--files", default="", help="comma list; default: all tal_{bench}_ht*.npy except htfinal")
ap.add_argument("--out", default="", help="output file (default tal_{bench}_htfinal.npy)")
a = ap.parse_args()
files = a.files.split(",") if a.files else sorted(f.name for f in OUT.glob(f"tal_{a.bench}_ht*.npy")
                                                  if "htfinal" not in f.name)
cands = {}
for f in files:
    D = np.load(OUT / f, allow_pickle=True).item()
    for m, r in D.items():
        cands.setdefault(m, []).append((f, r, r.get("N", 1000), r.get("grade", 1.0)))
out = {}
for m in sorted(cands):
    top = max((N, g) for _, _, N, g in cands[m])
    cs = [(f, r) for f, r, N, g in cands[m] if (N, g) == top]
    V = np.stack([np.asarray(r["val_loss"], float) for _, r in cs], 0)       # [k, C]
    V = np.where(np.isfinite(V), V, np.inf)
    best = V.argmin(0)
    C = V.shape[1]; mm = max(r["w"].shape[1] for _, r in cs)
    w = np.stack([cs[best[c]][1]["w"][c] for c in range(C)]); x = np.stack([cs[best[c]][1]["x"][c] for c in range(C)])
    src = np.array([cs[best[c]][0] for c in range(C)])
    out[m] = {"w": w, "x": x, "val_loss": V[best, np.arange(C)], "source": src, "N": top[0], "grade": top[1]}
    print(f"m={m}: solver N={top[0]} grade={top[1]}; candidates {[f for f, _ in cs]}; chosen "
          + ", ".join(f"{f}: {np.mean(src == f):.2f}" for f, _ in cs), flush=True)
np.save(OUT / (a.out or f"tal_{a.bench}_htfinal.npy"), out, allow_pickle=True)
