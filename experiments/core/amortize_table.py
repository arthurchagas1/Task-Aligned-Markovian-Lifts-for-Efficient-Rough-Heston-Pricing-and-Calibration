"""Amortised TAL for a benchmark: bilinear (H, log T) table of the TAL fits on a design grid.
Writes net_{bench}_{name}.npy (picked up by evaluate.py as NET-{name})."""
import argparse
import numpy as np
from common import OUT, benchmark, design_table

ap = argparse.ArgumentParser(); ap.add_argument("--bench", default="rq2")
ap.add_argument("--tal", default="tal_design_ht_multi.npy"); ap.add_argument("--design", default="design")
ap.add_argument("--name", default="tableD")
ap.add_argument("--scheme", default="corrD", help="corrD (paper) | naive | theta")
a = ap.parse_args()
P, T = benchmark(a.bench)
tab = design_table(a.tal, a.design, scheme=a.scheme)(P[:, 0], T)
np.save(OUT / f"net_{a.bench}_{a.name}.npy", {m: {"w": w, "x": x} for m, (w, x) in tab.items()}, allow_pickle=True)
print("saved", f"net_{a.bench}_{a.name}.npy", sorted(tab))
