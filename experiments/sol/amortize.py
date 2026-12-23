"""Amortised task-aligned lift of RQ3 from the merged design file (tal_design_htsol.npy):
net_rq2_tableS.npy (interpolation scheme of the paper, corrD) and net_rq2_tableS-naive.npy
(plain bilinear interpolation of log-weights and log-rates); evaluate.py reads them as NET-*."""
import numpy as np
from sol_common import OUT, benchmark, design_table

P, T = benchmark("rq2")
for scheme, name in (("corrD", "tableS"), ("theta", "tableS-naive")):
    tab = design_table("tal_design_htsol.npy", "design", scheme=scheme)(P[:, 0], T)
    np.save(OUT / f"net_rq2_{name}.npy", {m: {"w": w, "x": x} for m, (w, x) in tab.items()}, allow_pickle=True)
    print("saved", f"net_rq2_{name}.npy", sorted(tab))
