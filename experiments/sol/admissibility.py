"""A-posteriori admissibility (Abi Jaber-Larsson-Pulido conditions, kernel_admissibility.py) of the
final lifts: the task-aligned lifts of the main and stress families, the amortised lift of the
main family and, when the licensed SPX panel has been processed, the amortised market lift at
every SPX smile. Writes results/sol/kernel_admissibility.log (Sec. 5.5)."""
import numpy as np
from sol_common import OUT, OUT3, benchmark, design_table
from kernel_admissibility import report

log = []
for bench, ms in (("rq2", (1, 2, 3, 4, 6)), ("ood", (1, 2, 3, 4, 6))):
    P, T = benchmark(bench); F = np.load(OUT / f"tal_{bench}_htsol.npy", allow_pickle=True).item()
    for m in ms:
        report(f"{bench} m={m} task-aligned (new)", [(F[m]["w"][c], F[m]["x"][c]) for c in range(len(T))], T, log)
N = np.load(OUT / "net_rq2_tableS.npy", allow_pickle=True).item(); P, T = benchmark("rq2")
for m in (1, 2, 3, 4):
    report(f"rq2 m={m} amortised (new)", [(N[m]["w"][c], N[m]["x"][c]) for c in range(len(T))], T, log)
if (OUT / "spx_calib_wide.npy").exists() and (OUT / "tal_mkt_design_htsol.npy").exists():   # licensed panel processed
    from common import spx_smiles
    S = spx_smiles(); Hs, Ts = S["P"][:, 0], S["T"]
    tab = design_table("tal_mkt_design_htsol.npy", "mkt_design")(Hs, Ts)
    for m in (1, 2, 3, 4):
        report(f"SPX m={m} amortised market (new)", [(tab[m][0][i], tab[m][1][i]) for i in range(len(Ts))], Ts, log)
(OUT3 / "kernel_admissibility.log").write_text("\n".join(log) + "\n")
