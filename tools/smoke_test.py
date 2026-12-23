"""Fast installation check (CPU, about a minute). Exits non-zero on failure.

    python tools/smoke_test.py

1. the fractional-Adams pricer reproduces closed-form Heston at H = 1/2;
2. a dense sinc lift and the fractional-Adams pricer agree on a rough configuration;
3. the exact L2 kernel error reproduces the BL2 value stored with the shipped rules;
4. the amortised (corrD) table rebuilt from the shipped design-grid lifts equals the
   shipped amortised lift of the main family;
5. every table of the synthetic study is regenerated from results/ and matches reference/
   (the SPX tables need the licensed panel, see DATA_AVAILABILITY.md).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "core")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


t0 = time.time()
import rough_heston as RH, gpu_pricer as G, kernel_rules as KR, iv as IV  # noqa: E402,E401
from common import OUT, benchmark, design_table, TEST_K  # noqa: E402

# 1. H = 1/2: fractional Adams vs closed-form Heston
p = RH.HestonParams(0.5, 1.5, 0.04, 0.4, -0.7, 0.04)
K = np.exp(np.array([-0.2, -0.1, 0.0, 0.1, 0.15])); T = 0.5
pc = RH.cos_price(lambda u: RH.heston_cf_closed(u, p, T), T, K, N=160, L=10.0, var_proxy=0.5 * (p.v0 + p.theta))
pf = RH.price(p, T, K, mode="frac", N=800)
check("Adams = closed-form Heston at H=1/2", np.max(np.abs(pf - pc)) < 1e-6, f"(max |diff| {np.max(np.abs(pf - pc)):.1e})")

# 2. rough configuration: dense sinc lift vs fractional Adams (same Fourier grid)
P = np.array([[0.1, 1.5, 0.04, 0.4, -0.7, 0.04]]); Tb = np.array([0.5]); Kb = TEST_K[None, :]
dev = "cpu"
w, x = KR.sinc_rule(0.1, 0.5)
fr = G.price_batch(P, Tb, Kb, mode="frac", N=1600, cos_N=256, L=12.0, device=dev).numpy()
li = G.price_batch(P, Tb, Kb, mode="lift", w=w[None], x=x[None], N=3200, grade=2.0, cos_N=256, L=12.0, device=dev).numpy()
d = 1e4 * np.nanmax(np.abs(G.otm_iv(fr, Kb, Tb) - G.otm_iv(li, Kb, Tb)))
check("sinc lift ~ fractional Adams (rough, H=0.1)", d < 0.05, f"(max IV diff {d:.4f} bps)")

# 3. exact kernel error of the shipped BL2 rules
Pr, Tr = benchmark("rq2")
R = np.load(OUT / "rules_rq2.npy", allow_pickle=True).item()
med = np.median([KR.rel_l2(Pr[c, 0], Tr[c], *R[c][4]["BL2"]) for c in range(len(Tr))])
check("BL2 kernel relL2 (m=4, main family)", abs(med - 0.2290) < 5e-4, f"(median {med:.4f}, paper 0.229)")

# 4. amortised table
tab = design_table("tal_design_htsol.npy", "design")(Pr[:, 0], Tr)
ref = np.load(OUT / "net_rq2_tableS.npy", allow_pickle=True).item()
dm = max(np.max(np.abs(tab[m][1] - ref[m]["x"]) / ref[m]["x"]) for m in ref)
check("amortised corrD table rebuilt from the design-grid lifts", dm < 1e-10, f"(max rel node diff {dm:.1e})")

# 5. tables
r = subprocess.run([sys.executable, str(ROOT / "tools" / "paper_tables.py"), "--check"], capture_output=True, text=True)
summary = [l.strip() for l in r.stdout.splitlines() if l.startswith(("main_tables", "extra_tables", "numbers.json", "  DIFF"))]
check("paper tables regenerated and equal to reference", r.returncode == 0, "\n      " + "\n      ".join(summary or [r.stderr[-1000:]]))

print(f"{'all checks passed' if ok else 'SOME CHECKS FAILED'} in {time.time() - t0:.0f} s")
sys.exit(0 if ok else 1)
