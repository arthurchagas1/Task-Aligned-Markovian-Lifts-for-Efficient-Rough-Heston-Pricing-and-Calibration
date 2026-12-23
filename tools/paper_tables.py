"""Regenerate every table of the paper from the files in results/ and compare them with reference/.

    python tools/paper_tables.py            # writes results/tables/
    python tools/paper_tables.py --check    # ... and compares with reference/ (exit code 1 on a difference)

1. experiments/sol/main_tables.py     -> results/tables/main_tables.tex
   Tables 2, 4, 5, 6 and 7 (RQ1, RQ2, RQ3, RQ4, cost).
2. experiments/studies/make_tables.py -> results/tables/extra_tables.tex
   tables of the additional studies (first-order expansion, sensitivity-optimal lifts,
   calibration, out of distribution, arbitrage and admissibility).
3. the numbers below                  -> results/tables/numbers.md, numbers.json
   reference accuracy, Table 3 (numerical rank) and the SPX recalibration / H profile.

No pricing is done: the script only reads outputs of the experiment scripts and runs in
seconds on a laptop. Tables and numbers whose inputs are derived from the licensed SPX panel
are reported as not regenerated unless scripts/40_spx.sh and 40_spx_sol.sh have been run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "core"))
sys.path.insert(0, str(ROOT / "src"))
RESULTS = Path(os.environ.get("QF_RESULTS", ROOT / "results")).resolve()
OUT = RESULTS / "core"
TAB = RESULTS / "tables"

NUM: dict[str, float] = {}
MD: list[str] = []


def put(key, value):
    NUM[key] = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else float(value)
    return value


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.{max(nd - 1 - int(math.floor(math.log10(a))), 0)}f}"


def table(title, header, rows):
    MD.append(f"\n### {title}\n")
    MD.append("| " + " | ".join(header) + " |")
    MD.append("|" + "---|" * len(header))
    MD.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


def note(text):
    MD.append(f"\n{text}\n")


def have(*names):
    return all((OUT / n).exists() for n in names)


# --------------------------------------------------------------------------- reference accuracy
def reference_accuracy():
    out = []
    for b, lab in (("rq2", "main"), ("ood", "stress")):
        u = np.load(OUT / f"eval_{b}_final.npy", allow_pickle=True).item()["u"]
        out.append((lab, put(f"ref.{lab}.u_median", np.nanmedian(u)), put(f"ref.{lab}.u_q90", np.nanpercentile(u, 90))))
    Z = np.load(OUT / "ref_certified_ood.npz")
    put("ref.stress.masked_share", 1 - Z["mask"].mean())
    table("Reference uncertainty u (bps, worst strike per configuration)", ["family", "median", "q90"],
          [(l, fmt(a), fmt(b)) for l, a, b in out])
    note(f"Stress family: share of test strikes excluded (OTM price < 1e-7): {NUM['ref.stress.masked_share']:.1%}.")


# --------------------------------------------------------------------------- Table 3 (rank)
def rank():
    df = pd.read_csv(OUT / "rank_null_reduced.csv")
    eps = [c for c in df.columns if c.startswith("eps=")]
    fams = [("Pricing task", "task (pricing)"), ("Laplace operator (kernel norm)", "operator (all L2 g)"),
            ("Smooth random, l=T", "gp (l=1T)"), ("Smooth random, l=0.3T", "gp (l=0.3T)"), ("Smooth random, l=0.1T", "gp (l=0.1T)")]
    rows = []
    for lab, f in fams:
        g = df[df["family"] == f]; r = [lab]
        for e in eps:
            lo, hi = int(g[e].min()), int(g[e].max())
            put(f"rank.{f}.{e}.min", lo); put(f"rank.{f}.{e}.max", hi)
            r.append(f"{lo}" if lo == hi else f"{lo}-{hi}")
        rows.append(r)
    table(f"Table 3 - numerical rank of the Laplace-transformed sensitivities ({len(df.groupby(['H', 'T']))} (H,T) points)",
          [""] + eps, rows)


# --------------------------------------------------------------------------- SPX recalibration and H profile
def spx_recalibration():
    if not have("spx_calib_wide.npy"):
        return note("_SPX recalibration: spx_calib_wide.npy missing (needs the licensed SPX panel), skipped_")
    import market as M
    from spx_calibrate import WLO, WHI
    C = np.load(OUT / "spx_calib_wide.npy", allow_pickle=True).item(); d = sorted(C)
    mu_n = np.array([C[k]["mu"] for k in d]); mu_o = np.array([C[k]["mu_old"] for k in d])
    rn = np.array([C[k]["rmse"] for k in d]); ro = np.array([C[k]["rmse_old"] for k in d])
    lines = [f"{len(d)} weeks; RMSE median narrower bounds {fmt(put('rq4a.rmse_old', np.median(ro)))} -> widened "
             f"{fmt(put('rq4a.rmse_new', np.median(rn)))} bps"]
    for lab, mu, lo, hi in (("old", mu_o, M.BLO, M.BHI), ("new", mu_n, WLO, WHI)):
        rg = hi - lo; atb = ((mu - lo) / rg < 0.005) | ((hi - mu) / rg < 0.005)
        lines.append(f"{lab} bounds: some parameter at a bound in {put(f'rq4a.at_bound.{lab}', atb.any(1).mean()):.0%} of weeks; "
                     + ", ".join(f"{n} {atb[:, i].mean():.0%}" for i, n in enumerate(M.PNAMES)))
    H = mu_n[:, 0]
    lines.append(f"calibrated H: median {fmt(put('rq4a.H_median', np.median(H)))}, q05 {fmt(put('rq4a.H_q05', np.percentile(H, 5)))}, "
                 f"q95 {fmt(put('rq4a.H_q95', np.percentile(H, 95)))}; share H>=0.45: {put('rq4a.H_ge_045', np.mean(H >= 0.45)):.0%}")
    if have("spx_profile.npy"):
        Z = np.load(OUT / "spx_profile.npy", allow_pickle=True).item(); Hg = np.array(Z["H_grid"]); prof = Z["profile"]
        sub = sorted(prof)
        Rm = np.array([[prof[k][h][0] for h in Z["H_grid"]] for k in sub])
        best = np.array([min(Rm[i].min(), C[k]["rmse"]) for i, k in enumerate(sub)])
        dl = Rm - best[:, None]
        rows = [[f"{h:g}", fmt(put(f"rq4a.profile.H{h:g}.median", np.median(dl[:, j]))), fmt(np.percentile(dl[:, j], 90)),
                 f"{put(f'rq4a.profile.H{h:g}.within1', np.mean(dl[:, j] <= 1.0)):.0%}"] for j, h in enumerate(Hg)]
        table(f"H profile on {len(sub)} weeks: RMSE minus best fit (bps)", ["H", "median", "q90", "within 1 bp"], rows)
        lo = np.array([Hg[w].min() for w in dl <= 1.0])
        lines.append(f"share of profiled weeks fitted within 1 bp with some H<=0.12: {put('rq4a.profile.rough_ok', np.mean(lo <= 0.12)):.0%}; "
                     f"best H at the upper end (0.499): {put('rq4a.profile.best_at_half', np.mean(Hg[Rm.argmin(1)] >= 0.499)):.0%}")
    note("\n".join(lines))


# --------------------------------------------------------------------------- comparison
def tex_tables(text):
    """label -> whitespace-normalised table environment; plus the labels written as stubs."""
    tabs = {}
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", text, re.S):
        lab = re.search(r"\\label\{([^}]*)\}", m.group(0)).group(1)
        tabs[lab] = " ".join(m.group(0).split())
    return tabs, set(re.findall(r"% NOT REGENERATED: (\S+)", text))


def compare_tex(name):
    ref, _ = tex_tables((ROOT / "reference" / name).read_text())
    new, stubs = tex_tables((TAB / name).read_text())
    ok, skipped, bad = [], [], []
    for lab, t in ref.items():
        if lab in new:
            (ok if new[lab] == t else bad).append(lab)
        elif lab in stubs:
            skipped.append(lab)
        else:
            bad.append(lab)
    print(f"{name}: {len(ok)} tables equal to reference/{name}" + (f"; DIFFER: {', '.join(bad)}" if bad else "")
          + (f"; not regenerated (licensed SPX panel): {', '.join(skipped)}" if skipped else ""))
    return not bad


def compare_numbers(rtol=1e-3, atol=1e-6):
    ref = json.loads((ROOT / "reference" / "numbers.json").read_text())
    bad, miss = [], []
    for k, v in ref.items():
        if k not in NUM:
            miss.append(k); continue
        a = NUM[k]
        if (a is None) != (v is None) or (a is not None and abs(a - v) > atol + rtol * abs(v)):
            bad.append((k, v, a))
    print(f"numbers.json: {len(ref) - len(miss)} numbers compared, {len(bad)} differ"
          + (f"; {len(miss)} not regenerated (SPX recalibration, licensed panel)" if miss else ""))
    for k, v, a in bad[:40]:
        print(f"  DIFF {k}: reference {v} vs now {a}")
    return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with reference/")
    a = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "QF_RESULTS": str(RESULTS)}
    for script in ("experiments/sol/main_tables.py", "experiments/studies/make_tables.py"):
        r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / script)], capture_output=True, text=True, env=env)
        print(f"{script}: {'ok' if r.returncode == 0 else 'FAILED'}")
        if r.returncode:
            print(r.stderr[-3000:]); sys.exit(1)
    MD.append("# Numbers regenerated from results/\n")
    for f in (reference_accuracy, rank, spx_recalibration):
        try:
            f()
        except Exception as e:                       # keep going: report what could not be built
            note(f"_{f.__name__}: failed ({type(e).__name__}: {e})_")
    (TAB / "numbers.md").write_text("\n".join(MD) + "\n")
    (TAB / "numbers.json").write_text(json.dumps(NUM, indent=1, sort_keys=True))
    print(f"wrote {TAB}/main_tables.tex, extra_tables.tex, numbers.md, numbers.json")
    if a.check:
        oks = [compare_tex("main_tables.tex"), compare_tex("extra_tables.tex"), compare_numbers()]
        sys.exit(0 if all(oks) else 1)
