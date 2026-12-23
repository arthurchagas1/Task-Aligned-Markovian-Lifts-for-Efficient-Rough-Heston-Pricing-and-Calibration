"""A-posteriori admissibility of lifted kernels K_m(t) = sum_j w_j exp(-x_j t) (rough Heston).

Abi Jaber, Larsson & Pulido (2019, Thm 3.6) give a non-negative weak solution of the Volterra
square-root equation (and the affine transform formula) when K is non-negative, non-increasing,
continuous, and its resolvent of the first kind L (K * L = 1) is non-negative with
s -> L([s, s+t]) non-increasing. For an SOE kernel with K(0) = sum w > 0,
    L = delta_0 / K(0) + l(t) dt,   Laplace(L)(z) = 1 / (z Khat(z)),  Khat(z) = sum w_j / (z + x_j),
so l(t) = c0 + sum_k r_k exp(p_k t), with p_k the zeros of Khat, c0 = 1 / Khat(0) and
r_k = 1 / (p_k Khat'(p_k)); the condition becomes K >= 0, K' <= 0, l >= 0, l' <= 0.
Positive weights (completely monotone K) satisfy it automatically. Checked on (0, T] (the
pricing horizon) and on (0, 100 T]. Units t/T, x*T. Zeros found in 60-digit arithmetic;
the identity K * L = 1 is verified on the grid."""
import numpy as np, mpmath as mp
from common import OUT, benchmark, spx_smiles, design_table

mp.mp.dps = 60
TT = np.concatenate([[0.0], np.logspace(-8, 2, 2000)])


def resolvent(w, x):
    """c0, p[k], r[k] (complex) of the first-kind resolvent density l of sum w e^{-x t}."""
    w = [mp.mpf(float(v)) for v in w]; x = [mp.mpf(float(v)) for v in x]; m = len(w)
    # Khat(z) = P(z) / Q(z),  P(z) = sum_j w_j prod_{i != j} (z + x_i)
    P = [mp.mpf(0)] * m                                    # coefficients, highest degree first
    for j in range(m):
        c = [mp.mpf(1)]
        for i in range(m):
            if i != j:
                c = [a + b for a, b in zip(c + [0], [0] + [x[i] * v for v in c])]
        P = [a + w[j] * b for a, b in zip(P, c)]
    Kh = lambda z: mp.fsum(wj / (z + xj) for wj, xj in zip(w, x))
    dKh = lambda z: -mp.fsum(wj / (z + xj) ** 2 for wj, xj in zip(w, x))
    roots = mp.polyroots(P, maxsteps=400, extraprec=400) if m > 1 else []
    c0 = 1 / Kh(0)
    r = [1 / (p * dKh(p)) for p in roots]
    return complex(c0), np.array([complex(p) for p in roots]), np.array([complex(v) for v in r])


def clean(w, x):
    """drop zero-weight modes (m-1 padding) and merge coincident rates."""
    w = np.asarray(w, float); x = np.asarray(x, float)
    k = np.abs(w) > 1e-14 * np.abs(w).max(); w, x = w[k], x[k]
    o = np.argsort(x); w, x = w[o], x[o]
    W, X = [w[0]], [x[0]]
    for wi, xi in zip(w[1:], x[1:]):
        if xi <= X[-1] * (1 + 1e-12): W[-1] += wi
        else: W.append(wi); X.append(xi)
    return np.array(W), np.array(X)


def check(w, x, T):
    w, x = clean(w, x)
    xs = x * T; t = TT
    E = np.exp(-np.outer(t, xs)); K, K1 = E @ w, -(E @ (w * xs))
    tolK = 1e-10 * (np.abs(E) @ np.abs(w)); tol1 = 1e-10 * (np.abs(E) @ np.abs(w * xs))
    c0, p, r = resolvent(w, xs)
    with np.errstate(over="ignore", invalid="ignore"):
        Ep = np.exp(np.outer(t, p))
        l = (c0 + Ep @ r).real; l1 = (Ep @ (r * p)).real
        # identity K/K(0) + int_0^t K(t-s) l(s) ds = 1
        I = (c0 * (E @ (w / xs) * -1 + (w / xs).sum())).real
        for pk, rk in zip(p, r):
            I = I + (rk * (np.exp(np.outer(t, [pk]))[:, 0][:, None] - E) @ (w / (pk + xs))).real
        ident = K / w.sum() + I
    sl = np.abs(l).max() + 1e-300
    ok = (K >= -tolK) & (K1 <= tol1) & (l >= -1e-9 * sl) & (l1 <= 1e-9 * np.abs(l1).max())
    okid = np.abs(ident - 1)[t <= 1] .max() < 1e-6
    inT = t <= 1.0
    return dict(K=(K >= -tolK)[inT].all(), dK=(K1 <= tol1)[inT].all(), l=(l >= -1e-9 * sl)[inT].all(),
                dl=(l1 <= 1e-9 * np.abs(l1).max())[inT].all(), T=ok[inT].all(), T100=ok.all(), ident=okid)


def report(name, rules, T, log):
    neg = np.array([np.min(w) < 0 for w, _ in rules])
    s = f"{name:34s} n={len(rules):5d}  negative weight {neg.mean():6.1%}"
    if neg.any():
        cs = [check(*rules[i], T[i]) for i in np.where(neg)[0]]
        f = lambda k: np.mean([c[k] for c in cs])
        s += (f" | of these on (0,T]: K>=0 {f('K'):.0%} K'<=0 {f('dK'):.0%} l>=0 {f('l'):.0%} l'<=0 {f('dl'):.0%}"
              f" -> admissible {f('T'):.1%} (on (0,100T] {f('T100'):.1%}); identity ok {f('ident'):.0%}")
    print(s, flush=True); log.append(s)


if __name__ == "__main__":
    log = []
    # sanity: positive rules must pass
    R = np.load(OUT / "rules_rq2.npy", allow_pickle=True).item(); P, T = benchmark("rq2")
    pos = [check(*R[c][4]["BL2+"], T[c]) for c in range(0, 150, 15)]
    print("sanity BL2+ (positive) m=4:", {k: np.mean([c[k] for c in pos]) for k in pos[0]}, flush=True)
    for bench in ("rq2", "ood"):
        P, T = benchmark(bench); C = len(T)
        R = np.load(OUT / f"rules_{bench}.npy", allow_pickle=True).item()
        F = np.load(OUT / f"tal_{bench}_htfinal.npy", allow_pickle=True).item()
        for m in (4, 6):
            report(f"{bench} m={m} BL2", [R[c][m]["BL2"] for c in range(C)], T, log)
            report(f"{bench} m={m} TAL (H,T) final", [(F[m]["w"][c], F[m]["x"][c]) for c in range(C)], T, log)
        if bench == "rq2":
            N = np.load(OUT / "net_rq2_tableD.npy", allow_pickle=True).item()
            report("rq2 m=4 TAL amortised (tableD)", [(N[4]["w"][c], N[4]["x"][c]) for c in range(C)], T, log)
    S = spx_smiles(); Hs, Ts = S["P"][:, 0], S["T"]; n = len(Ts)
    R = np.load(OUT / "rules_spx.npy", allow_pickle=True).item()
    tab = design_table("tal_mkt_design_htfinal.npy", "mkt_design")(Hs, Ts)
    for m in (3, 4):
        report(f"SPX m={m} BL2", [R[i][m]["BL2"] for i in range(n)], Ts, log)
        report(f"SPX m={m} TAL amortised (market)", [(tab[m][0][i], tab[m][1][i]) for i in range(n)], Ts, log)
    (OUT / "kernel_admissibility.log").write_text("\n".join(log) + "\n")
