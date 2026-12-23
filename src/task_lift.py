r"""Task-aligned Markovian lifts (TAL): choose the SOE nodes/weights by the pricing
task instead of a kernel norm.

Problem (one per conditioning c, e.g. one (H,T) pair or one instance):

    min_{q,s}  sum_{i in tasks} sum_{k in strikes}
               [ (P^{(m)}_{w,x}(mu_i, T, K_k) - P^{ref}(mu_i, T, K_k)) / vega_ik ]^2,
    w = e^q > 0 (admissible lift),  x = e^s > 0,

i.e. a vega-scaled (first-order implied-vol) least-squares problem.

Linearisation (theory hook): for a kernel perturbation dK,
    dP = <G_{mu,k}, dK>,  and  dP/dw_j = \hat G_{mu,k}(x_j)  (Laplace transform of
the pricing sensitivity), so the first-order problem is a *task-induced quadrature*
of the Laplace sensitivities; BL2 corresponds to the worst case
|<G,dK>| <= ||G||_2 ||dK||_2 over all G.  ``laplace_sensitivity`` computes
\hat G on a node grid with forward-mode AD.

Solver: batched Levenberg--Marquardt over all conditionings at once (blocks are
independent), Jacobian by forward-mode AD (torch.func.jvp, 2m tangents), iterate
selected on a disjoint validation set of tasks/strikes.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.func import jvp

import gpu_pricer as G


class TaskSet:
    """Batched tasks for C conditionings: params [C,n,6], T [C], strikes [C,k],
    reference prices / vegas [C,n,k]. Everything stored on ``device``."""

    def __init__(self, params, T, strikes, pref, vega, device, N=None, cos_N=160, L=10.0, grade=1.0,
                 signed=False):
        self.dev = device
        self.signed = signed                                # theta[:m] = w (signed) instead of log w
        self.P = G.as_t(params, device)                     # [C,n,6]
        self.C, self.n = self.P.shape[:2]
        self.T = G.as_t(T, device)                          # [C]
        self.K = G.as_t(strikes, device)                    # [C,k]
        self.k = self.K.shape[1]
        self.pref = G.as_t(pref, device)                    # [C,n,k]
        self.vega = G.as_t(vega, device).clamp_min(1e-5)
        Pf = self.P.reshape(-1, 6)
        Tf = self.T[:, None].expand(-1, self.n).reshape(-1)
        self.Pf, self.Tf = Pf, Tf
        self.Kf = self.K[:, None, :].expand(-1, self.n, -1).reshape(-1, self.k)
        self.om, self.a, self.b = G.cos_grid(Pf, Tf, cos_N, L)
        self.N = int(G.default_N(Pf, Tf, cos_N, L).max().item()) if N is None else int(N)
        self.grade = grade

    def residual(self, theta):
        """theta [C,2m] -> vega-scaled residuals [C, n*k]."""
        return self.residual_rep(theta[None])[0]

    def residual_rep(self, thetas, chunk=None):
        """thetas [S,C,2m] (S parameter sets per conditioning, evaluated in ONE
        batched solve) -> residuals [S,C,n*k]. ``chunk`` limits conditionings/solve."""
        S, C, p = thetas.shape
        chunk = C if chunk is None else chunk
        out = []
        for s0 in range(0, C, chunk):
            s1 = min(C, s0 + chunk); c = s1 - s0
            rows = slice(s0 * self.n, s1 * self.n)
            m = p // 2
            th = thetas[:, s0:s1]                                   # [S,c,p]
            w = th[..., :m] if self.signed else torch.exp(th[..., :m]); x = torch.exp(th[..., m:])
            wf = w[:, :, None, :].expand(-1, -1, self.n, -1).reshape(-1, m)
            xf = x[:, :, None, :].expand(-1, -1, self.n, -1).reshape(-1, m)
            rep = lambda t: t[rows].repeat((S,) + (1,) * (t.dim() - 1))
            om, a, b = rep(self.om), rep(self.a), rep(self.b)
            phi = G.lift_cf(om, wf, xf, rep(self.Pf), rep(self.Tf), self.N, self.grade)
            pr = G.cos_prices(phi, om, a, b, rep(self.Kf)).reshape(S, c, self.n, self.k)
            r = (pr - self.pref[s0:s1][None]) / self.vega[s0:s1][None]
            r = torch.where(torch.isfinite(self.vega[s0:s1])[None], r, torch.zeros_like(r))   # masked strikes
            out.append(r.reshape(S, c, -1))
        return torch.cat(out, 1)

    def residual_chunked(self, theta, chunk):
        return self.residual_rep(theta[None], chunk)[0]


def wx_to_theta(w, x, signed=False):
    x = np.clip(np.asarray(x, float), 1e-10, None)
    w = np.asarray(w, float) if signed else np.log(np.clip(np.asarray(w, float), 1e-12, None))
    return np.concatenate([w, np.log(x)], -1)


def theta_to_wx(theta, signed=False):
    theta = np.asarray(theta, float); m = theta.shape[-1] // 2
    w = theta[..., :m] if signed else np.exp(theta[..., :m])
    x = np.exp(theta[..., m:])
    o = np.argsort(x, -1)
    return np.take_along_axis(w, o, -1), np.take_along_axis(x, o, -1)


@torch.no_grad()
def _fd_jacobian(ts: "TaskSet", theta, r0, chunk, h=1e-6):
    """Forward-difference Jacobian [C,R,p], all p perturbations in one batched solve."""
    p = theta.shape[1]
    E = torch.eye(p, dtype=theta.dtype, device=theta.device)
    thetas = theta[None] + h * E[:, None, :]                      # [p,C,p]
    rp = ts.residual_rep(thetas, chunk)                            # [p,C,R]
    return ((rp - r0[None]) / h).permute(1, 2, 0)


@torch.no_grad()
def lm_fit(train: TaskSet, val: TaskSet, theta0, iters=40, lam0=1e-3, max_step=1.5,
           chunk=None, verbose=False, tol=1e-10):
    """Batched Levenberg--Marquardt (independent problems, one per conditioning).
    Returns (theta selected by validation loss, history). The initial point is a
    candidate, so the result is never worse than the initialisation on validation."""
    dev = train.dev
    theta = G.as_t(theta0, dev).clone()
    C, p = theta.shape
    inf = float("inf")
    clean = lambda v: torch.where(torch.isfinite(v), v, torch.full_like(v, inf))
    r = train.residual_rep(theta[None], chunk)[0]; loss = clean((r ** 2).sum(1))
    best_v = clean((val.residual_rep(theta[None], chunk)[0] ** 2).sum(1))
    best_theta = theta.clone()
    lam = torch.full((C,), lam0, dtype=G.DT, device=dev)
    hist = {"train": [loss.cpu().numpy().copy()], "val": [best_v.cpu().numpy().copy()]}
    eye = torch.eye(p, dtype=G.DT, device=dev)
    active = torch.isfinite(loss)
    for it in range(iters):
        J = torch.nan_to_num(_fd_jacobian(train, theta, r, chunk), nan=0.0, posinf=0.0, neginf=0.0)
        A = J.transpose(1, 2) @ J
        g = (J.transpose(1, 2) @ torch.nan_to_num(r)[..., None])[..., 0]
        D = torch.diagonal(A, dim1=1, dim2=2) + 1e-12
        Areg = A + lam[:, None, None] * torch.diag_embed(D) + 1e-14 * eye
        # solve_ex never raises: a singular block (e.g. a node whose weight has no effect)
        # gets delta = 0 -> rejected step -> larger damping on the next iteration
        sol, info = torch.linalg.solve_ex(Areg, g[..., None])
        delta = -torch.where((info == 0)[:, None], sol[..., 0], torch.zeros_like(g))
        delta = torch.nan_to_num(delta)
        nrm = delta.abs().amax(1, keepdim=True)
        delta = delta * torch.clamp(max_step / (nrm + 1e-30), max=1.0)
        cand = theta + delta
        rc = train.residual_rep(cand[None], chunk)[0]; lc = clean((rc ** 2).sum(1))
        acc = (lc < loss) & active
        theta = torch.where(acc[:, None], cand, theta)
        r = torch.where(acc[:, None], rc, r)
        rel_impr = torch.where(acc, (loss - lc) / loss.clamp_min(1e-300), torch.zeros_like(loss))
        loss = torch.where(acc, lc, loss)
        lam = torch.where(acc, lam * 0.3, lam * 5.0).clamp(1e-9, 1e9)
        vl = clean((val.residual_rep(theta[None], chunk)[0] ** 2).sum(1))
        better = vl < best_v
        best_v = torch.where(better, vl, best_v)
        best_theta = torch.where(better[:, None], theta, best_theta)
        hist["train"].append(loss.cpu().numpy().copy()); hist["val"].append(best_v.cpu().numpy().copy())
        active = active & ~((lam >= 1e9) | (acc & (rel_impr < tol)))
        if verbose:
            print(f"  LM it {it}: med train {loss.median().item():.3e} med val {best_v.median().item():.3e} "
                  f"acc {acc.float().mean().item():.2f} active {active.float().mean().item():.2f}", flush=True)
        if not active.any():
            break
    return best_theta.cpu().numpy(), hist


@torch.no_grad()
def laplace_sensitivity(params, T, strikes, w_base, x_base, x_grid, device, N=None,
                        cos_N=160, L=10.0, vega=None):
    r"""\hat G_{mu,k}(x) = d price / d(weight of an extra node at rate x), at the
    base kernel (w_base, x_base) (e.g. the dense sinc rule = true kernel).
    Returns [B, k, len(x_grid)] (vega-scaled if ``vega`` [B,k] is given)."""
    P = G.as_t(params, device); Tt = G.as_t(T, device); Ks = G.as_t(strikes, device)
    om, a, b = G.cos_grid(P, Tt, cos_N, L)
    N = int(G.default_N(P, Tt, cos_N, L).max().item()) if N is None else N
    wb = G.as_t(w_base, device); xb = G.as_t(x_base, device)
    out = []
    for xg in x_grid:
        xe = torch.cat([xb, torch.full_like(xb[:, :1], float(xg))], 1)

        def f(eps):
            we = torch.cat([wb, eps[:, None]], 1)
            return G.cos_prices(G.lift_cf(om, we, xe, P, Tt, N), om, a, b, Ks)
        e0 = torch.zeros(P.shape[0], dtype=G.DT, device=device)
        _, d = jvp(f, (e0,), (torch.ones_like(e0),))
        out.append(d)
    S = torch.stack(out, -1)
    if vega is not None:
        S = S / G.as_t(vega, device)[..., None]
    return S.cpu().numpy()
