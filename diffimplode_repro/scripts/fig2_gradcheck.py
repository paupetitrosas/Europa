"""Fig. 2: AD gradients vs finite-difference gradients for the Sod problem.

For each batch member (10 random initial conditions) the gradient of the MSE
loss (Eq. 4) with respect to all 900 trainable parameters is computed
  * by finite differences (forward difference, eps = 1e-8, one perturbed run per
    parameter) at one fixed time step dt_FD, and
  * by AD (reverse mode through the checkpointed solver) at a sweep of time steps.
The figure shows mean_batch MSE(grad_AD(dt), grad_FD(dt_FD)) with the batch IQR,
for smooth and conditional viscosity, for two families of initial conditions:
  Random P : theta = theta_true + N(0, sigma^2) on both density and pressure
  Uniform P: density as above, pressure uniform (no motion in the forward run)

Usage: python scripts/fig2_gradcheck.py [--quick]
The defaults (--sigma 0.1, --eps_q 1e-20, --out results/fig2.npz) give a variant. Fig. 2
itself is made by make_figures.py with
  python scripts/fig2_gradcheck.py --sigma 1 --eps_q 1e-14 --out results/fig2_sigma1_eps14.npz
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np

import diffimplode.sod as S

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--sigma", type=float, default=0.1)
ap.add_argument("--fd_ratio", type=float, default=0.064)
ap.add_argument("--eps_q", type=float, default=1e-20)
ap.add_argument("--norm", default="true", choices=["true", "batch", "measured"],
                help="dt_stable: Courant-1 step of the unperturbed true initial state (the original "
                     "choice); the smallest Courant-1 step over the perturbed batch members (the "
                     "perturbed states have 2.5-4x higher sound speed at sigma = 1); or, per member, "
                     "the measured largest dt at which the forward run (smooth q) stays finite")
ap.add_argument("--only", nargs="*", default=[], help="series to run, e.g. random_smooth uniform_cond")
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "fig2.npz"))
args = ap.parse_args()

C1, C2 = 0.5, 2.0
EPS_FD = 1e-8
DT_STABLE = S.cfl_dt()
ratios = 1e-3 * 2.0 ** np.arange(0, 10.5, 0.5)
ratios = np.append(ratios[ratios < 1.0], 1.0)
if args.quick:
    ratios = ratios[::4]
    args.batch = 2

if args.norm == "measured":      # sample the approach to the limit more finely
    ratios = np.unique(np.concatenate([ratios, [0.85, 0.93, 0.97]]))


def forward_limit(theta):
    """Largest dt (to 0.4%) at which the forward run with smooth q returns a finite loss."""
    lo, hi = 0.1 * S.cfl_dt(theta), 4.0 * S.cfl_dt(theta)
    for _ in range(10):
        mid = float(np.sqrt(lo * hi))
        v = float(jax.jit(lambda t: S.mse_term(t, mid, C1=C1, C2=C2, smooth=True, eps=args.eps_q))(jnp.asarray(theta)))
        lo, hi = (mid, hi) if np.isfinite(v) else (lo, mid)
    return lo


rng = np.random.default_rng(20260607)
th_true = S.true_theta()


def make_batch(kind):
    out = []
    for _ in range(args.batch):
        th = th_true + args.sigma * rng.standard_normal(th_true.size)
        if kind == "uniform":
            th[S.N_ZONES:] = S.f_bound_inv(1.0)
        out.append(th)
    return np.array(out)


def fd_grad(theta, dt, smooth, chunk=128):
    """Forward-difference gradient, all 900 perturbed runs vmapped in chunks."""
    f = lambda t: S.mse_term(t, dt, C1=C1, C2=C2, smooth=smooth, eps=args.eps_q)
    fv = jax.jit(jax.vmap(f))
    base = float(jax.jit(f)(jnp.asarray(theta)))
    n = theta.size
    vals = np.empty(n)
    for i0 in range(0, n, chunk):
        idx = np.arange(i0, min(n, i0 + chunk))
        T = np.repeat(theta[None], len(idx), 0)
        T[np.arange(len(idx)), idx] += EPS_FD
        vals[idx] = np.asarray(fv(jnp.asarray(T)))
    return (vals - base) / EPS_FD


results = {}
t_start = time.time()
for kind in ["random", "uniform"]:
    batch = make_batch(kind)
    if args.norm == "batch":
        DT_STABLE = min(S.cfl_dt(th) for th in batch)
        results[f"{kind}_dt_stable"] = DT_STABLE
        print(f"{kind}: dt_stable (batch) = {DT_STABLE:.4e} = {DT_STABLE / S.cfl_dt():.3f} x true-IC value", flush=True)
    limits = None
    if args.norm == "measured" and (not args.only or any(o.startswith(kind) for o in args.only)):
        limits = np.array([forward_limit(th) for th in batch])
        results[f"{kind}_limits"] = limits
        print(f"{kind}: measured forward limit / own Courant-1 step:",
              np.round(limits / np.array([S.cfl_dt(th) for th in batch]), 3), flush=True)
    for smooth in [True, False]:
        key = f"{kind}_{'smooth' if smooth else 'cond'}"
        if args.only and key not in args.only:
            continue
        if limits is not None:      # per-member time-step scale
            mse = np.zeros((len(ratios), len(batch)))
            for b, th in enumerate(batch):
                G = fd_grad(th, args.fd_ratio * limits[b], smooth)
                for k, r in enumerate(ratios):
                    g = jax.jit(jax.grad(lambda t: S.mse_term(t, r * limits[b], C1=C1, C2=C2,
                                                              smooth=smooth, eps=args.eps_q, block=2000)))
                    Gad = np.asarray(g(jnp.asarray(th)))
                    mse[k, b] = np.mean((Gad - G) ** 2) if np.all(np.isfinite(Gad)) else np.inf
                print(f"[{time.time()-t_start:7.1f}s] {key} member {b}: " +
                      " ".join(f"{m:.1e}" for m in mse[::3, b]), flush=True)
            results[key] = mse
            continue
        dt_fd = args.fd_ratio * DT_STABLE
        G_fd = np.array([fd_grad(th, dt_fd, smooth) for th in batch])
        mse = np.zeros((len(ratios), len(batch)))
        for k, r in enumerate(ratios):
            g = jax.jit(jax.grad(lambda t: S.mse_term(t, r * DT_STABLE, C1=C1, C2=C2,
                                                      smooth=smooth, eps=args.eps_q, block=2000)))
            for b, th in enumerate(batch):
                G = np.asarray(g(jnp.asarray(th)))
                mse[k, b] = np.mean((G - G_fd[b]) ** 2) if np.all(np.isfinite(G)) else np.inf
            print(f"[{time.time()-t_start:7.1f}s] {key} dt/dt_stable={r:.4f} "
                  f"mean MSE={np.mean(mse[k]):.3e}", flush=True)
        results[key] = mse
        results[key + "_gfd_norm"] = np.linalg.norm(G_fd, axis=1)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez(args.out, ratios=ratios, fd_ratio=args.fd_ratio, dt_stable=DT_STABLE,
         sigma=args.sigma, eps_q=args.eps_q, norm=args.norm, C1=C1, C2=C2, **results)
print("saved", os.path.relpath(args.out, os.path.join(os.path.dirname(__file__), "..")))
