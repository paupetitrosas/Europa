"""Fig. 2 probe: what the unstated settings of the paper's Fig. 2 do (docs/deviations.md, item 14).

For a family of random initial conditions, measure per member:
  - the largest dt at which the forward run stays finite (smooth q),
  - the forward-difference gradient at dt_fd = fd_ratio * limit,
  - the AD gradient at ratios * limit,
and report mean((g_AD - g_FD)^2) per ratio, like the paper's Fig. 2.

Usage: python scripts/fig2_probe.py results/fig2_probe/NAME.json --centre {true,zero} --sigma S --kind {random,uniform}
                         [--eps_q E] [--C1 a --C2 b] [--members N] [--dist {normal,uniform}]
"""
import argparse
import json
import sys
import time

import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
import diffimplode.sod as S

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--centre", default="true")
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--kind", default="random")
ap.add_argument("--eps_q", type=float, default=1e-20)
ap.add_argument("--C1", type=float, default=0.5)
ap.add_argument("--C2", type=float, default=2.0)
ap.add_argument("--members", type=int, default=3)
ap.add_argument("--dist", default="normal")
ap.add_argument("--fd_ratio", type=float, default=0.064)
ap.add_argument("--eps_fd", type=float, default=1e-8)
ap.add_argument("--ratios", type=float, nargs="*",
                default=[0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 0.72, 0.9, 0.97, 1.0])
a = ap.parse_args()

rng = np.random.default_rng(20260607)
th_true = S.true_theta()
N = S.N_ZONES


def member():
    z = rng.standard_normal(2 * N) if a.dist == "normal" else rng.uniform(-1, 1, 2 * N)
    th = (th_true if a.centre == "true" else np.zeros(2 * N)) + a.sigma * z
    if a.kind == "uniform":
        th[N:] = S.f_bound_inv(1.0)
    return th


def loss_fn(dt, smooth):
    return lambda t: S.mse_term(t, dt, C1=a.C1, C2=a.C2, smooth=smooth, eps=a.eps_q, block=2000)


def forward_limit(th):
    lo, hi = 0.05 * S.cfl_dt(th), 4.0 * S.cfl_dt(th)
    for _ in range(11):
        mid = float(np.sqrt(lo * hi))
        v = float(jax.jit(loss_fn(mid, True))(jnp.asarray(th)))
        lo, hi = (mid, hi) if np.isfinite(v) else (lo, mid)
    return lo


def fd_grad(th, dt, smooth, chunk=150):
    f = loss_fn(dt, smooth)
    fv = jax.jit(jax.vmap(f))
    base = float(jax.jit(f)(jnp.asarray(th)))
    vals = np.empty(th.size)
    for i0 in range(0, th.size, chunk):
        idx = np.arange(i0, min(th.size, i0 + chunk))
        T = np.repeat(th[None], len(idx), 0)
        T[np.arange(len(idx)), idx] += a.eps_fd
        vals[idx] = np.asarray(fv(jnp.asarray(T)))
    return (vals - base) / a.eps_fd, base


t0 = time.time()
res = dict(args={k: v for k, v in vars(a).items() if k != 'out'}, dt_true=S.cfl_dt(), members=[])
for b in range(a.members):
    th = member()
    lim = forward_limit(th)
    m = dict(limit=lim, limit_over_true=lim / S.cfl_dt(), limit_over_own_courant=lim / S.cfl_dt(th))
    for smooth in (True, False):
        G, base = fd_grad(th, a.fd_ratio * lim, smooth)
        mse = []
        for r in a.ratios:
            g = np.asarray(jax.jit(jax.grad(loss_fn(r * lim, smooth)))(jnp.asarray(th)))
            mse.append(float(np.mean((g - G) ** 2)) if np.all(np.isfinite(g)) else float("inf"))
        key = "smooth" if smooth else "cond"
        m[key] = mse
        m[key + "_gfd_norm"] = float(np.linalg.norm(G))
        m[key + "_gfd_rms"] = float(np.sqrt(np.mean(G**2)))
        m["loss"] = base
        print(f"[{time.time()-t0:6.0f}s] member {b} {key}: loss {base:.3g} |g| {np.linalg.norm(G):.3g} lim/true {lim/S.cfl_dt():.3f} "
              + " ".join(f"{v:.1e}" for v in mse), flush=True)
    res["members"].append(m)
    json.dump(res, open(a.out, "w"), indent=1)
print("done", a.out)
