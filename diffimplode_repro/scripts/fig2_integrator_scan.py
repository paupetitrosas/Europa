"""Fig. 2: scan of the choices the paper does not state (docs/deviations.md, item 14).

Compares the AD gradient at a varied time step with the finite-difference gradient at a fixed
one, as the paper's Fig. 2 does, for
  --scheme   vnr (the repository's staggered leapfrog) | euler | heun | midpoint | rk4
             (the same equations in method-of-lines form with an explicit Runge-Kutta step),
  --C1 --C2  artificial-viscosity coefficients,
  --sigma --dist --centre   size, distribution and centre of the random perturbations,
  --kind     random | uniform pressure,
  --fd_ratio position of the finite-difference time step.
Per member it records several candidate definitions of the "stable forward step":
  dt_true  Courant-1 step of the unperturbed Sod initial state
  dt_own   Courant-1 step of the member's initial state
  dt_dyn   min over a leapfrog run of min_i dx_i/c_i
  dt_visc  min over a leapfrog run of min_i dx_i/(4 C2 |s_i|)
  dt_lim   largest dt at which the forward loss is finite (bisection, smooth q)
The time steps of the AD runs are --ratios times dt_lim (or another of these, --fd_ref).
--same_dt adds, at the given ratios, the finite-difference gradient at the same time step
as the AD gradient.

Usage (one of the runs in results/fig2_probe/integrators/; the arguments of each run are
stored in its JSON file):
  python scripts/fig2_integrator_scan.py results/fig2_probe/integrators/NAME.json \\
      --scheme euler --dist uniform --sigma 1 --members 5 --fd_ratio 0.069
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
import diffimplode.sod as S

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--centre", default="true")
ap.add_argument("--sigma", type=float, default=1.0)
ap.add_argument("--dist", default="normal")
ap.add_argument("--kind", default="random")
ap.add_argument("--p_uniform", type=float, default=1.0)
ap.add_argument("--eps_q", type=float, default=1e-14)
ap.add_argument("--C1", type=float, default=0.5)
ap.add_argument("--C2", type=float, default=2.0)
ap.add_argument("--members", type=int, default=2)
ap.add_argument("--seed", type=int, default=20260607)
ap.add_argument("--fd_ratio", type=float, default=0.064)
ap.add_argument("--fd_ref", default="lim", help="lim|true|own|dyn: what fd_ratio and --ratios multiply")
ap.add_argument("--eps_fd", type=float, default=1e-8)
ap.add_argument("--forms", nargs="*", default=["smooth", "cond"])
ap.add_argument("--lam", type=float, default=0.0)
ap.add_argument("--same_dt", type=float, nargs="*", default=[],
                help="ratios at which the FD gradient is also computed at the same dt as the AD gradient")
ap.add_argument("--scheme", default="vnr", help="vnr | heun | midpoint | euler | rk4")
ap.add_argument("--ratios", type=float, nargs="*",
                default=[0.02, 0.04, 0.064, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6,
                         0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
th_true = S.true_theta()
N = S.N_ZONES
G = S.GAMMA


def member():
    z = rng.standard_normal(2 * N) if a.dist == "normal" else rng.uniform(-1, 1, 2 * N)
    th = (th_true if a.centre == "true" else np.zeros(2 * N)) + a.sigma * z
    if a.kind == "uniform":
        th[N:] = S.f_bound_inv(a.p_uniform)
    return th


def simulate_rk(theta, dt, smooth):
    """Method-of-lines form of the same equations, advanced with an explicit Runge-Kutta step."""
    from diffimplode.scan import checkpointed_scan
    n = int(np.ceil(S.T_END / dt - 1e-9)); dt = S.T_END / n
    rho0 = S.RHO0 * S.f_bound(theta[:N]); p0 = S.P0 * S.f_bound(theta[N:])
    m = rho0 * S.DX0; mnode = 0.5 * (m[1:] + m[:-1]); e0 = p0 / ((G - 1) * rho0)
    x0 = jnp.asarray(S.X_NODES); u0 = jnp.zeros_like(x0)

    def f(y):
        x, u, e = y
        rho = m / (x[1:] - x[:-1]); P = (G - 1) * rho * e
        du = u[1:] - u[:-1]
        s = S.smin0(du, smooth, a.eps_q); cs = jnp.sqrt(G * P / rho)
        Pt = P + rho * (a.C2 * s * s - a.C1 * cs * s)
        acc = jnp.zeros_like(u).at[1:-1].set(-(Pt[1:] - Pt[:-1]) / mnode)
        return (u, acc, -Pt * du / m)

    def axpy(y, k, h):
        return tuple(yi + h * ki for yi, ki in zip(y, k))

    def step(y, _):
        k1 = f(y)
        if a.scheme == "euler":
            return axpy(y, k1, dt)
        if a.scheme == "heun":
            k2 = f(axpy(y, k1, dt))
            return tuple(yi + 0.5 * dt * (a1 + a2) for yi, a1, a2 in zip(y, k1, k2))
        if a.scheme == "midpoint":
            return axpy(y, f(axpy(y, k1, 0.5 * dt)), dt)
        if a.scheme == "rk4":
            k2 = f(axpy(y, k1, 0.5 * dt)); k3 = f(axpy(y, k2, 0.5 * dt)); k4 = f(axpy(y, k3, dt))
            return tuple(yi + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for yi, b1, b2, b3, b4 in zip(y, k1, k2, k3, k4))
        raise ValueError(a.scheme)

    x, u, e = checkpointed_scan(step, (x0, u0, e0), n, 2000)
    rho = m / (x[1:] - x[:-1])
    return x, rho, (G - 1) * rho * e


def loss_fn(dt, smooth):
    if a.scheme == "vnr":
        return lambda t: S.loss(t, dt, lam=a.lam, C1=a.C1, C2=a.C2, smooth=smooth, eps=a.eps_q, block=2000)

    def L(t):
        x, rho, P = simulate_rk(t, dt, smooth)
        xc = 0.5 * (x[1:] + x[:-1])
        rr, _, pr = S.exact_sod(xc)
        return jnp.mean((rho - rr) ** 2 / S.RHO0**2 + (P - pr) ** 2 / S.P0**2) + S.reg_term(t, a.lam)
    return L


def forward_limit(th, ref):
    lo, hi = 0.02 * ref, 4.0 * ref
    for _ in range(13):
        mid = float(np.sqrt(lo * hi))
        v = float(jax.jit(loss_fn(mid, True))(jnp.asarray(th)))
        lo, hi = (mid, hi) if np.isfinite(v) else (lo, mid)
    return lo


def dyn_steps(th, dt):
    """Forward run (smooth q) recording min dx/c and min dx/(4 C2 |s|) over the run."""
    n = int(np.ceil(S.T_END / dt - 1e-9)); dt = S.T_END / n
    rho0 = S.RHO0 * S.f_bound(jnp.asarray(th[:N])); p0 = S.P0 * S.f_bound(jnp.asarray(th[N:]))
    m = rho0 * S.DX0; mnode = 0.5 * (m[1:] + m[:-1]); e0 = p0 / ((G - 1) * rho0)
    x = jnp.asarray(S.X_NODES); u = jnp.zeros_like(x); q = jnp.zeros_like(e0)

    def step(c, _):
        x, u, e, q, tc, tv = c
        dx = x[1:] - x[:-1]; rho = m / dx; P = (G - 1) * rho * e; Pt = P + q
        un = u.at[1:-1].add(dt * (-(Pt[1:] - Pt[:-1]) / mnode)); xn = x + dt * un
        dxn = xn[1:] - xn[:-1]; rhon = m / dxn
        s = S.smin0(un[1:] - un[:-1], True, a.eps_q); cs = jnp.sqrt(G * P / rho)
        qn = 0.5 * (rho + rhon) * (a.C2 * s * s - a.C1 * cs * s)
        dV = 1 / rhon - 1 / rho
        en = (e - (0.5 * P + qn) * dV) / (1 + 0.5 * (G - 1) * rhon * dV)
        tc = jnp.minimum(tc, jnp.min(dx / cs))
        tv = jnp.minimum(tv, jnp.min(dxn / (4 * a.C2 * jnp.abs(s) + 1e-300)))
        return (xn, un, en, qn, tc, tv), None

    c, _ = jax.lax.scan(step, (x, u, e0, q, jnp.inf, jnp.inf), None, length=n)
    return float(c[4]), float(c[5])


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
dt_true = S.cfl_dt()
res = dict(args={k: v for k, v in vars(a).items() if k != "out"}, dt_true=dt_true, members=[])
for b in range(a.members):
    th = member()
    dt_own = S.cfl_dt(th)
    lim = forward_limit(th, dt_own)
    dyn, visc = dyn_steps(th, 0.1 * lim)
    ref = dict(lim=lim, true=dt_true, own=dt_own, dyn=dyn)[a.fd_ref]
    m = dict(dt_own=dt_own, dt_lim=lim, dt_dyn=dyn, dt_visc=visc, ref=ref,
             dts=[r * ref for r in a.ratios], dt_fd=a.fd_ratio * ref)
    print(f"[{time.time()-t0:6.0f}s] member {b}: lim/true {lim/dt_true:.3f} own/true {dt_own/dt_true:.3f} "
          f"dyn/true {dyn/dt_true:.3f} visc/true {visc/dt_true:.3f}", flush=True)
    for form in a.forms:
        smooth = form == "smooth"
        Gfd, base = fd_grad(th, m["dt_fd"], smooth)
        mse, losses = [], []
        for dt in m["dts"]:
            v, g = jax.jit(jax.value_and_grad(loss_fn(dt, smooth)))(jnp.asarray(th))
            g = np.asarray(g)
            losses.append(float(v))
            mse.append(float(np.mean((g - Gfd) ** 2)) if np.all(np.isfinite(g)) else float("inf"))
        m[form] = mse
        same = []
        for r in a.same_dt:
            dt = r * ref
            g = np.asarray(jax.jit(jax.grad(loss_fn(dt, smooth)))(jnp.asarray(th)))
            Gs, _ = fd_grad(th, dt, smooth)
            same.append(dict(ratio=r, mse_ad_fd_same_dt=float(np.mean((g - Gs) ** 2)), mean_ad2=float(np.mean(g**2)),
                             mse_ad_fd_fixed_dt=float(np.mean((g - Gfd) ** 2))))
            print(f"   same-dt check x={r}: (AD-FD same dt)^2 {same[-1]['mse_ad_fd_same_dt']:.2e}  (AD-FD fixed dt)^2 "
                  f"{same[-1]['mse_ad_fd_fixed_dt']:.2e}  AD^2 {same[-1]['mean_ad2']:.2e}", flush=True)
        m[form + "_same_dt"] = same
        m[form + "_loss"] = losses
        m[form + "_loss_fd"] = base
        m[form + "_gfd_rms"] = float(np.sqrt(np.mean(Gfd**2)))
        print(f"[{time.time()-t0:6.0f}s] member {b} {form}: loss {base:.3g} " + " ".join(f"{v:.1e}" for v in mse), flush=True)
    res["members"].append(m)
    json.dump(res, open(a.out, "w"), indent=1)
print("done", a.out)
