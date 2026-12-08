"""Noh's converging-shock problem, run through the implosion solver's own hydro step.

A cold uniform gas (gamma = 5/3) moves inward everywhere at speed u0. A shock forms at the
centre and moves out at u0/3. The exact solution at time t (alpha = 1 slab, 2 cylinder,
3 sphere) is
    r < r_s = u0 t / 3 :  rho = rho0 * 4^alpha,  u = 0,  e = u0^2 / 2
    r > r_s            :  rho = rho0 * (1 + u0 t / r)^(alpha - 1),  u = -u0,  e = 0.
The run calls implosion.make_step with conduction, equilibration and bremsstrahlung off and
zero drive. The DT EOS is then an ideal gas with gamma = 5/3 (rho0 = 1e-5 g/cc keeps the
cold-binding term off and the shocked gas non-degenerate; the upstream Mach number is ~200).

Acceptance gate, written before the first run. Runs: N = 100, 200, 400 zones of
equal initial width, to t = 0.6 R0/u0 (r_s = 0.2 R0), C1q = 0.5, C2q = 2.0 (the implosion
defaults), geometries 2 and 3, viscosity forms "homologous" (docs/deviations.md item 3) and "plain".
  L1       mass-weighted mean |rho/rho_exact - 1| over zones with r < 1.5 r_s
  plateau  mass-weighted mean rho/rho_exact over zones with 0.3 r_s < r < 0.8 r_s
  r_shock  radius where rho crosses the mean of the exact pre- and post-shock values at r_s
A viscosity form is ACCEPTABLE if at N = 400, in both geometries, plateau is within 2% of 1
and r_shock within 1% of r_s, and L1 falls from N = 100 to 200 to 400. The PREFERRED form has
the lower L1 at two or more of the three resolutions in both geometries; otherwise the
verdict is "mixed". Also reported, not part of the verdict: density of the innermost zone
(wall heating), the lowest ion temperature in the final state, and the energy drift.
Controls. Positive: the slab (alpha = 1, plain q) must meet the 2% / 1% bar at N = 400.
Negative: the spherical run scored against the cylindrical exact solution, and a run with
the quadratic viscosity off (C2q = 0), must both fail the bar.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import implosion as I
from . import physics as ph
from .scan import checkpointed_scan

RHO0, U0, R0, T0 = 1e-5, 1e7, 0.1, 1e-3      # g/cc, cm/s, cm, eV
GAMMA = 5.0 / 3.0


def exact(r, t, geom, rho0=RHO0, u0=U0):
    """Exact density, velocity and specific internal energy at radii r and time t."""
    r = np.asarray(r, dtype=float)
    rs = u0 * t * (GAMMA - 1) / 2
    post = r < rs
    rho = np.where(post, rho0 * ((GAMMA + 1) / (GAMMA - 1)) ** geom, rho0 * (1 + u0 * t / r) ** (geom - 1))
    return rho, np.where(post, 0.0, -u0), np.where(post, 0.5 * u0**2, 0.0), rs


def run(geom=3, n_zones=100, q_homologous=True, C1q=0.5, C2q=2.0, t_frac=0.6, cfl=0.3):
    """Run to t = t_frac * R0 / U0. Returns the final state and the gate metrics."""
    t_end = t_frac * R0 / U0
    r0 = np.linspace(0.0, R0, n_zones + 1)
    m = RHO0 * np.asarray(I.zone_volumes(r0, geom))
    cfg = I.Config(geom=geom, R_out=R0, T0=T0, t_stop=t_end, n_t=400 * n_zones, cfl=cfl,
                   dt_max=0.25 * (R0 / n_zones) / U0, C1q=C1q, C2q=C2q, q_homologous=q_homologous,
                   cond_e=False, cond_i=False, equil=False, brems=False)
    N = n_zones
    u = np.full(N + 1, -U0)
    u[0] = 0.0
    T = jnp.full(N, T0)
    z = jnp.zeros(())
    carry = (jnp.asarray(r0), jnp.asarray(u), T, T, jnp.zeros(N), z, (z, z, z, z))
    mj = jnp.asarray(m)
    step = I.make_step(cfg, mj, (jnp.array([0.0, 1.0]), jnp.array([0.0, 0.0])))
    r, u1, Te, Ti, q, t, acc = jax.jit(lambda c: checkpointed_scan(step, c, cfg.n_t, cfg.block))(carry)
    r, u1, Te, Ti = [np.asarray(a) for a in (r, u1, Te, Ti)]
    rho = m / np.asarray(I.zone_volumes(r, geom))
    rc = 0.5 * (r[1:] + r[:-1])
    ee, ei = [np.asarray(a) for a in ph.specific_energies(jnp.asarray(rho), jnp.asarray(Te), jnp.asarray(Ti))]
    e0e, e0i = [float(a) for a in ph.specific_energies(jnp.asarray(RHO0), jnp.asarray(T0), jnp.asarray(T0))]
    mnode = np.concatenate([[0.0], 0.5 * (m[1:] + m[:-1]), [0.5 * m[-1]]])
    E0 = 0.5 * np.sum(mnode * np.asarray(u) ** 2) + np.sum(m) * (e0e + e0i)
    E1 = 0.5 * np.sum(mnode * u1**2) + np.sum(m * (ee + ei))
    out = dict(geom=geom, n_zones=n_zones, q_homologous=q_homologous, C1q=C1q, C2q=C2q,
               t=float(t), t_end=t_end, n_used=float(acc[3]), r=r, rc=rc, rho=rho, u=u1, Te=Te, Ti=Ti,
               m=m, e=ee + ei, Ti_min=float(np.min(Ti)), energy_drift=float(E1 / E0 - 1))
    out.update(score(out, geom))
    return out


def score(s, geom_exact):
    """Gate metrics of a final state against the exact solution for geometry geom_exact."""
    rc, rho, m, t = s["rc"], s["rho"], s["m"], s["t"]
    if not (np.all(np.isfinite(rho)) and s["t"] >= s["t_end"] * (1 - 1e-9)):
        return dict(L1=np.inf, plateau=np.nan, r_shock_rel=np.nan, wall=np.nan, finished=False)
    rho_ex, _, _, rs = exact(rc, t, geom_exact)
    w = rc < 1.5 * rs
    L1 = float(np.sum(m[w] * np.abs(rho[w] / rho_ex[w] - 1)) / np.sum(m[w]))
    p = (rc > 0.3 * rs) & (rc < 0.8 * rs)
    plateau = float(np.sum(m[p] * rho[p] / rho_ex[p]) / np.sum(m[p])) if p.any() else np.nan
    post, pre = RHO0 * 4.0**geom_exact, RHO0 * 4.0 ** (geom_exact - 1)
    mid = 0.5 * (post + pre)
    below = np.where((rho < mid) & (rc > 0.5 * rs))[0]
    if len(below) and below[0] > 0:
        j = below[0]
        r_sh = rc[j - 1] + (rc[j] - rc[j - 1]) * (rho[j - 1] - mid) / (rho[j - 1] - rho[j])
    else:
        r_sh = np.nan
    return dict(L1=L1, plateau=plateau, r_shock_rel=float(r_sh / rs - 1), wall=float(rho[0] / rho_ex[0]),
                finished=True)


def meets_bar(s):
    """The 2% plateau / 1% shock-position bar of the gate."""
    return bool(s["finished"] and abs(s["plateau"] - 1) < 0.02 and abs(s["r_shock_rel"]) < 0.01)
