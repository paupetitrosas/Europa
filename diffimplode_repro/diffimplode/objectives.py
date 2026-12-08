"""Objectives other than chi for the implosion solver, and a hydro-equivalent scaling of
the target and the pulse (scripts/objective_study.py, docs/objective-study.md).

`metrics_ext` runs the unchanged step of `implosion.make_step` and keeps four running
extremes next to it:

  E_gas      largest internal energy of the gas fill (the first n_gas zones), erg.
             Thermal energy of ions and electrons, `physics.specific_energies`.
  rhoR_max   largest total areal density, g/cm^2.
  CR         convergence ratio: initial radius of the gas/ice interface over its smallest.
  v_imp      largest inward speed of the ice shell (mass-averaged over its zones), cm/s.

The extremes are taken over time steps with max/min, so their derivative is the derivative
at the step where the extreme is reached.

Hydro-equivalent scaling by a length factor s: radii and times are multiplied by s, masses
by s^3, laser power by s^2 and laser energy by s^3 (the beam radius and the power offset of
`physics.ablation_pressure` scale with them), so the laser intensity and every velocity,
density and temperature of an ideal-hydrodynamics run are unchanged. Conduction,
electron-ion equilibration and bremsstrahlung do not follow this scaling.
"""
import jax.numpy as jnp

from . import implosion as I
from . import physics as ph
from .scan import checkpointed_scan

OBJECTIVES = ("chi", "egas", "rhor")
W_CR = 50.0   # weight of the convergence-ratio penalty in the "rhor" score


def scaled_config(cfg, s):
    """The target of `cfg` scaled by the length factor s (see the module docstring)."""
    return cfg.with_(R_out=cfg.R_out * s, M_ice=cfg.M_ice * s**3, t_stop=cfg.t_stop * s,
                     dt_max=cfg.dt_max * s, r_beam=cfg.r_beam * s, p_floor=cfg.p_floor * s * s)


def scaled_pulse(theta, s=1.0):
    """Bounded pulse (Eqs. 13-15) scaled by s: times * s, power * s^2, so energy * s^3.
    Returns (knot times in s, power in TW); s = 1 is `implosion.bounded_pulse`."""
    t_hat, P_hat = I.bounded_pulse_knots(theta)
    return t_hat * 1e-9 * s, P_hat * s * s


def metrics_ext(cfg, pulse):
    """`implosion.metrics` plus E_gas, rhoR_max, CR and v_imp (module docstring)."""
    carry, m = I.init_state(cfg)
    step = I.make_step(cfg, m, pulse)
    ng = cfg.n_gas

    def diag(c):
        r, u, Te, Ti = c[0], c[1], c[2], c[3]
        rho = m / I.zone_volumes(r, cfg.geom)
        ee, ei = ph.specific_energies(rho, Te, Ti)
        u_ice = jnp.sum(m[ng:] * 0.5 * (u[ng:-1] + u[ng + 1:])) / jnp.sum(m[ng:])
        return (jnp.sum(m[:ng] * (ee[:ng] + ei[:ng])), jnp.sum(rho * (r[1:] - r[:-1])),
                r[ng], u_ice)

    def ext_step(c, k):
        core, (E, rR, r_min, u_min) = c
        core = step(core, k)
        e, x, ri, ui = diag(core)
        return core, (jnp.maximum(E, e), jnp.maximum(rR, x), jnp.minimum(r_min, ri),
                      jnp.minimum(u_min, ui))

    r_if0 = carry[0][ng]
    core, (E, rR, r_min, u_min) = checkpointed_scan(ext_step, (carry, diag(carry)), cfg.n_t, cfg.block)
    Y, YrhoR, Yt, n_used = core[-1]
    Ys = Y + 1e-30
    rhoR_ba = YrhoR / Ys
    return dict(chi=ph.chi_no_alpha(rhoR_ba, Y, jnp.sum(m)), Y=Y, rhoR=rhoR_ba, t_burn=Yt / Ys,
                t_end=core[5], n_used=n_used, E_gas=E, rhoR_max=rR, CR=r_if0 / r_min, v_imp=-u_min)


def score(met, objective, ref):
    """Dimensionless figure of merit, larger is better, equal to 1 for the reference design.

    chi   chi / chi_ref
    egas  E_gas / E_gas_ref
    rhor  rhoR_max / rhoR_max_ref - W_CR * max(0, CR / CR_ref - 1)^2
          (areal density, with convergence beyond the reference design's penalised)
    `ref` holds the four reference values; `met` is the output of `metrics_ext`."""
    if objective == "chi":
        return met["chi"] / ref["chi"]
    if objective == "egas":
        return met["E_gas"] / ref["E_gas"]
    if objective == "rhor":
        return met["rhoR_max"] / ref["rhoR_max"] - W_CR * jnp.maximum(met["CR"] / ref["CR"] - 1.0, 0.0) ** 2
    raise ValueError(objective)
