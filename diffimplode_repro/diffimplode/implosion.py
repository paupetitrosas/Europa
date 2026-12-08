"""Differentiable 1D spherical implosion model driven by an external pressure (paper Sec. II.B).

Following Herrmann, Tabak & Lindl, only the unablated DT fuel (ice shell plus
vapour fill) is simulated; the laser enters as an ablation pressure on the outer
boundary (Eqs. 1, 16). Physics per time step (operator split):
  1. staggered-grid Lagrangian hydrodynamics (von Neumann-Richtmyer) with a
     smoothed artificial viscosity (Eq. 2); adiabatic T ~ rho^(2/3) for both
     species plus viscous heating of the ions;
  2. implicit electron-ion equilibration (closed form per zone);
  3. implicit flux-limited electron conduction + bremsstrahlung (tridiagonal);
  4. implicit flux-limited ion conduction (tridiagonal);
  5. DT burn diagnostics (no alpha deposition, no depletion).
The run is a fixed number of steps N_t, so it is one scan and reverse-mode AD
through it gives the adjoint ("discretise-then-optimise"). The paper uses a fixed
dt = t_stop/N_t; that mode is available (adaptive=False), but by default dt is
Courant-limited and treated as a constant in the backward pass. Measured for
the paper's fitted pulse on the default target (t_stop 2.3 ns): 15,286 adaptive steps; a
fixed dt was unstable with 2.5x as many steps (NaN) and stable with 3x (chi within 0.4%)
(scripts/dt_ratio.py, logs/dt_ratio.log).
"""
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph
from .scan import checkpointed_scan


@dataclass(frozen=True)
class Config:
    # Target and zoning defaults follow the paper's Fig. 5 as read from its vector data
    # (docs/diagnostics.md, "Diagnostic: cause of the gap"); before the units fix: 7.76 ug, 6e-4 g/cc, 43 + 77
    # matched zones.
    R_out: float = 400e-4        # cm, outer radius of the DT ice
    M_ice: float = 9.02e-6       # g, DT ice mass (the text's 7.76 ug is the "stagnated mass")
    rho_gas: float = 5e-4        # g/cc, DT vapour fill
    n_gas: int = 42
    n_ice: int = 78
    zoning: str = "equal"        # "equal" or "matched" (see initial_grid)
    match_frac: float = 0.08     # interface zone mass as a fraction of the gas mass
    T0: float = 0.1              # eV, initial temperature
    t_stop: float = 2.2e-9       # s
    n_t: int = 30000             # number of time steps (max steps if adaptive)
    adaptive: bool = True        # Courant-limited dt (frozen in adjoint); else dt = t_stop/n_t
    cfl: float = 0.3             # Courant number for adaptive dt
    dt_max: float = 1e-12        # s, cap on adaptive dt (resolves the pulse knots)
    C1q: float = 0.5             # linear viscosity coefficient
    C2q: float = 2.0             # quadratic viscosity coefficient
    eps_q: float = 1e-20         # Eq. 2 smoothing (velocities in cm/s)
    q_homologous: bool = True    # subtract homologous part of du in q (see make_step)
    freeze_coeffs: bool = False  # stop-gradient on T inside ALL transport/equilibration coefficients
    picard_e: int = 0            # extra limiter-update iterations in electron conduction
    freeze: tuple = ()           # stop-gradient on T in these coefficients only: any of "ce",
                                 # "nu", "kappa_e", "flux_e" (= both limiter parts), "flux_e_grad" (the
                                 # lagged |grad T_e| in the limiter), "flux_e_qfs" (T_e in q_FS), "kappa_i",
                                 # "brems". Default: nothing frozen. Before the units fix it was
                                 # ("flux_e_grad",), needed only because of the conductivity units error
                                 # (docs/deviations.md, item 6; docs/diagnostics.md).
    cond_e: bool = True          # physics switches (for diagnostics)
    cond_i: bool = True
    equil: bool = True
    brems: bool = True
    flux_lim_e: float = 0.06
    flux_lim_i: float = 1e6      # 1e6 = ion limiter off (before the units fix: 0.06; docs/deviations.md, item 15)
    geom: int = 3                # 3 sphere, 2 cylinder (per cm of length), 1 slab (per cm^2).
                                 # initial_grid, the drive and the metrics are spherical only;
                                 # geom != 3 is used by diffimplode/noh.py, which builds its own state
    r_beam: float = 358e-4       # cm, laser beam radius in the ablation pressure (Eq. 16)
    p_floor: float = 1e-4        # TW, power offset in the ablation pressure (physics.ablation_pressure)
    block: int = 500             # checkpoint block length

    def with_(self, **kw):
        return replace(self, **kw)


def _geometric_masses(total, n, m_first):
    """n masses m_first * g^k (k = 0..n-1) summing to total; solves for g."""
    from scipy.optimize import brentq
    if abs(total - n * m_first) < 1e-12 * total:
        return np.full(n, m_first)
    f = lambda g: m_first * (g**n - 1) / (g - 1) - total
    g = brentq(f, 1 + 1e-12, 10.0) if total > n * m_first else brentq(f, 1e-6, 1 - 1e-12)
    return m_first * g ** np.arange(n)


def initial_grid(cfg: Config):
    """Zone masses and node radii for the gas fill + ice shell.

    zoning = "equal": equal-mass zones in each region (gas zones ~30x lighter than ice).
    zoning = "matched": geometric zoning in both regions with the two zones touching
    the gas/ice interface of equal mass (match_frac * gas mass), growing away from it.
    """
    R_in = (cfg.R_out**3 - 3 * cfg.M_ice / (4 * np.pi * ph.RHO_ICE)) ** (1 / 3)
    M_gas = cfg.rho_gas * 4 * np.pi / 3 * R_in**3
    if cfg.zoning == "equal":
        mg = np.full(cfg.n_gas, M_gas / cfg.n_gas)
        mi = np.full(cfg.n_ice, cfg.M_ice / cfg.n_ice)
    else:
        m1 = cfg.match_frac * M_gas
        mg = _geometric_masses(M_gas, cfg.n_gas, m1)[::-1]     # light at centre
        mi = _geometric_masses(cfg.M_ice, cfg.n_ice, m1)       # light at inner surface
    m = np.concatenate([mg, mi])
    rho = np.concatenate([np.full(cfg.n_gas, cfg.rho_gas), np.full(cfg.n_ice, ph.RHO_ICE)])
    r = np.concatenate([[0.0], np.cumsum(m / rho * 3 / (4 * np.pi)) ** (1 / 3)])
    return r, m


def total_mass(cfg):
    return float(np.sum(initial_grid(cfg)[1]))


def zone_volumes(r, geom=3):
    """Zone volumes from node radii: sphere, cylinder per unit length, or slab per unit area."""
    if geom == 3:
        return 4 * np.pi / 3 * (r[1:] ** 3 - r[:-1] ** 3)
    if geom == 2:
        return np.pi * (r[1:] ** 2 - r[:-1] ** 2)
    return r[1:] - r[:-1]


def surface_area(r, geom=3):
    """Area of the surface at radius r, in the same convention as zone_volumes."""
    if geom == 3:
        return 4 * np.pi * r ** 2
    if geom == 2:
        return 2 * np.pi * r
    return jnp.ones_like(r)


def smin0(du, eps):
    """Eq. 2: smooth min(0, du)."""
    return 0.5 * (du - jnp.sqrt(du * du + eps))


def smax(a, b, eps):
    """Smooth max(a, b), same smoothing as Eq. 2."""
    return 0.5 * (a + b + jnp.sqrt((a - b) ** 2 + eps))


def _tridiag_diffusion(T, mc_dt, K, extra_diag=None):
    """Backward-Euler diffusion: (mc/dt) T' - div(K grad T') + extra*T' = (mc/dt) T.

    K has length N+1 (node conductances incl. both boundaries, zero there)."""
    d = mc_dt + K[:-1] + K[1:]
    if extra_diag is not None:
        d = d + extra_diag
    dl = jnp.concatenate([jnp.zeros(1), -K[1:-1]])
    du = jnp.concatenate([-K[1:-1], jnp.zeros(1)])
    return jax.lax.linalg.tridiagonal_solve(dl, d, du, (mc_dt * T)[:, None])[:, 0]


def _face_conductance(r, rc, kappa_face, qfs_face, T, geom=3):
    """area * kappa_eff / dr at interior nodes, with a harmonic flux limiter (lagged)."""
    dr = rc[1:] - rc[:-1]
    grad = jnp.abs(T[1:] - T[:-1]) / dr
    k_eff = kappa_face / (1.0 + kappa_face * grad / qfs_face)
    K = surface_area(r[1:-1], geom) * k_eff / dr
    return jnp.concatenate([jnp.zeros(1), K, jnp.zeros(1)])


def make_step(cfg: Config, m, pulse):
    """One time step. pulse = (t_knots [s], P_knots [TW]) gives laser power by
    linear interpolation (zero after the last knot)."""
    mnode = jnp.concatenate([0.5 * (m[1:] + m[:-1]), 0.5 * m[-1:]])   # nodes 1..N
    fl_e, fl_i = cfg.flux_lim_e, cfg.flux_lim_i
    tk, Pk = pulse

    def step(carry, k):
        r, u, Te, Ti, q, t, acc = carry
        V = zone_volumes(r, cfg.geom)
        rho = m / V
        Pe, Pi, Pc = ph.pressures(rho, Te, Ti)
        c = jnp.sqrt(5.0 / 3.0 * (Pe + Pi) / rho)

        # time step: fixed, or Courant-limited (frozen in the adjoint), never past t_stop
        if cfg.adaptive:
            dr = r[1:] - r[:-1]
            sig = c + 4 * cfg.C2q / 2.0 * jnp.abs(u[1:] - u[:-1])
            dt = jnp.minimum(cfg.cfl * jnp.min(dr / sig), cfg.dt_max)
            dt = jax.lax.stop_gradient(jnp.clip(jnp.minimum(dt, cfg.t_stop - t), 0.0, None))
        else:
            dt = jnp.where(t < cfg.t_stop * (1 - 1e-9), cfg.t_stop / cfg.n_t, 0.0)
        dt_safe = jnp.maximum(dt, 1e-30)

        P_ext = ph.ablation_pressure(jnp.interp(t + 0.5 * dt, tk, Pk, right=0.0), cfg.R_out, r_beam=cfg.r_beam,
                                      p_floor=cfg.p_floor)
        Pt = Pe + Pi + Pc + q
        dP = jnp.concatenate([Pt[1:] - Pt[:-1], P_ext[None] - Pt[-1:]])
        a = -surface_area(r[1:], cfg.geom) * dP / mnode
        u_new = u.at[1:].add(dt * a)
        r_new = r + dt * u_new
        V_new = zone_volumes(r_new, cfg.geom)
        rho_new = m / V_new

        # adiabatic compression (exact for this EOS) + viscous heating of ions
        comp = (rho_new / rho) ** (2.0 / 3.0)
        Te1, Ti1 = Te * comp, Ti * comp
        # velocity jump minus its homologous (u ~ r) part, so smooth spherical
        # convergence is not viscously heated (zero for the central zone)...
        du = u_new[1:] - u_new[:-1]
        if cfg.q_homologous:
            ubar = 0.5 * (u_new[1:] + u_new[:-1])
            rbar = 0.5 * (r_new[1:] + r_new[:-1])
            du = du - (r_new[1:] - r_new[:-1]) * ubar / rbar
            # ...and only in zones whose volume is decreasing, so q dV <= 0 always
            if cfg.geom == 3:   # this operation order is kept so spherical results stay bit-identical
                du_vol = (V_new - V) / (dt_safe * 4 * np.pi * rbar**2)
            else:
                du_vol = (V_new - V) / (dt_safe * surface_area(rbar, cfg.geom))
            du = smax(du, du_vol, cfg.eps_q)
        s = smin0(du, cfg.eps_q)
        q_new = 0.5 * (rho + rho_new) * (cfg.C2q * s * s - cfg.C1q * c * s)
        dvol = 1.0 / rho_new - 1.0 / rho
        ci = ph.heat_capacities(rho_new, Te1)[1]
        Ti1 = Ti1 - q_new * dvol / ci

        # Coefficients of the implicit transport steps are lagged (evaluated at the
        # old temperature). With freeze_coeffs or cfg.freeze their temperature dependence
        # is cut from the adjoint: the forward is unchanged, the backward pass sees frozen
        # coefficients. The default freezes nothing. Before the units fix the conductivities
        # were 1/EV too large and the exact adjoint grew exponentially, which is why these
        # options exist (docs/deviations.md, item 6); they are kept for that record.
        def lag_for(name):
            frz = cfg.freeze_coeffs or name in cfg.freeze
            return jax.lax.stop_gradient if frz else (lambda x: x)

        # electron-ion equilibration (implicit, closed form)
        ce = ph.heat_capacities(rho_new, lag_for("ce")(Te1))[0]
        nu = ph.nu_ei(rho_new, lag_for("nu")(Te1)) * (1.0 if cfg.equil else 0.0)
        Teq = (ce * Te1 + ci * Ti1) / (ce + ci)
        D = (Te1 - Ti1) / (1 + dt * nu * (1 / ce + 1 / ci))
        Te2 = Teq + ci * D / (ce + ci)
        Ti2 = Teq - ce * D / (ce + ci)

        # electron conduction + bremsstrahlung (implicit)
        rc = 0.5 * (r_new[1:] + r_new[:-1])
        rho_f = 0.5 * (rho_new[1:] + rho_new[:-1])
        Tek = lag_for("kappa_e")(Te2)
        Teq_fs = lag_for("flux_e")(lag_for("flux_e_qfs")(Te2))      # T inside q_FS(T)
        Te_grad = lag_for("flux_e")(lag_for("flux_e_grad")(Te2))    # T inside lagged |grad T|
        Tf, Tff = 0.5 * (Tek[1:] + Tek[:-1]), 0.5 * (Teq_fs[1:] + Teq_fs[:-1])
        Ke = (1.0 if cfg.cond_e else 0.0) * _face_conductance(r_new, rc, ph.kappa_e(rho_f, Tf), fl_e * ph.free_stream_e(rho_f, Tff), Te_grad, cfg.geom)
        ce2, _ = ph.heat_capacities(rho_new, lag_for("ce")(Te2))
        b = ph.brems_coeff(rho_new, lag_for("brems")(Te2)) * (1.0 if cfg.brems else 0.0)
        Te3 = _tridiag_diffusion(Te2, m * ce2 / dt_safe, Ke, extra_diag=m * b)
        for _ in range(cfg.picard_e):
            # re-evaluate the flux limiter at the predicted temperature and re-solve; the
            # limiter then depends on the implicitly smoothed field, not on raw T_old
            Tp = lag_for("flux_e")(Te3)
            Tpf = 0.5 * (Tp[1:] + Tp[:-1])
            Ke = (1.0 if cfg.cond_e else 0.0) * _face_conductance(r_new, rc, ph.kappa_e(rho_f, Tf), fl_e * ph.free_stream_e(rho_f, Tpf), Tp, cfg.geom)
            Te3 = _tridiag_diffusion(Te2, m * ce2 / dt_safe, Ke, extra_diag=m * b)

        # ion conduction (implicit)
        Tik = lag_for("kappa_i")(Ti2)
        Tfi = 0.5 * (Tik[1:] + Tik[:-1])
        Ki = (1.0 if cfg.cond_i else 0.0) * _face_conductance(r_new, rc, ph.kappa_i(rho_f, Tfi), fl_i * ph.free_stream_i(rho_f, Tfi), Tik, cfg.geom)
        Ti3 = _tridiag_diffusion(Ti2, m * ci / dt_safe, Ki)

        # burn diagnostics at t + dt
        t_new = t + dt
        n_i = rho_new / ph.M_I
        ydot = jnp.sum(0.25 * n_i * n_i * ph.sigmav_dt(Ti3) * V_new)
        rhoR = jnp.sum(rho_new * (r_new[1:] - r_new[:-1]))
        Y, YrhoR, Yt, n_used = acc
        acc = (Y + ydot * dt, YrhoR + ydot * rhoR * dt, Yt + ydot * t_new * dt, n_used + 1.0)
        return (r_new, u_new, Te3, Ti3, q_new, t_new, acc)

    def step_or_skip(carry, k):
        # once t_stop is reached the remaining steps are no-ops (skipped, not computed)
        return jax.lax.cond(carry[5] < cfg.t_stop * (1 - 1e-12), step, lambda c, kk: c, carry, k)

    return step_or_skip


def init_state(cfg: Config):
    r, m = initial_grid(cfg)
    N = len(m)
    T = jnp.full(N, cfg.T0)
    z = jnp.zeros(())
    return (jnp.asarray(r), jnp.zeros(N + 1), T, T, jnp.zeros(N), z, (z, z, z, z)), jnp.asarray(m)


def run(cfg: Config, pulse):
    """Run n_t steps (stopping at t_stop). Returns final carry and zone masses."""
    carry, m = init_state(cfg)
    step = make_step(cfg, m, pulse)
    return checkpointed_scan(step, carry, cfg.n_t, cfg.block), m


def metrics(cfg: Config, pulse):
    """Differentiable implosion metrics: chi_no_alpha, yield, burn-averaged rhoR,
    burn-weighted time, and the time reached (should equal t_stop)."""
    carry, m = run(cfg, pulse)
    Y, YrhoR, Yt, n_used = carry[-1]
    Ys = Y + 1e-30
    rhoR_ba = YrhoR / Ys
    chi = ph.chi_no_alpha(rhoR_ba, Y, jnp.sum(m))
    return dict(chi=chi, Y=Y, rhoR=rhoR_ba, t_burn=Yt / Ys, t_end=carry[5], n_used=n_used)


# ---------------------------------------------------------------- history (plots, no AD)
def run_history(cfg: Config, pulse, n_rec=400):
    """Run and record zone data every n_t/n_rec steps (plus t = 0). For plotting only."""
    carry, m = init_state(cfg)
    step = make_step(cfg, m, pulse)
    per = cfg.n_t // n_rec

    def rec(c):
        r, u, Te, Ti, q, t, acc = c
        V = zone_volumes(r, cfg.geom)
        rho = m / V
        Pe, Pi, Pc = ph.pressures(rho, Te, Ti)
        n_i = rho / ph.M_I
        ydot_z = 0.25 * n_i * n_i * ph.sigmav_dt(Ti) * V
        return dict(r=r, u=u, rho=rho, Te=Te, Ti=Ti, P=Pe + Pi + Pc, q=q, ydot_z=ydot_z,
                    Y=acc[0], t=t)

    def outer(c, j):
        def inner(cc, k):
            return step(cc, k), None
        c, _ = jax.lax.scan(inner, c, j * per + jnp.arange(per))
        return c, rec(c)

    run_ = jax.jit(lambda c: jax.lax.scan(outer, c, jnp.arange(n_rec)))
    final, hist = run_(carry)
    h0 = rec(carry)
    hist = {k: np.concatenate([np.asarray(h0[k])[None], np.asarray(v)]) for k, v in hist.items()}
    hist["m"] = np.asarray(m)
    return hist


def burn_summary(h):
    """Post-process a history: bang time (peak yield rate), yield, burn-averaged rhoR, chi."""
    t, Y = h["t"], h["Y"]
    ok = np.isfinite(Y)
    t, Y = t[ok], Y[ok]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, Y = t[keep], Y[keep]
    rhoR = np.sum(h["rho"] * np.diff(h["r"], axis=1), axis=1)[ok][keep]
    ydot = np.diff(Y) / np.diff(t)
    tm = 0.5 * (t[1:] + t[:-1])
    j = int(np.argmax(ydot))
    Yf = Y[-1]
    rr = np.sum(np.diff(Y) * 0.5 * (rhoR[1:] + rhoR[:-1])) / max(Yf, 1e-30)
    return dict(t_bang=tm[j], Y=Yf, rhoR=rr, chi=float(ph.chi_no_alpha(rr, Yf, h["m"].sum())),
                t_end=t[-1], ydot=ydot, t_mid=tm)


# ---------------------------------------------------------------- pulses
P_PEAK = 25.0     # TW
E_LASER = 25.0    # kJ (= TW ns)


def bounded_pulse_knots(theta):
    """Eqs. 13-15. Returns knot times (ns) and powers (TW); a zero is appended so
    the pulse ends at zero power (len(tau) = len(theta) + 1, see README)."""
    P_hat = P_PEAK * 0.5 * (jnp.tanh(theta) + 1.0)
    P_hat = jnp.concatenate([P_hat, jnp.zeros(1)])
    tau = jnp.linspace(0.0, 1.0, theta.shape[0] + 1)
    t_hat = E_LASER / jnp.trapezoid(P_hat, tau) * tau
    return t_hat, P_hat


def bounded_pulse(theta):
    """Pulse in solver units: (knot times in s, power in TW)."""
    t_hat, P_hat = bounded_pulse_knots(theta)
    return t_hat * 1e-9, P_hat


def smoothness_reg(theta, lam):
    """Eq. 17: lambda * sum of squared second differences of theta."""
    return lam * jnp.sum((theta[:-2] + theta[2:] - 2 * theta[1:-1]) ** 2)
