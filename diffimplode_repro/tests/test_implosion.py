"""Known-answer and consistency tests for the implosion solver."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diffimplode.implosion as I
import diffimplode.physics as ph


def test_initial_grid_masses_and_radii():
    for zoning in ["equal", "matched"]:
        cfg = I.Config(zoning=zoning)
        r, m = I.initial_grid(cfg)
        R_in = (cfg.R_out**3 - 3 * cfg.M_ice / (4 * np.pi * ph.RHO_ICE)) ** (1 / 3)
        assert r[-1] == pytest.approx(cfg.R_out, rel=1e-12)
        assert r[cfg.n_gas] == pytest.approx(R_in, rel=1e-12)
        assert np.sum(m[cfg.n_gas:]) == pytest.approx(cfg.M_ice, rel=1e-12)
    cfg = I.Config(zoning="matched")
    r, m = I.initial_grid(cfg)
    assert m[cfg.n_gas - 1] == pytest.approx(m[cfg.n_gas], rel=1e-9)      # mass-matched interface


def _cold_energy(rho):
    """E_cold(rho) = int_0^rho P_cold / rho'^2 drho' (numerical)."""
    x = np.logspace(-8, np.log10(rho), 20000)
    return np.trapezoid(np.asarray(ph.p_cold(jnp.asarray(x))) / x**2, x)


def test_energy_conservation_constant_drive():
    """No radiation: change in total energy = P_ext * (V0 - V1) for a constant drive."""
    P_TW = 1.0
    cfg = I.Config(t_stop=0.6e-9, n_t=20000, brems=False)
    pulse = (jnp.array([0.0, 1.0]), jnp.array([P_TW, P_TW]))
    carry0, m = I.init_state(cfg)
    carry, _ = I.run(cfg, pulse)

    def energy(c):
        r, u, Te, Ti = [np.asarray(a) for a in c[:4]]
        V = 4 * np.pi / 3 * np.diff(r**3)
        rho = np.asarray(m) / V
        ee, ei = [np.asarray(a) for a in ph.specific_energies(jnp.asarray(rho), jnp.asarray(Te), jnp.asarray(Ti))]
        mnode = np.concatenate([[0], 0.5 * (np.asarray(m)[1:] + np.asarray(m)[:-1]), [0.5 * np.asarray(m)[-1]]])
        Ec = sum(mi * _cold_energy(ri) for mi, ri in zip(np.asarray(m), rho))
        return 0.5 * np.sum(mnode * u**2) + np.sum(np.asarray(m) * (ee + ei)) + Ec, 4 * np.pi / 3 * r[-1] ** 3

    E0, V0 = energy(carry0)
    E1, V1 = energy(carry)
    work = float(ph.ablation_pressure(P_TW, cfg.R_out)) * (V0 - V1)
    assert (E1 - E0) == pytest.approx(work, rel=0.02)


def _rhoR_final(cfg):
    def J(t):
        c, m = I.run(cfg, I.bounded_pulse(t))
        r = c[0]
        rho = m / (4 * np.pi / 3 * (r[1:] ** 3 - r[:-1] ** 3))
        return jnp.sum(rho * (r[1:] - r[:-1]))
    return J


def _exact_cfg(cond):
    """Fixed dt, no coefficient freezing, flux limiters off: AD and FD then
    differentiate the same smooth discrete map."""
    return I.Config(t_stop=1.2e-9, n_t=20000, freeze=(), adaptive=False, flux_lim_e=1e6,
                    flux_lim_i=1e6, cond_e=cond, cond_i=cond)


def test_exact_adjoint_matches_fd_componentwise_without_conduction():
    """Known answer for the AD machinery: FD converges to AD to ~1e-6 here."""
    th = jnp.asarray(-1.0 * np.abs(np.linspace(-1, 1, 500)))
    J = _rhoR_final(_exact_cfg(False))
    f, g = jax.jit(J), np.asarray(jax.jit(jax.grad(J))(th))
    for i in [100, 250, 400]:
        fd = (float(f(th.at[i].add(1e-5))) - float(f(th.at[i].add(-1e-5)))) / 2e-5
        assert g[i] == pytest.approx(fd, rel=1e-4)


def test_exact_adjoint_matches_fd_along_gradient_with_conduction():
    """With conduction the implicit solves leave ~1e-6 relative roundoff noise in the
    forward map, so componentwise FD is noise-dominated below eps ~ 3e-3 (it agrees with
    AD to 3-6% at eps = 1e-2 - 3e-2, then wanders). The directional derivative along the
    gradient has a signal |g| eps that is ~30x larger than any single component's, so it
    is the clean check: d/ds J(th + s g/|g|) at s = 0 must equal |g|.
    Measured: AD 0.9119; FD 0.9130-0.9192 for s = 1e-4..1e-2 (roughness, not convergence).
    Negative control: the all-coefficients-frozen gradient (0.9019) fails this test at 1.6-1.7%."""
    th = jnp.asarray(-1.0 * np.abs(np.linspace(-1, 1, 500)))
    J = _rhoR_final(_exact_cfg(True))
    f, g = jax.jit(J), jax.jit(jax.grad(J))(th)
    gn = float(jnp.linalg.norm(g))
    d = g / gn
    for s in [1e-2, 3e-3]:
        fd = (float(f(th + s * d)) - float(f(th - s * d))) / (2 * s)
        assert gn == pytest.approx(fd, rel=1e-2)


def test_default_adjoint_is_ascent_direction():
    """Default settings (adaptive dt with dt frozen in the adjoint; since the units fix no
    transport coefficient is frozen): moving along the gradient must increase the objective,
    at between 0.2x and 1.5x the rate it predicts. The run must reach t_stop (a run that
    exhausts n_t returns a truncated, too-low chi with no error)."""
    th = jnp.asarray(-1.0 * np.abs(np.linspace(-1, 1, 500)))
    cfg = I.Config(t_stop=1.9e-9, n_t=30000)
    m0 = jax.jit(lambda t: I.metrics(cfg, I.bounded_pulse(t)))(th)
    assert float(m0["t_end"]) >= cfg.t_stop * (1 - 1e-9)
    chi = lambda t: I.metrics(cfg, I.bounded_pulse(t))["chi"]
    f, g = jax.jit(chi), np.asarray(jax.jit(jax.grad(chi))(th))
    gn = np.linalg.norm(g)
    s = 1e-2
    ratio = (float(f(th + s * g / gn)) - float(f(th))) / (s * gn)
    assert 0.2 < ratio < 1.5


def test_bounded_pulse_has_fixed_energy_and_bounds():
    th = jnp.asarray(np.random.default_rng(0).uniform(-5, 5, 500))
    t, P = I.bounded_pulse_knots(th)
    assert float(jnp.trapezoid(P, t)) == pytest.approx(25.0, rel=1e-10)
    assert float(P[:-1].min()) > 0.001 and float(P.max()) < 25.0


def test_gopalaswamy_fit_recovers_paper_parameters():
    """Planted truth: fitting the paper's own pulse returns b1 = 5.4, b2 = 2.9, t_rise = 1.1."""
    from diffimplode.reference import fit_gopalaswamy, gopalaswamy_pulse
    t = np.linspace(0, 1.6, 3000)
    P, _ = gopalaswamy_pulse(t)
    fit = fit_gopalaswamy(t, P, frac=0.999)
    assert fit["beta1"] == pytest.approx(5.4, rel=0.02)
    assert fit["beta2"] == pytest.approx(2.9, rel=0.02)
    assert fit["t_rise"] == pytest.approx(1.1, rel=0.01)


def test_gopalaswamy_fit_with_free_foot_power():
    """P0 = None fits the foot too: it recovers the paper's pulse (P0 0.015) and a synthetic
    pulse with a 15x lower foot. Negative control: fixing P0 at 0.015 on the low-foot pulse
    puts beta1 on its bound."""
    from diffimplode.reference import fit_gopalaswamy, gopalaswamy_pulse
    t = np.linspace(0, 1.5, 3000)
    P, _ = gopalaswamy_pulse(t)
    fit = fit_gopalaswamy(t, P, P0=None, frac=0.999)
    assert (fit["beta1"], fit["beta2"], fit["t_rise"], fit["P0"]) == pytest.approx((5.4, 2.9, 1.1, 0.015), rel=0.02)
    P, _ = gopalaswamy_pulse(t, beta1=4.5, beta2=2.4, t_rise=1.2, P0=1e-3)
    fit = fit_gopalaswamy(t, P, P0=None, frac=0.999)
    assert (fit["beta1"], fit["beta2"], fit["t_rise"], fit["P0"]) == pytest.approx((4.5, 2.4, 1.2, 1e-3), rel=0.02)
    assert fit_gopalaswamy(t, P, frac=0.999)["beta1"] == pytest.approx(30.0)
