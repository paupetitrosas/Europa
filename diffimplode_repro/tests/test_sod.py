"""Known-answer tests for the Sod module."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diffimplode.sod as S


def test_star_state_gamma_14_textbook():
    """Toro (2009) Table 4.3, test 1 (Sod, gamma = 1.4): p* = 0.30313, u* = 0.92745."""
    st = S.star_state(g=1.4)
    assert st["p"] == pytest.approx(0.30313, abs=2e-5)
    assert st["u"] == pytest.approx(0.92745, abs=2e-5)
    assert st["rhoL"] == pytest.approx(0.42632, abs=2e-5)
    assert st["rhoR"] == pytest.approx(0.26557, abs=2e-5)


def test_exact_solution_matches_exactpack():
    ep = pytest.importorskip("exactpack.solvers.riemann")
    x = np.linspace(0.0005, 0.9995, 2001)
    sol = ep.IGEOS_Solver(xmin=0., xd0=0.5, xmax=1., t=0.2, rl=1., ul=0., pl=1., gl=5 / 3,
                          rr=0.125, ur=0., pr=0.1, gr=5 / 3)._run(x, 0.2)
    rho, u, p = S.exact_sod(jnp.asarray(x))
    assert np.max(np.abs(np.asarray(rho) - sol["density"])) < 1e-9
    assert np.max(np.abs(np.asarray(p) - sol["pressure"])) < 1e-9


def test_equal_mass_grid_puts_jump_at_cell_400():
    assert np.argmin(np.abs(S.X_NODES - 0.5)) == 400
    m = np.where(S.XC0 < 0.5, 1.0, 0.125) * S.DX0
    assert np.allclose(m, m[0])


def test_true_ic_converges_to_exact():
    th = jnp.asarray(S.true_theta())
    mse = float(S.mse_term(th, 0.1 * S.cfl_dt(), C1=0.5, C2=2.0))
    assert 1e-5 < mse < 1e-4          # viscous smearing only


def test_ad_gradient_matches_fd_at_same_dt():
    th = jnp.asarray(S.true_theta() + 0.1 * np.random.default_rng(0).standard_normal(900))
    dt = 0.1 * S.cfl_dt()
    f = jax.jit(lambda t: S.mse_term(t, dt))
    g = np.asarray(jax.grad(lambda t: S.mse_term(t, dt))(th))
    for i in [3, 200, 399, 420, 700]:
        e = jnp.zeros(900).at[i].set(1e-6)
        fd = (float(f(th + e)) - float(f(th - e))) / 2e-6
        assert g[i] == pytest.approx(fd, rel=1e-4, abs=1e-10)
