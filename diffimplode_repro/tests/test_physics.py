"""Known-answer tests for the EOS, transport and reactivity models."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diffimplode.physics as ph


def test_degenerate_pressure_2p17_rho53():
    """Standard ICF scaling: P_F = 2.17 rho^(5/3) Mbar for DT (rho in g/cc)."""
    for rho in [0.25, 10.0, 300.0]:
        assert float(ph.p_degenerate(rho)) / ph.MBAR == pytest.approx(2.17 * rho ** (5 / 3), rel=0.02)


def test_cold_ice_has_zero_pressure():
    P = sum(ph.pressures(jnp.array(ph.RHO_ICE), jnp.array(0.0), jnp.array(0.0)))
    assert abs(float(P)) < 1e-6 * ph.P_DEG_ICE


def test_cold_binding_negligible_in_gas_and_compressed_fuel():
    assert abs(float(ph.p_cold(6e-4))) < 1e-6 * float(ph.p_degenerate(6e-4)) + 1.0
    assert abs(float(ph.p_cold(300.0))) < 0.15 * float(ph.p_degenerate(300.0))


def test_eos_thermodynamic_consistency():
    """rho^2 de/drho|_T = P - T dP/dT|_rho for the electron part."""
    def e_e(rho, T):
        return ph.specific_energies(rho, T, 0.0)[0]

    def P_e(rho, T):
        return ph.pressures(rho, T, 0.0)[0]
    for rho, T in [(0.25, 0.1), (1.0, 10.0), (100.0, 300.0), (50.0, 5000.0)]:
        rho, T = jnp.array(rho), jnp.array(T)
        lhs = rho**2 * jax.grad(e_e, 0)(rho, T)
        rhs = P_e(rho, T) - T * jax.grad(P_e, 1)(rho, T)
        assert float(lhs) == pytest.approx(float(rhs), rel=1e-8)


@pytest.mark.parametrize("T_keV, sv", [(1, 6.857e-21), (2, 2.977e-19), (5, 1.366e-17),
                                        (10, 1.136e-16), (20, 4.330e-16), (50, 8.649e-16)])
def test_bosch_hale_dt_table(T_keV, sv):
    """Bosch & Hale (1992), Table VIII."""
    assert float(ph.sigmav_dt(jnp.array(T_keV * 1e3))) == pytest.approx(sv, rel=0.01)


def test_chi_reproduces_paper_best_design():
    """Paper Sec. IV.1: rhoR 190 mg/cm2, Y 1.93e15, M 7.76 ug -> chi = 0.527."""
    assert float(ph.chi_no_alpha(0.190, 1.93e15, 7.76e-6)) == pytest.approx(0.527, abs=0.002)


def test_ablation_pressure_scaling():
    """Eq. 1: 40 Mbar at I15/lambda = 1 (lambda = 0.351 um)."""
    R0 = 400e-4
    P_TW = 0.351 * 1e15 * 4 * np.pi * R0**2 / 1e12   # power giving I15 = 0.351
    assert float(ph.ablation_pressure(P_TW, R0)) / ph.MBAR == pytest.approx(40.0, rel=0.01)


def test_spitzer_conductivity_value():
    """kappa_e in erg/(cm s eV) against Spitzer's kappa = 1.84e-5 T_K^{5/2} / lnL erg/(cm s K)
    (Spitzer, Physics of Fully Ionized Gases; NRL formulary), converted per eV. This is a
    different representation from the code's gamma0 n T tau / m, so it checks the units.
    The previous version of this test rebuilt the code's own expression and passed with the
    conductivity 1/EV = 6.24e11 too large. Negative control: that old value fails here by 12
    orders of magnitude. Measured: code 2.452e16, Spitzer 2.448e16 (0.2%)."""
    rho, T = 1.0, 1000.0
    n = rho / ph.M_I
    lnL = 24 - np.log(np.sqrt(n) / T)
    K_PER_EV = 11604.518
    spitzer = 1.84e-5 * (T * K_PER_EV) ** 2.5 / lnL * K_PER_EV
    assert float(ph.kappa_e(jnp.array(rho), jnp.array(T))) == pytest.approx(spitzer, rel=0.02)
