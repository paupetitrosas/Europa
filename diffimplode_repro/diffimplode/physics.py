"""Material and transport models for the DT implosion code (CGS units, T in eV).

The paper uses FEOS tables (a QEOS extension). Those tables are not available,
so this module uses an analytic, thermodynamically consistent substitute:
  * fully ionised DT (Z = 1, A = 2.515), ideal ions;
  * electrons as an ideal Fermi gas through the interpolation
        eps_e = sqrt((1.5 T)^2 + (0.6 E_F)^2),  P_e = (2/3) n_e eps_e,
    which is exact in both the classical and degenerate limits and satisfies
    the thermodynamic consistency relation rho^2 de/drho|_T = P - T dP/dT|_rho;
  * a cold "binding" pressure that makes solid DT ice (0.25 g/cc) sit at P = 0
    when cold, as QEOS does with its Barnes correction, and that switches off at
    gas densities.
Under adiabatic compression this EOS gives T proportional to rho^(2/3) for both
species, which the solver uses directly.

Transport: Epperlein-Haines (Z = 1) electron conductivity, Braginskii ion
conductivity, NRL-formulary collision times and Coulomb logarithms, harmonic
flux limiting, Spitzer electron-ion equilibration, NRL bremsstrahlung,
Bosch-Hale DT reactivity.
"""
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------- constants
EV = 1.602176634e-12          # erg
AMU = 1.66053907e-24          # g
M_E = 9.1093837e-28           # g
HBAR = 1.054571817e-27        # erg s
A_DT = 2.515                  # mean ion mass number of 50:50 DT
M_I = A_DT * AMU              # g
RHO_ICE = 0.25                # g/cc, solid DT
MBAR = 1e12                   # dyn/cm^2

# E_F [eV] = C_EF * n_e^(2/3)
C_EF = HBAR**2 / (2 * M_E) * (3 * np.pi**2) ** (2.0 / 3.0) / EV


def fermi_energy(rho):
    return C_EF * (rho / M_I) ** (2.0 / 3.0)


def p_degenerate(rho):
    """Zero-temperature electron pressure (dyn/cm^2): 0.4 n_e E_F, ~2.17 rho^(5/3) Mbar."""
    return 0.4 * (rho / M_I) * fermi_energy(rho) * EV


P_DEG_ICE = float(p_degenerate(RHO_ICE))
RHO_SWITCH = 0.08             # g/cc: binding switched off well below solid density


def _switch(rho):
    x = (rho / RHO_SWITCH) ** 4
    return x / (1 + x)


_SW_ICE = float(_switch(np.float64(RHO_ICE)))


def p_cold(rho):
    """Binding correction (<= 0) so that P(rho_ice, T=0) = 0."""
    return -P_DEG_ICE * (rho / RHO_ICE) ** (4.0 / 3.0) * _switch(rho) / _SW_ICE


def eps_e(rho, Te):
    """Mean electron energy (eV) in the Fermi-gas interpolation."""
    return jnp.sqrt((1.5 * Te) ** 2 + (0.6 * fermi_energy(rho)) ** 2)


def pressures(rho, Te, Ti):
    """Return (P_e, P_i, P_cold) in dyn/cm^2."""
    n = rho / M_I
    Pe = (2.0 / 3.0) * n * eps_e(rho, Te) * EV
    Pi = n * Ti * EV
    return Pe, Pi, p_cold(rho)


def heat_capacities(rho, Te):
    """Specific heats per unit mass per eV: (c_e, c_i) in erg/g/eV."""
    ce = EV / M_I * 2.25 * Te / eps_e(rho, Te)
    ci = 1.5 * EV / M_I
    return ce, ci


def specific_energies(rho, Te, Ti):
    """Thermal + degenerate specific energies (erg/g), excluding the cold binding term."""
    return eps_e(rho, Te) * EV / M_I, 1.5 * Ti * EV / M_I


def sound_speed(rho, Te, Ti):
    Pe, Pi, _ = pressures(rho, Te, Ti)
    return jnp.sqrt(5.0 / 3.0 * (Pe + Pi) / rho)


def softfloor(x, lo, width=0.5):
    """Smooth max(x, lo)."""
    return lo + width * jnp.logaddexp(0.0, (x - lo) / width)


def t_eff(rho, Te):
    """Effective electron temperature (eV) including degeneracy: (2/3) eps_e."""
    return (2.0 / 3.0) * eps_e(rho, Te)


def coulomb_log_e(rho, Te):
    n = rho / M_I
    T = t_eff(rho, Te)
    return softfloor(24.0 - jnp.log(jnp.sqrt(n) / T), 2.0)


def coulomb_log_i(rho, Ti):
    n = rho / M_I
    Ts = softfloor(Ti, 1e-2, 1e-2)
    return softfloor(23.0 - jnp.log(jnp.sqrt(2 * n) * Ts ** -1.5), 2.0)


def tau_e(rho, Te):
    """NRL electron collision time (s), Z = 1, with degeneracy via T_eff."""
    n = rho / M_I
    return 3.44e5 * t_eff(rho, Te) ** 1.5 / (n * coulomb_log_e(rho, Te))


def tau_i(rho, Ti):
    n = rho / M_I
    Ts = softfloor(Ti, 1e-2, 1e-2)
    return 2.09e7 * Ts**1.5 * np.sqrt(A_DT) / (n * coulomb_log_i(rho, Ti))


GAMMA0_EH = 3.2     # Epperlein-Haines electron conductivity coefficient, Z = 1
GAMMA0_I = 3.906    # Braginskii ion conductivity coefficient


def kappa_e(rho, Te):
    """Electron thermal conductivity, flux = -kappa dTe/dr with Te in eV: erg/(cm s eV).
    gamma0 n (kT) tau / m is the coefficient of grad(kT); the solver takes grad(T[eV]),
    hence the second factor EV. Before the units fix it was missing (kappa 6.24e11 too large)."""
    n = rho / M_I
    return GAMMA0_EH * n * Te * EV * tau_e(rho, Te) / M_E * EV


def kappa_i(rho, Ti):
    """Ion thermal conductivity, erg/(cm s eV); same convention as kappa_e."""
    n = rho / M_I
    return GAMMA0_I * n * Ti * EV * tau_i(rho, Ti) / M_I * EV


def free_stream_e(rho, Te):
    """Electron free-streaming heat flux scale n T v_te (erg/cm^2/s)."""
    n = rho / M_I
    T = t_eff(rho, Te)
    return n * T * EV * jnp.sqrt(T * EV / M_E)


def free_stream_i(rho, Ti):
    n = rho / M_I
    Ts = softfloor(Ti, 1e-2, 1e-2)
    return n * Ts * EV * jnp.sqrt(Ts * EV / M_I)


def nu_ei(rho, Te):
    """Equilibration coefficient per unit mass: dE_e/dt = -nu (Te - Ti), erg/(g s eV)."""
    n = rho / M_I
    return 3.0 * (M_E / M_I) * n * EV / (tau_e(rho, Te) * rho)


BREMS_TCUT = 200.0  # eV; optically thick cold fuel does not radiate (see README)


def brems_coeff(rho, Te):
    """Bremsstrahlung loss per unit mass divided by Te: loss = b * Te (erg/g/s)."""
    n = rho / M_I
    Ts = softfloor(Te, 1e-2, 1e-2)
    P = 1.69e-25 * n * n * jnp.sqrt(Ts)          # erg/cm^3/s (NRL, Z = 1)
    sw = Ts**4 / (Ts**4 + BREMS_TCUT**4)
    return P * sw / (rho * Ts)


# Bosch & Hale (1992) D(T,n)alpha reactivity, T in keV, <sigma v> in cm^3/s
_BG, _MRC2 = 34.3827, 1124656.0
_C = (1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5)


def sigmav_dt(Ti_eV):
    T = softfloor(Ti_eV * 1e-3, 0.05, 0.01)   # keV, floored at 50 eV (reactivity ~1e-32 there)
    C1, C2, C3, C4, C5, C6, C7 = _C
    theta = T / (1 - T * (C2 + T * (C4 + T * C6)) / (1 + T * (C3 + T * (C5 + T * C7))))
    xi = (_BG**2 / (4 * theta)) ** (1.0 / 3.0)
    return C1 * theta * jnp.sqrt(xi / (_MRC2 * T**3)) * jnp.exp(-3 * xi)


def chi_no_alpha(rhoR, Y, M_stag):
    """Eq. 11. rhoR in g/cm^2, Y neutrons, M_stag in g."""
    return (rhoR / 1.0) ** 0.61 * (0.12 * Y / 1e16 * 1e-3 / M_stag) ** 0.34


def ablation_pressure(power_TW, R0, lam_um=0.351, r_beam=358e-4, p_floor=1e-4):
    """Eqs. 1 and 16: laser power (TW) -> ablation pressure (dyn/cm^2).

    A0 is the initial target surface area 4 pi R0^2 (see README for why).
    A small power offset, p_floor (TW), keeps d(P^(2/3))/dP finite at zero power.
    """
    A0 = 4 * np.pi * R0**2
    A_beam = np.pi * r_beam**2
    from scipy.special import erf
    I15 = (power_TW + p_floor) * 1e12 * 1e7 / A0 / 1e22 * erf(A0 / A_beam)   # W/cm^2 / 1e15
    I15_floor = p_floor * 1e19 / A0 / 1e22 * erf(A0 / A_beam)
    return 40.0 * MBAR * ((I15 / lam_um) ** (2.0 / 3.0) - (I15_floor / lam_um) ** (2.0 / 3.0))
