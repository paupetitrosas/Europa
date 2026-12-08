"""MagLIF similarity scaling (Ruiz et al. 2023, Papers I-III), evaluated at any current.

Every formula below is copied from the arXiv TeX sources and carries its locator:
  P1 = arXiv:2209.14909v2 (Paper I,  scaling_theory.tex)
  P2 = arXiv:2209.14911v2 (Paper II, current_scaling.tex)
Units follow the papers' "convenient units" unless a name says SI:
  current MA, time ns, length cm, mass per length g/cm, density g/cm^3,
  energy kJ, temperature keV, field T, pressure Mbar.

Works with floats or mpmath numbers (pass mp=True to use mpmath functions).
"""
import math

import mpmath

MU0 = 4e-7 * math.pi  # SI
KEV_J = 1.602176634e-16
M_P = 1.67262192369e-27


# --------------------------------------------------------------------------
# Anchor load and reference constants (all retrieved, with locators)
# --------------------------------------------------------------------------
ANCHOR = dict(          # P2 Sec. III "Numerical simulations and baseline load parameters"
    I_peak=20.0,        # MA, peak load current of the baseline
    t_phi=100.0,        # ns, P1 Sec. VIII: "t_phi ~ 100 ns"
    R_out=0.279,        # cm
    R_in=0.2325,        # cm
    rho_liner=1.858,    # g/cm^3, Be
    rho0=2.25e-3,       # g/cm^3, equimolar DT
    Bz0=14.0,           # T
    E_pre=2.1,          # kJ
    h=1.0,              # cm
    A=2.5,              # DT
)
GAMMA_P2 = 2.25                     # P2 Sec. III, "effective" polytropic index
C_CORR = 0.02 / (48.0 / 20.0 - 1)   # P2 Sec. III, correction factor in Eq. (scaling:Rout)
EOS_P1 = dict(p_ref=66.91, rho_ref=14.0, gamma=1.923)  # P1 Sec. VIII, cold Be fit
CIRCUIT_Z = dict(Z0=0.18, L0=9.58, L1=5.0, C=0.1, R_loss_i=80.0, R_loss_f=0.25,
                 phi0=8.0, t_phi=100.0)                 # P1 Sec. VIII (Ohm, nH, nF, MV, ns)
I_STAR_Z = 24.5                     # MA, P1 Sec. VIII


def _fn(mp):
    return (mpmath.sqrt, mpmath.pi) if mp else (math.sqrt, math.pi)


def m_hat(R_out, R_in, rho_liner, mp=False):
    """Liner mass per unit length, g/cm. P1 Eq. (liner:m)."""
    _, pi = _fn(mp)
    return pi * rho_liner * (R_out**2 - R_in**2)


def r_in_from_mass(R_out, mhat, rho_liner, mp=False):
    """P1 Eq. (scaling:Rin)."""
    sqrt, pi = _fn(mp)
    return sqrt(R_out**2 - mhat / (pi * rho_liner))


def t_preheat_keV(E_pre, rho0, R_in, h, A, mp=False):
    """Characteristic preheat temperature, keV.
    P1 Eqs. (liner:p_preheat) and (energy:T_preheat):
      p_pre = (2/3) E / (pi R_in^2 h),  k T_pre = p_pre / (2 rho0 / m_i)."""
    _, pi = _fn(mp)
    p_pre = (2.0 / 3.0 if not mp else mpmath.mpf(2) / 3) * (E_pre * 1e3) / (pi * (R_in * 1e-2)**2 * (h * 1e-2))  # Pa
    n = (rho0 * 1e3) / (A * M_P)                                                # m^-3
    return p_pre / (2 * n) / KEV_J


def p_preheat_Mbar(E_pre, R_in, h):
    return (2.0 / 3.0) * (E_pre * 1e3) / (math.pi * (R_in * 1e-2)**2 * (h * 1e-2)) / 1e11


# --------------------------------------------------------------------------
# Dimensionless parameters, straight from their definitions
# --------------------------------------------------------------------------
def Pi(I_star, t_phi, mhat, R_out):
    """P1 Eq. (liner:Pi)."""
    return 1e-8 * I_star**2 * t_phi**2 / (mhat * R_out**2)


def Phi(E_pre, t_phi, mhat, h, R_out):
    """P1 Eq. (liner:Phi)."""
    return (4.0 / 3.0) * 1e-8 * E_pre * t_phi**2 / (mhat * h * R_out**2)


def Lambda(p_ref, rho_ref, t_phi, R_out):
    """P1 Eq. (liner:Lambda)."""
    return 1e-6 * p_ref * t_phi**2 / (rho_ref * R_out**2)


def Sigma(Bz0, R_in, t_phi, mhat, R_out):
    """P1 Eq. (liner:Sigma)."""
    return 2.5e-11 * Bz0**2 * R_in**2 * t_phi**2 / (mhat * R_out**2)


def Psi(R_out, rho_ref, I_star, mhat, p_ref, gamma, mp=False):
    """P1 Eq. (dim:Psi). (P2 Eq. (scaling:Psi) prints an extra factor 1/2 inside
    the bracket; the P1 form is the one that reproduces P1 Table I.)"""
    _, pi = _fn(mp)
    return (2 * pi * R_out**(2 - 2 / gamma) * rho_ref * I_star**(2 / gamma)
            / ((400 * pi)**(1 / gamma) * mhat * p_ref**(1 / gamma)))


def Ups_rad(rho, T, t, A):
    """P1 Eq. (energy:Upsilon_rad)."""
    return 0.67 * rho * t / (A * T**0.5)


def Ups_c(T, t, B, R_in):
    """P1 Eq. (energy:Upsilon_c) (Bohm-like conduction model)."""
    return 0.04 * T * t / (B * R_in**2)


def Ups_end(T, t, A, h):
    """P1 Eq. (energy:Upsilon_end)."""
    return 0.05 * T**0.5 * t / (A**0.5 * h)


def Ups_alpha(rho, T, t):
    """P1 Eq. (energy:Upsilon_alpha)."""
    return 0.002 * rho * T**2.77 * t


def x_e(A, T, B, rho, lnL=7.0):
    """Electron Hall parameter. P1 Eq. (energy:xe)."""
    return 3.20e-3 * A * T**1.5 * B / (lnL * rho)


def R_over_ell_alpha(rho, R, T, lnL=7.0):
    """P1 Eq. (basic:a)."""
    return 9.34 * lnL * rho * R / T**1.5


def R_over_gyro_alpha(B, R):
    """P1 Eq. (basic:b)."""
    return B * R / 26.5


def x_alpha(a, b):
    """P1 Eq. (basic:x_alpha); a = R/ell_alpha, b = R/gyroradius."""
    return (8.0 / 3.0) * (a + b**2 / math.sqrt(9 * b**2 + 1000))


def eta_alpha(x):
    """P1 Eq. (basic:eta_alpha)."""
    return (x + x**2) / (1 + 13 * x / 9 + x**2)


def circuit_c(Z0, L0, L1, C, R_loss_i, R_loss_f, t_phi, h):
    """P1 Eqs. (electrical:c1)-(c6)."""
    L = L0 + L1
    return dict(c1=L0 / L, c2=Z0 * t_phi / L, c3=math.sqrt(L) * math.sqrt(C) / t_phi,
                c4=R_loss_i * t_phi / L, c5=R_loss_f * t_phi / L, c6=2 * h / L)


def I_star(phi0, Z0, L0, L1, t_phi):
    """P1 Eq. (electrical:Istar), MA."""
    return phi0 / (Z0 + (L0 + L1) / t_phi)


# DT reactivity. Three functions, kept apart on purpose:
#   sigv_DT             the form of P1 Eq. (basic:reactivity) with the coefficients of its
#                       cited source (Atzeni & Meyer-ter-Vehn); used by audit.py
#   sigv_DT_as_printed  the same form with the coefficients exactly as printed in P1
#   sigv_DT_bosch_hale  the original Bosch-Hale parametrisation, an independent form
# P1 prints C3 = 65.189e-3 and C4 = 4.6054e-3. Two reproductions of the Atzeni table give
# C3 = 75.189e-3 and C4 = 4.6064e-3 (McBride & Slutz, arXiv:1502.05469, Table III; NeSST,
# spectral_model.py, "Atzeni & Meyer ter Vehn page 19"), which are the Bosch-Hale values
# 7.51886e-2 and 4.60643e-3. With them this form matches Bosch-Hale to 5e-5 over 0.2-20 keV;
# with the printed ones it is up to 2.4% high (near 10 keV). See diagnostics.py, G6.
_ATZENI_C = dict(C0=6.6610, C1=643.41e-16, C2=15.136e-3, C3=75.189e-3, C4=4.6064e-3,
                 C5=13.5e-3, C6=-0.10675e-3, C7=0.01366e-3)
_P1_PRINTED_C = dict(_ATZENI_C, C3=65.189e-3, C4=4.6054e-3)


def _sigv_atzeni_form(T, c):
    zeta = 1 - (c["C2"] * T + c["C4"] * T**2 + c["C6"] * T**3) / (1 + c["C3"] * T + c["C5"] * T**2 + c["C7"] * T**3)
    xi = c["C0"] / T**(1.0 / 3.0)
    return c["C1"] * xi**2 / zeta**(5.0 / 6.0) * math.exp(-3 * zeta**(1.0 / 3.0) * xi)


def sigv_DT(T):
    """DT reactivity in cm^3/s, T in keV: P1 Eq. (basic:reactivity), coefficients of its
    cited source (see the note above; C3 and C4 differ from the values printed in P1)."""
    return _sigv_atzeni_form(T, _ATZENI_C)


def sigv_DT_as_printed(T):
    """P1 Eq. (basic:reactivity) with the coefficients exactly as printed under it."""
    return _sigv_atzeni_form(T, _P1_PRINTED_C)


def sigv_DT_bosch_hale(T):
    """Bosch & Hale, Nucl. Fusion 32, 611 (1992), T(d,n)4He, 0.2-100 keV, cm^3/s.
    Formula and coefficients as reproduced, identically, in UWFDM-1268 (Heltemes, Moses,
    Santarius 2005, Eqs. 2-5 and listing), arXiv:2506.06672 App. E and PlasmaPy
    (rxty_pade_polynomial_coefficients.json); the 1992 paper itself was not opened."""
    BG, mrc2 = 34.3827, 1124656.0
    C1, C2, C3, C4, C5, C6, C7 = 1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35e-2, -1.0675e-4, 1.366e-5
    th = T / (1 - T * (C2 + T * (C4 + T * C6)) / (1 + T * (C3 + T * (C5 + T * C7))))
    xi = (BG**2 / (4 * th))**(1.0 / 3.0)
    return C1 * th * math.sqrt(xi / (mrc2 * T**3)) * math.exp(-3 * xi)


# --------------------------------------------------------------------------
# Closed-form similarity prescriptions (the published route)
# --------------------------------------------------------------------------
def prescribe(I_ratio, t_ratio=1.0, anchor=ANCHOR, gamma=GAMMA_P2, C=C_CORR, mp=False,
              rho_exp=None):
    """Scaled load from the anchor. P1 Eqs. (scaling:Rout)-(scaling:Epreheat),
    with P2's correction factor [1 + C (I'/I - 1)] on R_out (P2 Eq. (scaling:Rout)).
    I_ratio = I'/I, t_ratio = t_phi'/t_phi.  rho_exp overrides the 2/3 exponent
    of the density rule (used only by the negative control)."""
    one = mpmath.mpf(1) if mp else 1.0
    a = dict(anchor)
    g = gamma * one
    two_thirds = (2 * one / 3) if rho_exp is None else rho_exp
    mh0 = m_hat(a["R_out"], a["R_in"], a["rho_liner"], mp)
    denom = 2 - 1 / g
    R_out = a["R_out"] * (I_ratio**(1 - 1 / g) * t_ratio)**(1 / denom) * (1 + C * (I_ratio - 1))
    mh = mh0 * (I_ratio**2 * t_ratio**(2 - 2 / g))**(1 / denom)
    R_in = r_in_from_mass(R_out, mh, a["rho_liner"], mp)
    rin = R_in / a["R_in"]
    Ehat = (a["E_pre"] / a["h"]) * I_ratio**2
    rho0 = a["rho0"] * I_ratio**two_thirds * rin**(-two_thirds) * t_ratio**(-2 * one / 3)
    Bz0 = a["Bz0"] * I_ratio**(4 * one / 3) * rin**(-10 * one / 3) * t_ratio**(5 * one / 3)
    h = a["h"] * I_ratio**(2 * one / 3) * rin**(-2 * one / 3) * t_ratio**(4 * one / 3)
    return dict(I_peak=a["I_peak"] * I_ratio, t_phi=a["t_phi"] * t_ratio, R_out=R_out, R_in=R_in,
                rho_liner=a["rho_liner"], m_hat=mh, rho0=rho0, Bz0=Bz0, h=h, E_pre=Ehat * h,
                A=a["A"])


def invariants(load, I_star_val, eos=None, gamma=GAMMA_P2, mp=False):
    """The six load invariants the prescriptions are built to conserve,
    evaluated from their definitions (independent of prescribe())."""
    eos = eos or EOS_P1
    mh = m_hat(load["R_out"], load["R_in"], load["rho_liner"], mp)
    T = t_preheat_keV(load["E_pre"], load["rho0"], load["R_in"], load["h"], load["A"], mp)
    t = load["t_phi"]
    return dict(
        Pi=Pi(I_star_val, t, mh, load["R_out"]),
        Psi=Psi(load["R_out"], eos["rho_ref"], I_star_val, mh, eos["p_ref"], gamma, mp),
        Phi=Phi(load["E_pre"], t, mh, load["h"], load["R_out"]),
        Ups_rad=Ups_rad(load["rho0"], T, t, load["A"]),
        Ups_c=Ups_c(T, t, load["Bz0"], load["R_in"]),
        Ups_end=Ups_end(T, t, load["A"], load["h"]),
    )


def solve_from_definitions(I_ratio, t_ratio=1.0, anchor=ANCHOR, gamma=GAMMA_P2, steps=40):
    """Independent route: find the scaled load by numerically solving
    'the six invariants equal their anchor values' with mpmath, using only the
    definitions above. No closed-form prescription is used, not even as a
    starting guess: the solver walks from the anchor by continuation."""
    mpf = mpmath.mpf
    a = {k: mpf(v) for k, v in anchor.items()}
    Istar0 = mpf(I_STAR_Z)
    target = invariants(a, Istar0, gamma=mpf(gamma), mp=True)
    keys = ["Pi", "Psi", "Phi", "Ups_rad", "Ups_c", "Ups_end"]
    mh0 = m_hat(a["R_out"], a["R_in"], a["rho_liner"], True)
    x = [mpmath.log(v) for v in (a["R_out"], mh0, a["E_pre"], a["rho0"], a["Bz0"], a["h"])]

    def load_from(xs, Ir, tr):
        R_out, mh, E_pre, rho0, Bz0, h = [mpmath.exp(v) for v in xs]
        return dict(I_peak=a["I_peak"] * Ir, t_phi=a["t_phi"] * tr, R_out=R_out,
                    R_in=r_in_from_mass(R_out, mh, a["rho_liner"], True),
                    rho_liner=a["rho_liner"], rho0=rho0, Bz0=Bz0, h=h, E_pre=E_pre, A=a["A"])

    for s in range(1, steps + 1):
        Ir = mpmath.exp(mpmath.log(mpf(I_ratio)) * s / steps)
        tr = mpmath.exp(mpmath.log(mpf(t_ratio)) * s / steps)

        def F(*xs):
            inv = invariants(load_from(xs, Ir, tr), Istar0 * Ir, gamma=mpf(gamma), mp=True)
            return [mpmath.log(inv[k] / target[k]) for k in keys]

        sol = mpmath.findroot(F, x, tol=mpf(10)**(-(mpmath.mp.dps - 5)), maxsteps=200)
        x = [sol[i] for i in range(6)]
    out = load_from(x, mpf(I_ratio), mpf(t_ratio))
    out["m_hat"] = mpmath.exp(x[1])
    return out
