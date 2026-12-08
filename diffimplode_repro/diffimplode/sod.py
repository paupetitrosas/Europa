"""Sod shock tube inverse design (paper Sec. III, Eqs. 2-9).

Planar staggered-grid Lagrangian hydrodynamics (von Neumann-Richtmyer) with an
ideal-gas EOS, written in JAX so the final state can be differentiated with
respect to the initial conditions.

Choices the paper leaves open, and what is used here (see README):
  * gamma = 5/3. Read off Fig. 3: the post-rarefaction plateau (rho ~ 0.475) and
    the post-shock plateau (rho ~ 0.225) match Sod with gamma = 5/3, not 1.4.
  * Domain [0, 1], diaphragm at 0.5, t_end = 0.2, rho0 = P0 = 1 (scaled units).
  * 450 equal-mass zones for the true initial condition, so the jump sits at
    cell 400 (matches the bottom-left panel of Fig. 3). The initial node
    positions are fixed; trainable density sets the zone mass m_i = rho_i dx_i.
  * The reference is the exact solution sampled at each zone's final centre.
  * Viscosity q = rho (C2 s^2 - C1 c s), s = min(0, du) or its smoothed form (Eq. 2).
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from .scan import checkpointed_scan

GAMMA = 5.0 / 3.0
RHO_L, P_L, U_L = 1.0, 1.0, 0.0
RHO_R, P_R, U_R = 0.125, 0.1, 0.0
X0, T_END = 0.5, 0.2
N_ZONES = 450
RHO0 = 1.0
P0 = 1.0


# ---------------------------------------------------------------- exact solution
def star_state(g=GAMMA):
    """Exact Riemann star state (Toro ch. 4) for the Sod data."""
    cL, cR = np.sqrt(g * P_L / RHO_L), np.sqrt(g * P_R / RHO_R)

    def fK(p, rho, pK, c):
        if p > pK:
            A, B = 2.0 / ((g + 1) * rho), (g - 1) / (g + 1) * pK
            return (p - pK) * np.sqrt(A / (p + B))
        return 2 * c / (g - 1) * ((p / pK) ** ((g - 1) / (2 * g)) - 1)

    F = lambda p: fK(p, RHO_L, P_L, cL) + fK(p, RHO_R, P_R, cR) + (U_R - U_L)
    ps = brentq(F, 1e-8, 10.0, xtol=1e-15, rtol=1e-15)
    us = 0.5 * (U_L + U_R) + 0.5 * (fK(ps, RHO_R, P_R, cR) - fK(ps, RHO_L, P_L, cL))
    rhoL_s = RHO_L * (ps / P_L) ** (1 / g)
    r = ps / P_R
    gm = (g - 1) / (g + 1)
    rhoR_s = RHO_R * (r + gm) / (gm * r + 1)
    cL_s = cL * (ps / P_L) ** ((g - 1) / (2 * g))
    S_head, S_tail = U_L - cL, us - cL_s
    S_shock = U_R + cR * np.sqrt((g + 1) / (2 * g) * r + (g - 1) / (2 * g))
    return dict(p=ps, u=us, rhoL=rhoL_s, rhoR=rhoR_s, cL=cL, S_head=S_head,
                S_tail=S_tail, S_shock=S_shock)


_STAR = star_state()


def exact_sod(x, t=T_END, g=GAMMA, st=_STAR):
    """Exact (rho, u, p) at positions x, differentiable in x (jnp)."""
    xi = (x - X0) / t
    # rarefaction fan, evaluated on a clipped xi so unused branches stay finite
    xf = jnp.clip(xi, st["S_head"], st["S_tail"])
    base = 2 / (g + 1) + (g - 1) / ((g + 1) * st["cL"]) * (U_L - xf)
    rho_f = RHO_L * base ** (2 / (g - 1))
    u_f = 2 / (g + 1) * (st["cL"] + (g - 1) / 2 * U_L + xf)
    p_f = P_L * base ** (2 * g / (g - 1))
    rho = jnp.where(xi < st["S_head"], RHO_L,
          jnp.where(xi < st["S_tail"], rho_f,
          jnp.where(xi < st["u"], st["rhoL"],
          jnp.where(xi < st["S_shock"], st["rhoR"], RHO_R))))
    u = jnp.where(xi < st["S_head"], U_L,
        jnp.where(xi < st["S_tail"], u_f,
        jnp.where(xi < st["S_shock"], st["u"], U_R)))
    p = jnp.where(xi < st["S_head"], P_L,
        jnp.where(xi < st["S_tail"], p_f,
        jnp.where(xi < st["S_shock"], st["p"], P_R)))
    return rho, u, p


# ---------------------------------------------------------------- grid, params
def initial_nodes(n=N_ZONES):
    """Node positions of equal-mass zones for the true Sod initial condition."""
    mL, mR = RHO_L * X0, RHO_R * (1 - X0)
    nL = int(round(n * mL / (mL + mR)))
    return np.concatenate([np.linspace(0, X0, nL + 1), np.linspace(X0, 1, n - nL + 1)[1:]])


X_NODES = initial_nodes()
DX0 = np.diff(X_NODES)
XC0 = 0.5 * (X_NODES[1:] + X_NODES[:-1])


def f_bound(theta):
    """Eq. 8: maps R -> (0.01, 2.0)."""
    return 0.01 + 1.99 / (1 + jnp.exp(-theta))


def f_bound_inv(f):
    y = (np.asarray(f) - 0.01) / 1.99
    return np.log(y / (1 - y))


def true_theta():
    rho = np.where(XC0 < X0, RHO_L, RHO_R) / RHO0
    p = np.where(XC0 < X0, P_L, P_R) / P0
    return np.concatenate([f_bound_inv(rho), f_bound_inv(p)])


def split(theta):
    return theta[:N_ZONES], theta[N_ZONES:]


# ---------------------------------------------------------------- solver
def smin0(du, smooth, eps=1e-20):
    """min(0, du), or its smooth replacement 1/2 (du - sqrt(du^2 + eps)) (Eq. 2)."""
    if smooth:
        return 0.5 * (du - jnp.sqrt(du * du + eps))
    return jnp.minimum(0.0, du)


def simulate(theta, dt, C1=0.2, C2=1.0, smooth=True, eps=1e-20, t_end=T_END,
             block=1000, return_history=False, n_hist=0):
    """Advance the trainable initial state to t_end with fixed step dt.

    Returns final node positions x, zone density rho and pressure P.
    The number of steps is ceil(t_end/dt) with dt shrunk to land on t_end.
    """
    n_steps = int(np.ceil(t_end / dt - 1e-9))
    dt = t_end / n_steps
    th_r, th_p = split(theta)
    rho0 = RHO0 * f_bound(th_r)
    p0 = P0 * f_bound(th_p)
    m = rho0 * DX0
    mnode = 0.5 * (m[1:] + m[:-1])
    e0 = p0 / ((GAMMA - 1) * rho0)
    x = jnp.asarray(X_NODES)
    u = jnp.zeros_like(x)
    q = jnp.zeros_like(e0)

    def step(carry, k):
        x, u, e, q = carry
        rho = m / (x[1:] - x[:-1])
        P = (GAMMA - 1) * rho * e
        Pt = P + q
        acc = -(Pt[1:] - Pt[:-1]) / mnode
        u_new = u.at[1:-1].add(dt * acc)           # reflecting walls: u = 0 at ends
        x_new = x + dt * u_new
        rho_new = m / (x_new[1:] - x_new[:-1])
        s = smin0(u_new[1:] - u_new[:-1], smooth, eps)
        c = jnp.sqrt(GAMMA * P / rho)
        q_new = 0.5 * (rho + rho_new) * (C2 * s * s - C1 * c * s)
        dV = 1 / rho_new - 1 / rho
        # time-centred pressure work, closed form for the ideal gas
        e_new = (e - (0.5 * P + q_new) * dV) / (1 + 0.5 * (GAMMA - 1) * rho_new * dV)
        return (x_new, u_new, e_new, q_new)

    x, u, e, q = checkpointed_scan(step, (x, u, e0, q), n_steps, block)
    rho = m / (x[1:] - x[:-1])
    P = (GAMMA - 1) * rho * e
    return x, rho, P


def mse_term(theta, dt, **kw):
    """Eq. 4: zone-averaged squared distance to the exact solution at t_end."""
    x, rho, P = simulate(theta, dt, **kw)
    xc = 0.5 * (x[1:] + x[:-1])
    rho_ref, _, p_ref = exact_sod(xc)
    return jnp.mean((rho - rho_ref) ** 2 / RHO0**2 + (P - p_ref) ** 2 / P0**2)


def reg_term(theta, lam):
    """Eq. 5: smoothness penalty on the physical initial state."""
    th_r, th_p = split(theta)
    rho0, p0 = RHO0 * f_bound(th_r), P0 * f_bound(th_p)
    return lam / N_ZONES * (jnp.sum(jnp.diff(rho0) ** 2) + jnp.sum(jnp.diff(p0) ** 2))


def loss(theta, dt, lam=0.0, **kw):
    """Eq. 3."""
    return mse_term(theta, dt, **kw) + reg_term(theta, lam)


def cfl_dt(theta=None):
    """Courant-1 estimate min(dx / c) on the initial state (used only as a guess)."""
    theta = true_theta() if theta is None else theta
    th_r, th_p = split(theta)
    rho, p = RHO0 * np.asarray(f_bound(th_r)), P0 * np.asarray(f_bound(th_p))
    return float(np.min(DX0 / np.sqrt(GAMMA * p / rho)))
