"""Reference pulse shapes from the paper (Sec. IV.1, Eqs. 18-19, Fig. 5).

gopalaswamy_pulse: Gopalaswamy et al. rise P0 / (1 - (t/t0)^b2)^b1 from P0 to Ppk at
t_rise (t0 from Eq. 19), then flat at Ppk until the energy E is used. The paper's fit
to its best pulse is b1 = 5.4, b2 = 2.9, t_rise = 1.1 ns with P0 = 0.015, Ppk = 25 TW.
Nuckolls' isentropic drive is the same form with b2 = 1, b1 = 15/8.
fit_gopalaswamy: least-squares fit of (b1, b2, t_rise), and optionally P0, to the rise of a
pulse, in log P.
"""
import numpy as np
from scipy.optimize import least_squares


def rise(t_ns, beta1, beta2, t_rise, P0=0.015, Ppk=25.0):
    """Eqs. 18-19 for t < t_rise, Ppk after."""
    t0 = t_rise * (1 - (Ppk / P0) ** (-1 / beta1)) ** (-1 / beta2)
    t = np.minimum(np.asarray(t_ns, dtype=float), t_rise)
    return np.where(np.asarray(t_ns) < t_rise, P0 / np.abs(1 - (t / t0) ** beta2) ** beta1, Ppk)


def gopalaswamy_pulse(t_ns, beta1=5.4, beta2=2.9, t_rise=1.1, P0=0.015, Ppk=25.0, E=25.0):
    """Full pulse (rise, then flat top until the energy E [kJ] is used). Returns (P, t_end)."""
    tt = np.linspace(0, t_rise, 20001)
    E_rise = np.trapezoid(rise(tt * (1 - 1e-12), beta1, beta2, t_rise, P0, Ppk), tt)
    t_end = t_rise + (E - E_rise) / Ppk
    P = rise(t_ns, beta1, beta2, t_rise, P0, Ppk)
    return np.where(np.asarray(t_ns) < t_end, P, 0.0), t_end


def gopalaswamy_knots(n=4000, **kw):
    """The paper's fitted pulse as (t [s], P [TW]) knots for the solver."""
    _, t_end = gopalaswamy_pulse(0.0, **kw)
    t = np.linspace(0, t_end, n)
    P, _ = gopalaswamy_pulse(t * (1 - 1e-12), **kw)
    return np.append(t, t_end + 1e-6) * 1e-9, np.append(P, 0.0)


def fit_gopalaswamy(t_ns, P, P0=0.015, Ppk=25.0, frac=0.95):
    """Fit (beta1, beta2, t_rise) to the pulse up to its first crossing of frac * Ppk.
    P0 = None also fits the foot power P0 (in log10, between 1e-4 and 1 TW). With P0 fixed at
    the paper's 0.015 TW, a pulse whose foot is much lower drives beta1 to its bound (30)."""
    t_ns, P = np.asarray(t_ns), np.asarray(P)
    j = int(np.argmax(P >= frac * Ppk)) if np.any(P >= frac * Ppk) else int(np.argmax(P))
    tf, Pf = t_ns[:j + 1], np.maximum(P[:j + 1], 1e-6)
    free = P0 is None

    def res(x):
        p0 = 10.0 ** x[3] if free else P0
        return np.log(rise(tf, x[0], x[1], x[2], p0, Ppk)) - np.log(Pf)
    best = None
    lo, hi = [0.3, 0.3, 0.1] + ([-4.0] if free else []), [30, 15, 5] + ([0.0] if free else [])
    for b1 in [2.0, 5.0, 10.0]:
        for b2 in [1.0, 3.0]:
            x0 = [b1, b2, max(t_ns[j], 0.3)] + ([np.log10(max(Pf[0], 1.1e-4))] if free else [])
            r = least_squares(res, x0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
    return dict(beta1=best.x[0], beta2=best.x[1], t_rise=best.x[2],
                P0=10.0 ** best.x[3] if free else P0, rms_log=np.sqrt(2 * best.cost / len(tf)))
