"""Tests of diffimplode/objectives.py: the extra metrics leave the solver's own output
unchanged, the hydro-equivalent scaling is exact for ideal hydrodynamics, and the new
objectives' gradients agree with finite differences."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import diffimplode.implosion as I
import diffimplode.objectives as O

TH = jnp.asarray(-1.0 * np.abs(np.linspace(-1, 1, 500)))     # the campaign's initial ramp


def test_extended_metrics_equal_library_metrics():
    cfg = I.Config(t_stop=1.9e-9, n_t=30000)
    a = jax.jit(lambda t: I.metrics(cfg, I.bounded_pulse(t)))(TH)
    b = jax.jit(lambda t: O.metrics_ext(cfg, O.scaled_pulse(t)))(TH)
    for k in a:
        assert float(a[k]) == float(b[k]), k
    assert float(b["CR"]) > 1 and float(b["v_imp"]) > 0 and float(b["E_gas"]) > 0
    assert float(b["rhoR_max"]) >= float(b["rhoR"])


def test_scaling_is_exact_for_ideal_hydrodynamics():
    """Known answer: without conduction, equilibration and bremsstrahlung, a target and pulse
    scaled by s give the same CR and velocity, with rhoR * s, E_gas * s^3, yield * s^4
    (measured agreement: 1e-10). Negative controls: with the beam radius or the power offset
    left unscaled the comparison fails (the offset alone moves the yield by 1.4%)."""
    s = 0.5
    cfg = I.Config(t_stop=1.9e-9, n_t=30000, cond_e=False, cond_i=False, equil=False, brems=False)
    a = jax.jit(lambda t: O.metrics_ext(cfg, O.scaled_pulse(t)))(TH)
    cs = O.scaled_config(cfg, s)
    b = jax.jit(lambda t: O.metrics_ext(cs, O.scaled_pulse(t, s)))(TH)
    expo = dict(CR=0, v_imp=0, rhoR_max=1, rhoR=1, E_gas=3, Y=4, t_burn=1)
    for k, p in expo.items():
        assert float(b[k]) == pytest.approx(float(a[k]) * s**p, rel=1e-8), k
    c = jax.jit(lambda t: O.metrics_ext(cs.with_(r_beam=cfg.r_beam), O.scaled_pulse(t, s)))(TH)
    assert abs(float(c["v_imp"]) / float(a["v_imp"]) - 1) > 1e-2
    c = jax.jit(lambda t: O.metrics_ext(cs.with_(p_floor=cfg.p_floor), O.scaled_pulse(t, s)))(TH)
    assert abs(float(c["Y"]) / (float(a["Y"]) * s**4) - 1) > 1e-3


@pytest.mark.parametrize("key", ["E_gas", "rhoR_max", "CR"])
def test_new_metric_gradients_match_fd_along_gradient(key):
    """Same check as test_exact_adjoint_matches_fd_along_gradient_with_conduction, for the
    metrics that are extremes over time. The ramp pulse stagnates at 1.37 ns, so with
    t_stop = 1.9 ns each extreme is reached inside the run."""
    cfg = I.Config(t_stop=1.9e-9, n_t=32000, freeze=(), adaptive=False, flux_lim_e=1e6, flux_lim_i=1e6)
    J = lambda t: jnp.log(O.metrics_ext(cfg, O.scaled_pulse(t))[key])
    f, g = jax.jit(J), jax.jit(jax.grad(J))(TH)
    gn = float(jnp.linalg.norm(g))
    d = g / gn
    for s in [1e-2, 3e-3]:
        fd = (float(f(TH + s * d)) - float(f(TH - s * d))) / (2 * s)
        assert gn == pytest.approx(fd, rel=1e-2)
