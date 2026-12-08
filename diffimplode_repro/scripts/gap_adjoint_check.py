"""Diagnostic: is the exponential growth of the exact adjoint (docs/deviations.md item 6) a consequence
of the conductivity-units error (scripts/gap_diagnosis.py, H9)?

For one design (the paper's initial ramp or its fitted best pulse) on the Fig. 5 target, this
computes grad(chi) w.r.t. the 500 pulse parameters twice: with nothing frozen (the exact
derivative of the discrete scheme; the library default since the units fix) and with the
freeze ("flux_e_grad",) that was the default before, labelled "default" in the output for
continuity with the earlier result files. It then checks the exact gradient against a
central finite difference along itself.
Output: results/gap_diag/adjoint_kfix<0|1>_<design>_fli<fl_i>_fle<fl_e>.json (any cwd).

Usage: python scripts/gap_adjoint_check.py {0|1 = apply kappa fix} {ramp|reference} [fl_i] [fl_e]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np

import diffimplode.implosion as I
import diffimplode.physics as ph
from diffimplode.reference import gopalaswamy_pulse

kfix, init = int(sys.argv[1]), sys.argv[2]
fl_i = float(sys.argv[3]) if len(sys.argv) > 3 else 0.06
fl_e = float(sys.argv[4]) if len(sys.argv) > 4 else 0.06
# physics.py carries the factor EV since the units fix: kfix = 1 uses it as is, kfix = 0 divides it
# back out to recover the uncorrected model
_scale = 1.0 if kfix else 1.0 / ph.EV
if _scale != 1.0:
    for name in ("kappa_e", "kappa_i"):
        f = getattr(ph, name)
        setattr(ph, name, (lambda f, s: (lambda *a: s * f(*a)))(f, _scale))

N = 500
theta = -1.0 * np.abs(np.linspace(-1, 1, N))
if init == "reference":
    _, t_end = gopalaswamy_pulse(0.0)
    P_ref, _ = gopalaswamy_pulse(np.linspace(0, 1, N + 1)[:-1] * t_end)
    theta = np.clip(np.arctanh(np.clip(2 * P_ref / I.P_PEAK - 1, -1 + 1e-12, 1 - 1e-12)), -5, 5)
theta = jnp.asarray(theta)

base = I.Config(R_out=400e-4, M_ice=9.02e-6, rho_gas=5e-4, n_gas=42, n_ice=78, zoning="equal",
                T0=0.1, flux_lim_i=fl_i, flux_lim_e=fl_e)
probe = base.with_(t_stop=4.5e-9, n_t=120000)
m = jax.jit(lambda t: I.metrics(probe, I.bounded_pulse(t)))(theta)
cfg = base.with_(t_stop=float(m["t_burn"]) + 0.45e-9, n_t=int(2.0 * float(m["n_used"])))
out = dict(kfix=kfix, init=init, fl_i=fl_i, fl_e=fl_e, t_stop=cfg.t_stop, n_t=cfg.n_t)
chi = lambda cf: (lambda t: I.metrics(cf, I.bounded_pulse(t))["chi"])
f = jax.jit(chi(cfg))
out["chi"] = float(f(theta))
g = {}
for label, frz in [("exact", ()), ("default", ("flux_e_grad",))]:
    gg = np.asarray(jax.jit(jax.grad(chi(cfg.with_(freeze=frz))))(theta))
    g[label] = gg
    out[f"norm_{label}"] = float(np.linalg.norm(gg))
    out[f"finite_{label}"] = bool(np.all(np.isfinite(gg)))
for label in ("exact", "default"):
    gg = g[label]
    if out[f"finite_{label}"] and out[f"norm_{label}"] < 1e6:
        d = jnp.asarray(gg / np.linalg.norm(gg))
        out[f"fd_over_norm_{label}"] = {str(s): (float(f(theta + s * d)) - float(f(theta - s * d))) / (2 * s) / out[f"norm_{label}"]
                                         for s in (1e-3, 3e-3, 1e-2)}
if out["finite_exact"] and out["finite_default"]:
    out["cosine_exact_default"] = float(g["exact"] @ g["default"] / (np.linalg.norm(g["exact"]) * np.linalg.norm(g["default"])))
print(json.dumps(out))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "gap_diag")
os.makedirs(OUT, exist_ok=True)
json.dump(out, open(os.path.join(OUT, f"adjoint_kfix{kfix}_{init}_fli{fl_i:g}_fle{fl_e:g}.json"), "w"), indent=1)
