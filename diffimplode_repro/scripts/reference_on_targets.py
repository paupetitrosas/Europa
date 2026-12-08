"""Evaluate the paper's fitted best pulse (Eqs. 18-19) on every campaign target and on
the paper's best target (400 um, 7.76 ug as in the text), at T0 = 0.1 eV and the library's
default zoning. Writes results/reference_pulse_on_targets.json.
The file in results/ was written with the uncorrected model (conductivities
1/EV too large, 43 + 77 matched zones); rerunning now uses the corrected model and the
current defaults (42 + 78 equal-mass zones)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

import diffimplode.implosion as I
from diffimplode.reference import gopalaswamy_knots

ROOT = os.path.join(os.path.dirname(__file__), "..")
u = qmc.Sobol(d=2, scramble=True, seed=2606).random(16)
R = 250e-4 + u[:, 0] * 300e-4
M = 5e-6 + u[:, 1] * 15e-6
t, P = gopalaswamy_knots(2000)
pulse = (jnp.asarray(t), jnp.asarray(P))
out = []
for i in list(range(16)) + [-1]:
    Ri, Mi = (400e-4, 7.76e-6) if i < 0 else (float(R[i]), float(M[i]))
    cfg = I.Config(R_out=Ri, M_ice=Mi, T0=0.1, t_stop=3.2e-9, n_t=60000)
    m = {k: float(v) for k, v in jax.jit(lambda p: I.metrics(cfg, p))(pulse).items()}
    out.append(dict(target=i, R_um=Ri * 1e4, M_ug=Mi * 1e6, **m))
    print(f"{i:3d} R {Ri*1e4:5.0f} M {Mi*1e6:5.2f}  chi {m['chi']:.3f} Y {m['Y']:.2e} "
          f"rhoR {m['rhoR']*1e3:4.0f} t_burn {m['t_burn']*1e9:.2f}", flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "reference_pulse_on_targets.json"), "w"), indent=1)
