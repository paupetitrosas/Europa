"""Adaptive (Courant) time steps against a fixed time step, for the paper's fitted pulse
(Eqs. 18-19) on the default target, t_stop 2.3 ns.

Usage: python scripts/dt_ratio.py [FACTOR ...]      (default factors: 2 2.5 3 3.5 4 6 8 10)

Runs the adaptive model once, then a fixed-dt run with n_t = FACTOR x the adaptive step
count for each factor, and prints chi, Y and the end time of each. A fixed run that does not
reach t_stop with a finite chi is unstable at that step. Output of the recorded run:
logs/dt_ratio.log.
"""
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax
import jax.numpy as jnp
import numpy as np

import diffimplode.implosion as I
from diffimplode.reference import gopalaswamy_knots

factors = [float(x) for x in sys.argv[1:]] or [2, 2.5, 3, 3.5, 4, 6, 8, 10]
t, P = gopalaswamy_knots(2000)
pulse = (jnp.asarray(t), jnp.asarray(P))
base = I.Config(t_stop=2.3e-9, n_t=60000)
t0 = time.time()
m = {k: float(v) for k, v in jax.jit(lambda p: I.metrics(base, p))(pulse).items()}
print(f"adaptive: steps {m['n_used']:.0f}, chi {m['chi']:.5f}, Y {m['Y']:.4e} ({time.time()-t0:.0f}s)", flush=True)
for f in factors:
    n = int(f * m["n_used"])
    cfg = base.with_(adaptive=False, n_t=n)
    t0 = time.time()
    mm = {k: float(v) for k, v in jax.jit(lambda p: I.metrics(cfg, p))(pulse).items()}
    ok = np.isfinite(mm["chi"]) and mm["t_end"] >= cfg.t_stop * (1 - 1e-9)
    print(f"fixed n_t {n} ({f:g}x adaptive): chi {mm['chi']:.5f}, Y {mm['Y']:.4e}, t_end {mm['t_end']:.3e}, "
          f"rel chi diff {abs(mm['chi']/m['chi']-1) if ok else float('nan'):.2e} ({time.time()-t0:.0f}s)", flush=True)
