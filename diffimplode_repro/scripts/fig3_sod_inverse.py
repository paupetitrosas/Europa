"""Fig. 3: Sod shock tube inverse design by plain gradient descent (Eq. 9).

All 900 trainable parameters start at 0 (uniform rho = P = 1.005). Each epoch
runs the forward solver to t = 0.2 at dt = 0.1 dt_stable, back-propagates, and
takes theta <- theta - alpha dL/dtheta.

Hyperparameter schedules (not given in the paper; chosen here):
  alpha = 30 (constant)
  viscosity multiplier c_n = 1 + 3 exp(-n/1000)  -> C1 = 0.5 c_n, C2 = 2 c_n
  lambda_n = 1e-2 exp(-n/1000)
Both decay to their final values (C1 = 0.5, C2 = 2, lambda -> 0), which are the
settings used for the true-IC comparison line.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np

import diffimplode.sod as S

N_EPOCHS = int(os.environ.get("N_EPOCHS", 10000))
ALPHA = 30.0
DT = 0.1 * S.cfl_dt()
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "fig3.npz")

c_sched = lambda n: 1 + 3 * np.exp(-n / 1000)
lam_sched = lambda n: 1e-2 * np.exp(-n / 1000)

vg = jax.jit(jax.value_and_grad(
    lambda t, c, lam: S.loss(t, DT, lam=lam, C1=0.5 * c, C2=2.0 * c)))
mse_final = jax.jit(lambda t: S.mse_term(t, DT, C1=0.5, C2=2.0))

theta = jnp.zeros(2 * S.N_ZONES)
losses, mses, snaps, snap_epochs = [], [], [], []
best = (np.inf, None, -1)
t0 = time.time()
for n in range(N_EPOCHS):
    L, g = vg(theta, c_sched(n), lam_sched(n))
    L = float(L)
    losses.append(L)
    if L < best[0]:
        best = (L, np.asarray(theta), n)
    if n % 50 == 0:
        snaps.append(np.asarray(theta))
        snap_epochs.append(n)
    if n % 500 == 0:
        print(f"[{time.time()-t0:6.1f}s] epoch {n} loss {L:.4e}", flush=True)
    theta = theta - ALPHA * g

th_true = S.true_theta()
mse_true = float(mse_final(jnp.asarray(th_true)))
mse_best = float(mse_final(jnp.asarray(best[1])))
print(f"true-IC MSE {mse_true:.4e}; lowest-loss epoch {best[2]} loss {best[0]:.4e} MSE {mse_best:.4e}")


def final_state(th):
    x, rho, P = S.simulate(jnp.asarray(th), DT, C1=0.5, C2=2.0)
    xc = 0.5 * (x[1:] + x[:-1])
    rr, _, pr = S.exact_sod(xc)
    return [np.asarray(a) for a in (xc, rho, P, rr, pr)]


fb, ft = final_state(best[1]), final_state(th_true)
np.savez(OUT, losses=np.array(losses), snaps=np.array(snaps), snap_epochs=np.array(snap_epochs),
         theta_best=best[1], best_epoch=best[2], theta_true=th_true, mse_true=mse_true,
         mse_best=mse_best, best_xc=fb[0], best_rho=fb[1], best_P=fb[2], best_rho_ref=fb[3],
         true_xc=ft[0], true_rho=ft[1], true_P=ft[2], true_rho_ref=ft[3], alpha=ALPHA, dt=DT)
print("saved", os.path.relpath(OUT, os.path.join(os.path.dirname(__file__), "..")))
