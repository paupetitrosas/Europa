"""Bounded interpolated pulse design for one Sobol-sampled target (paper Sec. IV.1, Figs. 4-5).

Objective (Eq. 10): O(theta) = -chi_no_alpha + lambda * sum (second differences of theta)^2,
500 trainable theta in [-5, 5], pulse from Eqs. 12-15 (25 TW peak, 25 kJ fixed),
optimised with L-BFGS-B. Hyperparameters follow a piecewise-constant schedule; each
stage runs L-BFGS-B until it converges or exhausts its evaluation budget (the paper
updates the schedule at convergence; the stage values are not given, these are ours):

  stage  T0 [eV]  lambda  zones (gas, ice)  max evaluations
    1     1.0     1e-2       (20, 40)            250
    2     1.0     1e-3       (43, 77)            200
    3     0.1     1e-3       (43, 77)            250
    4     0.1     1e-4       (43, 77)            200

t_stop is set at the start of each stage to (burn-weighted time + 0.45 ns) of the
current design, and the stage restarts with a new t_stop if the burn drifts within
0.2 ns of it. N_t (max steps) is sized from the steps the current design needs.

Every function evaluation ("epoch") is appended to <outdir>/target_XX.jsonl (default
results/campaign_v3: corrected conductivities; v2 and v1 kept for the record).

Usage: python scripts/campaign_bounded.py INDEX [--n_targets 16] [--max_evals N] [--outdir DIR]
       python scripts/campaign_bounded.py 0 --target 400 9.02 --outdir DIR   (explicit target)
A restarted run appends to an existing target_XX.jsonl: move the old one aside first.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

import diffimplode.implosion as I

ap = argparse.ArgumentParser()
ap.add_argument("index", type=int)
ap.add_argument("--n_targets", type=int, default=16)
ap.add_argument("--max_evals", type=int, default=None, help="pilot: cap total evaluations")
ap.add_argument("--init", default="ramp", choices=["ramp", "reference"],
                help="ramp: the paper's initial pulse; reference: the paper's fitted best pulse "
                     "(Eqs. 18-19) converted to theta (diagnostic only, not the paper's protocol)")
ap.add_argument("--first_stage", type=int, default=1, help="skip earlier stages (diagnostic)")
ap.add_argument("--paper_target", action="store_true", help="use R = 400 um, M = 9.02 ug, the Fig. 5 target (index ignored)")
ap.add_argument("--target", type=float, nargs=2, metavar=("R_UM", "M_UG"), default=None,
                help="explicit target: outer radius (um) and ice mass (ug); index only names the output")
ap.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "..", "results", "campaign_v3"))
args = ap.parse_args()

STAGES = [dict(T0=1.0, lam=1e-2, n_gas=20, n_ice=40, maxfun=250),
          dict(T0=1.0, lam=1e-3, n_gas=43, n_ice=77, maxfun=200),
          dict(T0=0.1, lam=1e-3, n_gas=43, n_ice=77, maxfun=250),
          dict(T0=0.1, lam=1e-4, n_gas=43, n_ice=77, maxfun=200)]
N_THETA = 500


def sobol_targets(n, seed=2606):
    u = qmc.Sobol(d=2, scramble=True, seed=seed).random(n)
    R = 250e-4 + u[:, 0] * 300e-4            # cm
    M = 5e-6 + u[:, 1] * 15e-6               # g
    return R, M


R_all, M_all = sobol_targets(args.n_targets)
R_out, M_ice = float(R_all[args.index]), float(M_all[args.index])
if args.paper_target:
    R_out, M_ice = 400e-4, 9.02e-6
if args.target:
    R_out, M_ice = args.target[0] * 1e-4, args.target[1] * 1e-6
os.makedirs(args.outdir, exist_ok=True)
log_path = os.path.join(args.outdir, f"target_{args.index:02d}.jsonl")
theta_path = os.path.join(args.outdir, f"target_{args.index:02d}_theta.npz")
print(f"target {args.index}: R_out = {R_out*1e4:.1f} um, M_ice = {M_ice*1e6:.2f} ug", flush=True)

theta = -1.0 * np.abs(np.linspace(-1, 1, N_THETA))     # ramp to 12.5 TW and back, in theta
if args.init == "reference":
    from diffimplode.reference import gopalaswamy_pulse
    _, t_end = gopalaswamy_pulse(0.0)
    tau = np.linspace(0, 1, N_THETA + 1)[:-1]
    P_ref, _ = gopalaswamy_pulse(tau * t_end)
    theta = np.clip(np.arctanh(np.clip(2 * P_ref / I.P_PEAK - 1, -1 + 1e-12, 1 - 1e-12)), -5, 5)
best = dict(chi=-1.0)
n_eval = 0
t_start = time.time()


class Restart(Exception):
    pass


def make_fns(cfg, lam):
    def obj(th):
        met = I.metrics(cfg, I.bounded_pulse(th))
        return -met["chi"] + I.smoothness_reg(th, lam), met
    vg = jax.jit(jax.value_and_grad(obj, has_aux=True))
    fwd = jax.jit(lambda th: I.metrics(cfg, I.bounded_pulse(th)))
    return vg, fwd


def plan_stage(st, th):
    """Pick t_stop and n_t for the current design."""
    base = I.Config(R_out=R_out, M_ice=M_ice, T0=st["T0"], n_gas=st["n_gas"], n_ice=st["n_ice"])
    pulse_end = float(I.bounded_pulse_knots(jnp.asarray(th))[0][-1]) * 1e-9
    probe = base.with_(t_stop=pulse_end + 1.5e-9, n_t=60000)
    m = jax.jit(lambda t: I.metrics(probe, I.bounded_pulse(t)))(jnp.asarray(th))
    t_stop = float(m["t_burn"]) + 0.45e-9
    probe = base.with_(t_stop=t_stop, n_t=60000)
    m = jax.jit(lambda t: I.metrics(probe, I.bounded_pulse(t)))(jnp.asarray(th))
    n_t = int(min(60000, max(8000, 2.5 * float(m["n_used"]))))
    return base.with_(t_stop=t_stop, n_t=n_t)


for si, st in enumerate(STAGES):
    if si + 1 < args.first_stage:
        continue
    budget = st["maxfun"]
    while budget > 0:
        cfg = plan_stage(st, theta)
        vg, _ = make_fns(cfg, st["lam"])
        print(f"[{time.time()-t_start:7.0f}s] stage {si+1}: t_stop {cfg.t_stop*1e9:.2f} ns, n_t {cfg.n_t}, "
              f"budget {budget}", flush=True)
        state = dict(used=0)
        stage_best = dict(obj=np.inf, theta=None)

        def fun(th):
            global n_eval, best
            (o, met), g = vg(jnp.asarray(th))
            o, g = float(o), np.asarray(g, dtype=np.float64)
            met = {k: float(v) for k, v in met.items()}
            n_eval += 1
            state["used"] += 1
            rec = dict(epoch=n_eval, stage=si + 1, obj=o, grad_norm=float(np.linalg.norm(g)),
                       t_stop=cfg.t_stop, n_t=cfg.n_t, wall=time.time() - t_start, **met)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            ok = np.isfinite(o) and np.all(np.isfinite(g)) and met["t_end"] >= cfg.t_stop * (1 - 1e-9)
            if ok and met["chi"] > best["chi"]:
                best = dict(chi=met["chi"], theta=np.array(th), epoch=n_eval, stage=si + 1,
                            t_stop=cfg.t_stop, T0=cfg.T0)
                np.savez(theta_path, best_theta=best["theta"], best_chi=best["chi"],
                         best_epoch=best["epoch"], R_out=R_out, M_ice=M_ice, t_stop=cfg.t_stop,
                         T0=cfg.T0, n_gas=cfg.n_gas, n_ice=cfg.n_ice)
            if ok and o < stage_best["obj"]:
                stage_best.update(obj=o, theta=np.array(th))
            if not ok:          # diverged or ran out of steps: steer the line search away
                return 1.0, np.zeros_like(g)
            if args.max_evals and n_eval >= args.max_evals:
                raise StopIteration
            if met["t_burn"] > cfg.t_stop - 0.2e-9 and state["used"] > 5:
                raise Restart
            return o, g

        try:
            # L-BFGS-B often stops on a failed or stalled line search (the forward map is
            # rough at the 1e-6 level and dt is held constant in the adjoint; with the
            # pre-fix frozen-coefficient adjoint this was more frequent). Restart it (fresh curvature memory) from the best point of the stage
            # until the stage budget is spent or two restarts in a row gain < 0.2% in chi.
            stale = 0
            while state["used"] < budget - 2 and stale < 2:
                used0, chi0 = state["used"], best["chi"]
                res = minimize(fun, theta, jac=True, method="L-BFGS-B", bounds=[(-5, 5)] * N_THETA,
                               options=dict(maxfun=budget - used0, maxiter=budget - used0, maxcor=20))
                theta = np.array(stage_best["theta"]) if stage_best.get("theta") is not None else np.array(res.x)
                print(f"   L-BFGS-B: {res.message} after {state['used'] - used0} evals, best chi {best['chi']:.4f}", flush=True)
                stale = stale + 1 if best["chi"] < chi0 * 1.002 else 0
            budget = 0
        except Restart:
            theta = np.array(best["theta"]) if best.get("stage") == si + 1 else theta
            budget -= state["used"]
            print(f"   restart stage (burn approaching t_stop) after {state['used']} evals", flush=True)
        except StopIteration:
            print("pilot cap reached", flush=True)
            sys.exit(0)
    np.savez(theta_path.replace("_theta", f"_stage{si+1}"), theta=theta)

print(f"done: {n_eval} evaluations, best chi {best['chi']:.4f} at epoch {best.get('epoch')}", flush=True)
