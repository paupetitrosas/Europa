"""One neural-network pulse optimisation trajectory (paper Sec. IV.2, Figs. 6-9).

Target fixed as in the paper: 15 ug DT ice, 490 um outer radius, T0 = 1 eV, 3.5 ns.
Loss (Eq. 23): -log chi_no_alpha + lambda (max(0, E - E_max)/E_max)^2, Adam.

Exploration: Adam beta = (0.9, 0.999), cosine decay over 500 iterations, lambda = 0.1, MLP
pretrained on one of four pulse families. The default lr is the paper's 3e-3, used for the
Fig. 6 sweep (results/nn_sweep_jobs.txt); the Fig. 7 runs use --lr 1e-4
(results/nn_fig7_jobs.txt; docs/deviations.md, item 12).
Fine-tuning (Fig. 9): --init_params from an exploration run, lr 1e-4 cosine over 300
iterations, lambda ramped 0.1 -> 10 over 100 iterations (fresh Adam state).

Outputs results/nn/<name>.npz (per-iteration metrics and pulses) and
results/nn/<name>_params_iXXXX.eqx for iterations within 10% of the running best chi.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

import diffimplode.implosion as I
import diffimplode.nn_pulse as NN

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--family", default="picket", choices=list(NN.FAMILIES))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--width", type=int, default=256)
ap.add_argument("--depth", type=int, default=6)
ap.add_argument("--iters", type=int, default=250)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--decay_steps", type=int, default=500)
ap.add_argument("--lam", type=float, default=0.1)
ap.add_argument("--lam_ramp", type=float, nargs=3, default=None, metavar=("LAM0", "LAM1", "N"),
                help="ramp lambda linearly from LAM0 to LAM1 over N iterations")
ap.add_argument("--init_params", default=None, help="fine-tune from saved weights")
ap.add_argument("--stop_chi", type=float, default=None, help="stop once chi exceeds this")
ap.add_argument("--pretrain_steps", type=int, default=3000)
ap.add_argument("--n_t", type=int, default=40000)
ap.add_argument("--save_params", type=int, default=1)
ap.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "..", "results", "nn"))
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
t_start = time.time()

CFG = I.Config(R_out=490e-4, M_ice=15e-6, T0=1.0, t_stop=NN.T_MAX, n_t=args.n_t)

key = jax.random.PRNGKey(args.seed)
model = NN.make_mlp(args.width, args.depth, key)
target = None
if args.init_params:
    model = eqx.tree_deserialise_leaves(args.init_params, model)
    pre_loss = float("nan")
    tgt = args.init_params.replace(".eqx", "_target.npy")
    if os.path.exists(tgt):                 # pretrained weights: keep the target shape for plots
        target = np.load(tgt)
        pre_loss = float(jnp.mean((NN.normalised_pulse(model) - target) ** 2))
else:
    target = NN.FAMILIES[args.family](np.random.default_rng(args.seed))
    model, pre_loss = NN.pretrain(model, target, steps=args.pretrain_steps)
print(f"[{time.time()-t_start:6.1f}s] {args.name}: width {args.width} depth {args.depth} "
      f"({NN.n_params(model)} params), family {args.family}, pretrain MSE {pre_loss:.2e}", flush=True)

params, static = eqx.partition(model, eqx.is_array)
sched = optax.cosine_decay_schedule(args.lr, args.decay_steps)
opt = optax.adam(sched, b1=0.9, b2=0.999)
state = opt.init(params)


def loss_fn(p, lam):
    m = eqx.combine(p, static)
    met = I.metrics(CFG, NN.pulse(m))
    E = NN.energy_kJ(m)
    loss = -jnp.log(jnp.maximum(met["chi"], 1e-12)) + NN.energy_penalty(E, lam)
    return loss, dict(met, E=E)


@jax.jit
def train_step(p, state, lam):
    (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, lam)
    gnorm = optax.global_norm(g)
    upd, state = opt.update(g, state, p)
    return optax.apply_updates(p, upd), state, l, aux, gnorm, NN.normalised_pulse(eqx.combine(p, static))


hist = {k: [] for k in ["loss", "chi", "Y", "rhoR", "t_burn", "E", "n_used", "t_end", "gnorm", "lam"]}
pulses = []
best = -1.0
for it in range(args.iters):
    if args.lam_ramp:
        l0, l1, n = args.lam_ramp
        lam = l0 + (l1 - l0) * min(1.0, it / n)
    else:
        lam = args.lam
    new_params, state, l, aux, gnorm, pulse_now = train_step(params, state, lam)
    aux = {k: float(v) for k, v in aux.items()}
    for k in ["chi", "Y", "rhoR", "t_burn", "E", "n_used", "t_end"]:
        hist[k].append(aux[k])
    hist["loss"].append(float(l)); hist["gnorm"].append(float(gnorm)); hist["lam"].append(lam)
    pulses.append(np.asarray(pulse_now, dtype=np.float32))     # pulse evaluated by this step
    if args.save_params and aux["chi"] >= 0.9 * best and np.isfinite(aux["chi"]):
        eqx.tree_serialise_leaves(os.path.join(args.outdir, f"{args.name}_params_i{it:04d}.eqx"),
                                  eqx.combine(params, static))
    best = max(best, aux["chi"])
    if it % 5 == 0 or it == args.iters - 1:
        print(f"[{time.time()-t_start:6.1f}s] it {it} chi {aux['chi']:.4f} E/Emax {aux['E']/NN.E_MAX:.3f} "
              f"Y {aux['Y']:.2e} steps {int(aux['n_used'])} t_end {aux['t_end']*1e9:.2f}", flush=True)
        np.savez(os.path.join(args.outdir, f"{args.name}.npz"), pulses=np.array(pulses),
                 target=np.asarray(target) if target is not None else np.zeros(0),
                 width=args.width, depth=args.depth, family=args.family, seed=args.seed,
                 **{k: np.array(v) for k, v in hist.items()})
    params = new_params
    if args.stop_chi is not None and aux["chi"] > args.stop_chi:
        print(f"chi exceeded {args.stop_chi} at iteration {it}", flush=True)
        break
    if aux["E"] < 1e-3 * NN.E_MAX and float(gnorm) < 1e-12:
        # sigmoid output saturated at zero power: the gradient is zero and stays zero
        print(f"pulse collapsed to zero power at iteration {it}; stopping", flush=True)
        break

np.savez(os.path.join(args.outdir, f"{args.name}.npz"), pulses=np.array(pulses),
         target=np.asarray(target) if target is not None else np.zeros(0),
         width=args.width, depth=args.depth, family=args.family, seed=args.seed,
         **{k: np.array(v) for k, v in hist.items()})
print(f"done in {time.time()-t_start:.0f}s; best chi {best:.4f}", flush=True)
