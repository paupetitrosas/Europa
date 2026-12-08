"""Pretrain the pulse MLPs on the four pulse families (paper Sec. IV.2), on the GPU.

Exploration set (Figs. 7-8): 4 families x 3 seeds, width 256, depth 6.
Architecture set: widths 4..256 x depths 2..6, family 'picket', seed 0.
"sweep_gauss" argument: the Fig. 6 sweep set, widths {4,16,64,256} x depths {2,4,6}, gauss s0.
"fig7" argument: only the three networks the Fig. 7 runs start from (picket, gauss, rect; s0,
width 256, depth 6).
Writes results/nn_pretrained/<family>_s<seed>_w<width>_d<depth>.eqx and a summary npz.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import equinox as eqx
import jax
import numpy as np

import diffimplode.nn_pulse as NN

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "nn_pretrained")
os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
if MODE == "fig7":
    jobs = [(f, 0, 256, 6) for f in ("picket", "gauss", "rect")]
elif MODE == "sweep_gauss":
    # Fig. 6 sweep start: the gauss s0 shape (chi ~ 0.06 at width 256), well below the
    # chi = 0.2 crossing level (the picket s0 shape already starts above it at width 256)
    jobs = [("gauss", 0, w, d) for w in [4, 16, 64, 256] for d in [2, 4, 6]]
else:
    jobs = [(f, s, 256, 6) for f in NN.FAMILIES for s in range(3)]
    jobs += [("picket", 0, w, d) for w in [4, 8, 16, 32, 64, 128, 256] for d in [2, 3, 4, 5, 6]]
jobs = list(dict.fromkeys(jobs))
summary = []
t0 = time.time()
for fam, seed, w, d in jobs:
    path = os.path.join(OUT, f"{fam}_s{seed}_w{w}_d{d}.eqx")
    target = NN.FAMILIES[fam](np.random.default_rng(seed))
    model = NN.make_mlp(w, d, jax.random.PRNGKey(seed))
    model, mse = NN.pretrain(model, target)
    eqx.tree_serialise_leaves(path, model)
    summary.append((fam, seed, w, d, mse, NN.n_params(model)))
    np.save(path.replace(".eqx", "_target.npy"), target)
    print(f"[{time.time()-t0:6.1f}s] {fam} s{seed} w{w} d{d}: {NN.n_params(model)} params, MSE {mse:.2e}", flush=True)
np.save(os.path.join(OUT, "summary.npy" if MODE == "all" else f"summary_{MODE}.npy"), np.array(summary, dtype=object), allow_pickle=True)
