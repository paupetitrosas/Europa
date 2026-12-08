"""Fig. 2 with a forward-Euler time step, over the paper's curves (docs/deviations.md, item 14).

Paper: results/fig2_probe/paper_fig2_digitised.npz (read from the vector data of its Fig. 2).
Here:  results/fig2_probe/integrators/g_rA_*.json (random P) and g_uB_*.json (uniform P):
       forward Euler, perturbations uniform in +-1 about the true initial state, C1 = 0.5,
       C2 = 2, eps = 1e-14, finite-difference step at 0.069 of each member's forward limit,
       10 members. x is dt divided by the largest dt at which that member's forward run is
       finite. Lines are medians, bands the interquartile range.

Usage: python scripts/plot_fig2_integrators.py   ->  figures/fig2_euler_comparison.png
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "results", "fig2_probe")
P = np.load(os.path.join(D, "paper_fig2_digitised.npz"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
for ax, tag, kind, title in zip(axes, ["g_rA", "g_uB"], ["random", "uniform"], ["Random P", "Uniform P"]):
    ds = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(D, "integrators", tag + "_*.json")))]
    members = [m for d in ds for m in d["members"]]
    R = np.array(ds[0]["args"]["ratios"])
    for q, pk, col, ls, lab in [("smooth", "blue", "tab:blue", "-", "smooth Q"),
                                ("cond", "red", "tab:red", "--", "conditional Q")]:
        p = P[f"{kind}_{pk}"]
        ax.plot(p[:, 0], p[:, 1], ls=ls, color=col, lw=1.0, alpha=0.45, label=f"paper, {lab}")
        M = np.array([m[q] for m in members])
        M = np.where(np.isfinite(M), M, 1e300)
        med = np.median(M, 0)
        ax.fill_between(R, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=col, alpha=0.2, lw=0)
        ax.plot(R, med, ls=ls, color=col, lw=1.6, marker="o" if q == "smooth" else "s", ms=3,
                label=f"forward Euler, {lab}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, fontsize=11)
    ax.set_xlim(1e-3, 1); ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_xlabel("paper: $\\Delta t/\\Delta t_{\\rm stable,fwd}$ (not defined there)\n"
                  "here: $\\Delta t$ / measured forward limit of each member", fontsize=8)
    ax.grid(True, which="major", color="0.9", lw=0.5)
axes[0].set_ylabel(r"MSE$(\nabla_{\rm AD},\,\nabla_{\rm FD})$")
axes[0].set_ylim(1e-13, 1e9)
axes[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
out = os.path.join(ROOT, "figures", "fig2_euler_comparison.png")
fig.savefig(out, dpi=200)
print("saved", os.path.relpath(out, ROOT))
