"""Fig. 1: schematic of the differentiable implosion design loop (redrawn)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10})


def box(ax, xy, w, h, text, fc, ec="k", fs=10):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, color="k", style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.set_xlim(0, 10); ax.set_ylim(-0.7, 5); ax.axis("off")

# design inputs
box(ax, (0.2, 3.3), 1.9, 1.1, "Capsule design\n$= y_0$", "#e8eef8")
box(ax, (0.2, 1.5), 1.9, 1.3, "", "#f8ece4")
ax.text(1.15, 2.6, r"Driver design $= \theta$", ha="center", va="center", fontsize=9.5)
ins = ax.inset_axes([0.05, 0.415, 0.14, 0.115])
t = np.linspace(0, 1, 200)
ins.semilogy(t, 0.015 / np.abs(1 - (np.minimum(t, 0.6) / 0.62) ** 2.9) ** 5.4 * (t < 0.9) + 1e-3, "k", lw=1)
ins.set_xticks([]); ins.set_yticks([]); ins.set_xlabel("time", fontsize=7, labelpad=1)
ins.set_ylabel("power", fontsize=7, labelpad=1)

# forward solve
box(ax, (3.0, 3.1), 3.6, 1.5, "Forward solution\nmulti-physics model:\n"
    r"$\dfrac{dy}{dt} = \mathcal{L}_y(y,\theta)$", "#e9f5e9")
# checkpoints
for k, x in enumerate(np.linspace(3.25, 6.1, 6)):
    ax.add_patch(plt.Rectangle((x, 2.55), 0.28, 0.3, fc="0.75", ec="k", lw=0.6))
ax.text(6.5, 2.7, "Checkpoints", ha="left", va="center", fontsize=9)
# objective
box(ax, (7.5, 3.3), 2.2, 1.1, "Objective\nfunction $O$", "#fbf3d5")
# adjoint
box(ax, (3.0, 0.35), 3.6, 1.6, "Adjoint solution (AD)\n"
    r"$\dfrac{d\beta}{dt} = \mathcal{L}_\beta(y,\beta,\gamma,\theta)$" + "\n"
    r"$\dfrac{d\gamma}{dt} = \mathcal{L}_\gamma(y,\beta,\gamma,\theta)$", "#f3e6f5", fs=9)
box(ax, (7.3, 0.55), 2.5, 1.2, "Gradients\n"
    r"$\beta = \dfrac{dO}{dy_0},\ \gamma = \dfrac{dO}{d\theta}$", "#f5f5f5", fs=9.5)

arrow(ax, (2.1, 3.85), (3.0, 3.85))
arrow(ax, (2.1, 2.3), (3.0, 3.4))
arrow(ax, (6.6, 3.85), (7.5, 3.85))
arrow(ax, (8.6, 3.3), (6.6, 1.5), color="tab:purple", rad=-0.2)
ax.text(8.75, 2.5, "backprop-\nagation", color="tab:purple", fontsize=8.5, rotation=0)
arrow(ax, (4.8, 2.55), (4.8, 1.95), color="0.4", ls="--")
ax.text(4.9, 2.05, "restart forward\nfrom checkpoints", fontsize=7, color="0.35", va="bottom")
arrow(ax, (6.6, 1.15), (7.3, 1.15), color="tab:purple")
arrow(ax, (8.55, 0.55), (0.7, 1.5), color="tab:red", rad=-0.42)
ax.text(2.35, -0.28, r"update parameters: $\theta \leftarrow \theta - \alpha\,\gamma$ (gradient descent / L-BFGS-B / Adam)",
        fontsize=8, color="tab:red")
fig.tight_layout()
out = os.path.join(ROOT, "figures", "fig1.png")
fig.savefig(out, dpi=200)
print("saved", os.path.relpath(out, ROOT))
