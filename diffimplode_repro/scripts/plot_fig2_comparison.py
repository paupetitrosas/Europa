"""Fig. 2: this code against the curves of the paper's Fig. 2 (docs/deviations.md, item 14).

Paper: the four curves read from the vector data of its Fig. 2 (arXiv:2606.08827v1 source),
       results/fig2_probe/paper_fig2_digitised.npz. Its x axis is dt / dt_stable,fwd; the
       paper does not define dt_stable,fwd.
Here:  results/fig2_measured_*.npz (sigma = 1, eps = 1e-14, 10 members), written by
       `fig2_gradcheck.py --norm measured`. x is dt divided by the largest dt at which the
       forward run of that member stays finite. Lines are medians over members, bands the
       interquartile range.

Usage: python scripts/plot_fig2_comparison.py     ->  figures/fig2_comparison.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
paper = np.load(os.path.join(ROOT, "results", "fig2_probe", "paper_fig2_digitised.npz"))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
for ax, kind, title in zip(axes, ["random", "uniform"], ["Random P", "Uniform P"]):
    for q, pk, col, ls, lab in [("smooth", "blue", "tab:blue", "-", "smooth Q"),
                                ("cond", "red", "tab:red", "--", "conditional Q")]:
        p = paper[f"{kind}_{pk}"]
        ax.plot(p[:, 0], p[:, 1], ls=ls, color=col, lw=1.0, alpha=0.45, label=f"paper, {lab}")
        d = np.load(os.path.join(ROOT, "results", f"fig2_measured_{kind}_{q}.npz"))
        r, m = d["ratios"], d[f"{kind}_{q}"]
        m = np.where(np.isfinite(m), m, np.inf)
        med = np.median(m, axis=1)
        lo, hi = np.percentile(m, 25, axis=1), np.percentile(m, 75, axis=1)
        ok = np.isfinite(hi)
        ax.fill_between(r[ok], lo[ok], hi[ok], color=col, alpha=0.2, lw=0)
        ax.plot(r[np.isfinite(med)], med[np.isfinite(med)], ls=ls, color=col, lw=1.6,
                marker="o" if q == "smooth" else "s", ms=3, label=f"here, {lab}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(title, fontsize=11)
    ax.set_xlim(1e-3, 1); ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_xlabel("paper: $\\Delta t/\\Delta t_{\\rm stable,fwd}$ (not defined there)\n"
                  "here: $\\Delta t$ / measured forward limit of each member", fontsize=8)
    ax.grid(True, which="major", color="0.9", lw=0.5)
axes[0].set_ylabel(r"MSE$(\nabla_{\rm AD},\,\nabla_{\rm FD})$")
axes[0].set_ylim(1e-13, 1e9)
axes[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
out = os.path.join(ROOT, "figures", "fig2_comparison.png")
fig.savefig(out, dpi=200)
print("saved", os.path.relpath(out, ROOT))
