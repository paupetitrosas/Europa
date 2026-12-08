"""Plot Figs. 2 and 3 from results/fig2_sigma1_eps14.npz and results/fig3.npz in the paper's layout.

Usage: python scripts/plot_sod.py [fig2] [fig3] [variants]     (default: fig2 fig3)
"variants" plots the Fig. 2 variants discussed in docs/deviations.md (item 14) to
figures/variant_fig2*.png, from results/fig2.npz, fig2_sigma1.npz and fig2_eps14.npz.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True})


def fig2(name="fig2_sigma1_eps14", ylim=(1e-14, 1e-2), out=None):
    """Default: sigma = 1 perturbations and eps = 1e-14 smoothing (see README, Fig. 2)."""
    d = np.load(os.path.join(ROOT, "results", f"{name}.npz"))
    r = d["ratios"]
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.6), sharey=True)
    for ax, kind, title in zip(axes, ["random", "uniform"], ["Random P", "Uniform P"]):
        for q, col, ls, mk, lab in [("smooth", "tab:blue", "-", "o", "Smooth $Q$"),
                                    ("cond", "tab:red", "--", "s", "Conditional $Q$")]:
            m = d[f"{kind}_{q}"]
            m = np.where(np.isfinite(m) & (m < 1e30), m, np.nan)
            ok = np.all(np.isfinite(m), axis=1)       # drop time steps where any member diverged
            mean = np.where(ok, np.mean(m, axis=1), np.nan)
            lo, hi = np.percentile(m, 25, axis=1), np.percentile(m, 75, axis=1)
            ax.fill_between(r[ok], lo[ok], hi[ok], color=col, alpha=0.2, lw=0)
            ax.plot(r, mean, ls=ls, color=col, marker=mk, ms=3.5, markevery=2, label=lab)
            bad = ~ok
            if bad.any():   # diverged (non-finite AD gradient): mark at the top edge
                ax.plot(r[bad], np.full(bad.sum(), 0.3 * ylim[1]), ls="none", marker=mk, mfc="none",
                        color=col, ms=5)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r"$\Delta t\,/\,\Delta t_{\rm stable,\,fwd}$")
        ax.axvline(float(d["fd_ratio"]), color="0.6", lw=0.6, ls=":")
        ax.set_xlim(1e-3, 1); ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
    axes[0].set_ylabel(r"$\overline{\rm MSE}(\nabla_{\rm AD},\,\nabla_{\rm FD})$")
    axes[0].set_ylim(*ylim)
    h = axes[1].get_legend_handles_labels()
    from matplotlib.patches import Patch
    axes[1].legend(h[0] + [Patch(color="0.7", alpha=0.5)], h[1] + ["IQR"], fontsize=7, loc="upper left")
    fig.tight_layout()
    out = out or os.path.join(ROOT, "figures", "fig2.png" if name == "fig2_sigma1_eps14" else f"variant_{name}.png")
    fig.savefig(out, dpi=200); print("saved", os.path.relpath(out, ROOT))


def fig3():
    d = np.load(os.path.join(ROOT, "results", "fig3.npz"))
    import diffimplode.sod as S
    fig, ax = plt.subplots(2, 2, figsize=(5.2, 4.2))
    L = d["losses"]
    ax[0, 0].semilogy(L, color="blue", lw=1.3)
    ax[0, 0].axhline(float(d["mse_true"]), color="m", ls="--", lw=1)
    ax[0, 0].set_xlabel("Epoch"); ax[0, 0].set_ylabel("Loss"); ax[0, 0].set_xlim(0, len(L))

    a = ax[0, 1]
    a.plot(d["best_xc"], d["best_rho"] / S.RHO0, color="blue", lw=1, label="Sim, lowest loss")
    a.plot(d["true_xc"], d["true_rho"] / S.RHO0, color="m", lw=1, label="Sim, true IC")
    xx = np.linspace(0, 1, 2000)
    a.plot(xx, np.asarray(S.exact_sod(xx)[0]) / S.RHO0, "k--", lw=1, label="Analytic")
    a.set_xlabel("x"); a.set_ylabel("Scaled Density"); a.legend(fontsize=7, frameon=False)
    a.set_xlim(0, 1)

    a = ax[1, 0]
    snaps, ep = d["snaps"], d["snap_epochs"]
    cells = np.arange(S.N_ZONES)
    for s, e in zip(snaps[::4], ep[::4]):
        w = 0.15 + 0.85 * e / ep[-1]
        a.plot(cells, s[S.N_ZONES:], color=plt.cm.Greens(0.35 + 0.6 * e / ep[-1]), alpha=w, lw=0.8)
        a.plot(cells, s[:S.N_ZONES], color=plt.cm.Reds(0.35 + 0.6 * e / ep[-1]), alpha=w, lw=0.8)
    th = d["theta_true"]
    a.plot(cells, th[:S.N_ZONES], "k--", lw=1.2); a.plot(cells, th[S.N_ZONES:], "k--", lw=1.2)
    a.plot([], [], color=plt.cm.Reds(0.9), lw=2, label="Density")
    a.plot([], [], color=plt.cm.Greens(0.9), lw=2, label="Pressure")
    a.legend(fontsize=7, loc="lower left"); a.set_xlabel("Cell"); a.set_ylabel("Input State")
    a.set_xlim(0, S.N_ZONES)

    a = ax[1, 1]
    a.plot(d["best_xc"], d["best_rho"] - d["best_rho_ref"], color="blue", lw=1.2, label="Residual, lowest loss")
    a.plot(d["true_xc"], d["true_rho"] - d["true_rho_ref"], color="m", lw=1.2, label="Residual, true IC")
    a.set_xlabel("x"); a.set_ylabel("Density Residual"); a.legend(fontsize=7, loc="upper left")
    a.set_xlim(0, 1)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "fig3.png")
    fig.savefig(out, dpi=200); print("saved", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    what = sys.argv[1:] or ["fig2", "fig3"]
    if "fig2" in what:
        fig2()
    if "fig3" in what:
        fig3()
    if "variants" in what:
        for v in ["fig2", "fig2_sigma1", "fig2_eps14"]:     # the variants discussed in the README
            fig2(v)
