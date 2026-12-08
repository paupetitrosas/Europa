"""Figs. 4 and 5: bounded-pulse campaign trajectories and the best implosion.

Usage: python scripts/plot_implosion.py [--figs 4 5] [--top 10]
       python scripts/plot_implosion.py --campaign results/campaign --figs 4 --suffix _v1
A campaign other than the default results/campaign_v3 needs --suffix (or, from Python,
out=...), so that it cannot overwrite figures/fig4.png, figures/fig5.png or
results/fig5_summary.npz.
Fig. 4 reads every target_XX.jsonl in the campaign directory (one line per function
evaluation). Fig. 5 re-runs the best design found (highest chi in target_XX_theta.npz)
and records the full history. The replay takes R_out, M_ice, T0, the zone numbers and
t_stop from target_XX_theta.npz and everything else from the current library defaults, so
a campaign made with an older model (v1, v2) is replayed with the current model; the
printed "logged chi" against "recomputed" shows whether that matters.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import diffimplode.implosion as I
import diffimplode.physics as ph
from diffimplode.reference import fit_gopalaswamy, rise

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CAMPAIGN = os.path.join(ROOT, "results", "campaign_v3")


def rel(p):
    """Path relative to the project directory (for printing and for files written to results/)."""
    return os.path.relpath(p, ROOT)


def _out(cdir, out, fig):
    """Output name: figN.png only for the default campaign; any other campaign must name its output."""
    if out is None:
        if os.path.abspath(cdir) != DEFAULT_CAMPAIGN:
            raise ValueError(f"campaign {cdir} is not the default results/campaign_v3: give out= "
                             f"(e.g. out=\"fig{fig}_v1.png\") so figures/fig{fig}.png is not overwritten")
        out = f"fig{fig}.png"
    return out
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "xtick.direction": "in",
                     "ytick.direction": "in"})


def load_campaign(cdir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(cdir, "target_*.jsonl"))):
        L = [json.loads(l) for l in open(f)]
        if not L:
            continue
        i = int(os.path.basename(f)[7:9])
        d = {k: np.array([r[k] for r in L], dtype=float) for k in L[0]}
        d["valid"] = np.isfinite(d["chi"]) & (d["t_end"] >= d["t_stop"] * (1 - 1e-9))
        runs[i] = d
    return runs


def fig4(cdir, top=10, out=None):
    out = _out(cdir, out, 4)
    runs = load_campaign(cdir)
    peak = {i: np.max(np.where(d["valid"], d["chi"], -1)) for i, d in runs.items()}
    order = sorted(peak, key=peak.get, reverse=True)[:top]
    vals = np.array([peak[i] for i in order])
    norm = plt.Normalize(vals.min(), vals.max())
    cmap = plt.cm.coolwarm
    fig, ax = plt.subplots(2, 2, figsize=(6.4, 4.8), sharex=True)
    for i in order[::-1]:
        d = runs[i]
        v = d["valid"]
        c = cmap(norm(peak[i]))
        e = d["epoch"][v]
        ax[0, 0].plot(e, d["chi"][v], color=c, lw=0.8)
        ax[0, 0].plot(d["epoch"], d["grad_norm"], color=c, lw=0.6, ls=":")
        ax[0, 1].plot(e, d["t_burn"][v] * 1e9, color=c, lw=0.8)
        ax[1, 0].plot(e, d["Y"][v] / 1e15, color=c, lw=0.8)
        ax[1, 1].plot(e, d["rhoR"][v] * 1e3, color=c, lw=0.8)
    ax[0, 0].set_ylabel(r"$\chi_{{\rm no}\,\alpha}$  (dotted: $\|\nabla O\|_2$)")
    ax[0, 0].set_ylim(0, max(0.6, 1.1 * vals.max()))
    ax[0, 1].set_ylabel("Burn-weighted time (ns)")
    ax[1, 0].set_ylabel(r"$Y_{15}$")
    ax[1, 1].set_ylabel(r"$\langle\rho R\rangle$ (mg/cm$^2$)")
    for a in ax[1]:
        a.set_xlabel("Epoch")
    fig.suptitle(f"Top {len(order)} optimisation performers", fontsize=10)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    cax = fig.add_axes([0.91, 0.12, 0.018, 0.76])
    fig.colorbar(sm, cax=cax, label=r"peak $\chi_{{\rm no}\,\alpha}$")
    p = os.path.join(ROOT, "figures", out)
    fig.savefig(p, dpi=200)
    print("saved", rel(p), "| top targets", order, "peak chi", np.round(vals, 3))
    return order


def best_design(cdir):
    best = None
    for f in glob.glob(os.path.join(cdir, "target_*_theta.npz")):
        d = dict(np.load(f))
        if best is None or d["best_chi"] > best["best_chi"]:
            best = dict(d, file=f)
    return best


def fig5(cdir, out=None, n_t=120000, n_rec=2000):
    out = _out(cdir, out, 5)
    b = best_design(cdir)
    cfg = I.Config(R_out=float(b["R_out"]), M_ice=float(b["M_ice"]), T0=float(b["T0"]),
                   n_gas=int(b["n_gas"]), n_ice=int(b["n_ice"]), t_stop=float(b["t_stop"]), n_t=n_t)
    th = jnp.asarray(b["best_theta"])
    pulse = I.bounded_pulse(th)
    met = {k: float(v) for k, v in I.metrics(cfg, pulse).items()}
    # the replay must reach t_stop (else chi is truncated with no error) and reproduce the logged chi
    assert met["t_end"] >= cfg.t_stop * (1 - 1e-9), f"replay stopped at {met['t_end']:.3e} s < t_stop: raise n_t"
    print(f"replay check: logged chi {float(b['best_chi']):.4f}, recomputed {met['chi']:.4f} ({met['n_used']:.0f} steps)")
    h = I.run_history(cfg, pulse, n_rec=n_rec)
    t = h["t"] * 1e9
    keep = np.concatenate([[True], np.diff(t) > 0])          # drop records after t_stop
    h = {k: (v[keep] if k != "m" else v) for k, v in h.items()}
    t = h["t"] * 1e9
    ydot = h["ydot_z"].sum(1)
    jb = int(np.argmax(ydot))
    print(f"best design {os.path.basename(b['file'])}: R {cfg.R_out*1e4:.0f} um, M {cfg.M_ice*1e6:.2f} ug, "
          f"chi {met['chi']:.3f}, Y {met['Y']:.2e}, <rhoR> {met['rhoR']*1e3:.0f} mg/cm2, "
          f"bang {t[jb]:.2f} ns, burn-weighted {met['t_burn']*1e9:.2f} ns, rho_max {h['rho'][jb].max():.0f}")

    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.4))
    a = ax[0, 0]
    r = h["r"] * 1e4
    for j in range(0, r.shape[1], 2):
        a.plot(t, r[:, j], color="k", lw=0.3)
    a.plot(t, r[:, cfg.n_gas], color="tab:blue", lw=1.0, label="gas/ice")
    a.set_xlabel("Time (ns)"); a.set_ylabel(r"Zonal radii ($\mu$m)")
    a.set_ylim(0, cfg.R_out * 1e4 * 1.02); a.set_xlim(0, t[-1])

    a = ax[0, 1]
    rc = 0.5 * (h["r"][jb, 1:] + h["r"][jb, :-1]) * 1e4
    a.plot(rc, h["rho"][jb], color="k", lw=1.2, label=r"$\rho$")
    a.set_xlabel(r"Radius ($\mu$m)"); a.set_ylabel("Density (g/cc)")
    a2 = a.twinx()
    a2.plot(rc, h["Te"][jb] / 1e3, color="tab:red", lw=1, label=r"$T_e$")
    a2.plot(rc, h["Ti"][jb] / 1e3, color="tab:blue", lw=1, ls="--", label=r"$T_i$")
    a2.set_ylabel("Temperature (keV)")
    a.set_xlim(0, 1.6 * rc[np.argmax(h["rho"][jb])])
    a2.legend(loc="upper right", fontsize=8, frameon=False)
    a.set_title(f"peak neutron production, t = {t[jb]:.2f} ns", fontsize=8)

    a = ax[1, 0]
    tk, Pk = (np.asarray(x) for x in I.bounded_pulse_knots(th))
    fit = fit_gopalaswamy(tk, Pk, P0=None)       # foot power fitted too (paper: P0 = 0.015 TW)
    a.semilogy(tk, np.maximum(Pk, 1e-3), color="k", lw=1.3, label="Laser power")
    tt = np.linspace(0, fit["t_rise"], 400)
    a.semilogy(tt, rise(tt * (1 - 1e-9), fit["beta1"], fit["beta2"], fit["t_rise"], fit["P0"]), color="tab:orange", ls="--",
               lw=1, label=rf"Fit $\beta_1$={fit['beta1']:.1f}, $\beta_2$={fit['beta2']:.1f}, $t_r$={fit['t_rise']:.2f}, $P_0$={fit['P0']*1e3:.1f}e-3")
    a.semilogy(tt, rise(tt * (1 - 1e-9), 15 / 8, 1.0, fit["t_rise"], fit["P0"]), color="tab:green", ls=":", lw=1.2,
               label="Nuckolls")
    a.set_ylim(1e-3, 60); a.set_xlim(0, t[-1])
    a.set_xlabel("Time (ns)"); a.set_ylabel("Laser Power (TW)")
    a2 = a.twinx()
    tm = t
    Pavg = (h["ydot_z"] * h["P"]).sum(1) / np.maximum(ydot, 1e-300)
    rhoR = np.sum(h["rho"] * np.diff(h["r"], axis=1), axis=1)
    burn = ydot > 1e-3 * ydot.max()
    a2.plot(tm, ydot * 1e-9 / 1e16, color="tab:red", lw=1, label=r"$dY_n/dt$")
    a2.plot(tm[burn], Pavg[burn] / 1e17, color="tab:purple", lw=1, label=r"$\langle P\rangle$")
    a2.plot(tm, rhoR / 0.1, color="tab:blue", lw=1, label=r"$\rho R$")
    a2.set_ylabel("Burn quantities")
    a2.set_ylim(bottom=0)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=6, loc="upper left", frameon=False)

    a = ax[1, 1]
    lnP = np.log(np.maximum(h["P"], 1e-30))
    dlnP = np.diff(lnP, axis=1)                  # per zone (equal-mass-index coordinate)
    v = np.percentile(np.abs(dlnP), 99)
    im = a.pcolormesh(t, np.arange(1, dlnP.shape[1] + 1), dlnP.T, cmap="RdBu_r", vmin=-v, vmax=v,
                      shading="auto", rasterized=True)
    a.axhline(cfg.n_gas, color="k", lw=0.4, ls=":")
    a.set_xlabel("Time (ns)"); a.set_ylabel("Lagrangian Zone")
    fig.colorbar(im, ax=a, label=r"$d\log P/dm$ (per zone)")
    fig.tight_layout()
    p = os.path.join(ROOT, "figures", out)
    fig.savefig(p, dpi=200)
    print("saved", rel(p), "| Gopalaswamy fit", {k: round(float(x), 3) for k, x in fit.items()})
    np.savez(os.path.join(ROOT, "results", out.replace(".png", "_summary.npz")), **met, **fit,
             R_out=cfg.R_out, M_ice=cfg.M_ice, t_bang=t[jb], rho_max=h["rho"][jb].max(),
             theta=np.asarray(th), source=rel(b["file"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=DEFAULT_CAMPAIGN)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--figs", type=int, nargs="+", default=[4, 5], choices=[4, 5])
    a = ap.parse_args()
    if os.path.abspath(a.campaign) != DEFAULT_CAMPAIGN and not a.suffix:
        ap.error("a campaign other than results/campaign_v3 needs --suffix (e.g. --suffix _v1), "
                 "so figures/fig4.png, fig5.png and results/fig5_summary.npz are not overwritten")
    if 4 in a.figs:
        fig4(a.campaign, a.top, out=f"fig4{a.suffix}.png")
    if 5 in a.figs:
        fig5(a.campaign, out=f"fig5{a.suffix}.png")
