"""Figs. 6-9: neural-network pulse optimisation.

  python scripts/plot_nn.py fig6            # results/nn_sweep/sweep_w*_d*.npz
  python scripts/plot_nn.py fig7            # results/nn/fig7_*.npz and the picks in results/nn_circled.json
  python scripts/plot_nn.py fig7 --repick   # pick the circled pulses again; rewrites results/nn_circled.json
  python scripts/plot_nn.py fig8            # circled pulses (exploration)
  python scripts/plot_nn.py fig9            # the same pulses after fine-tuning (results/nn/fig9_*.npz)

The four circled pulses are the peak-chi iterations of the best trajectories, filled up
with the next-best iterations >= 25 iterations away from a circle on the same trajectory
(the paper circles four points on its three trajectories without saying how).
Only iterations whose parameters were saved are eligible, so picking needs every parameter
snapshot nn_optimize.py saved (results/nn/fig7_*_params_iXXXX.eqx); most of them are not in
the git repository. Without --repick, fig7 reuses the picks stored in results/nn_circled.json
(and picks only if that file does not exist). Picking stops with an error if a snapshot is
missing. Paths written to results/nn_circled.json are relative to the project directory.
"""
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")


def rel(p):
    """Path relative to the project directory (for printing and for files written to results/)."""
    return os.path.relpath(p, ROOT)


plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9, "xtick.direction": "in",
                     "ytick.direction": "in"})
CHI = r"$\chi_{{\rm no}\,\alpha}$"


def iters_to_cross(chi, level=0.2):
    k = np.nonzero(np.asarray(chi) > level)[0]
    return int(k[0]) if len(k) else None


def _sweep_rows(level):
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "nn_sweep", "sweep_w*_d*.npz"))):
        d = np.load(f)
        n = iters_to_cross(d["chi"], level)
        rows.append((int(d["width"]), int(d["depth"]), np.nan if n is None else n, len(d["chi"]), float(d["chi"][0])))
    return np.array(rows, dtype=float)


def fig6(levels=(0.2, 0.15)):
    """Iterations to cross chi = level against width. Panel (a) is the paper's level 0.2;
    panel (b) repeats the measurement at 0.15, which more of the capped runs reach."""
    fig, axes = plt.subplots(1, len(levels), figsize=(4.0 * len(levels), 3.2), sharey=True)
    fits = {}
    for ax, level in zip(np.atleast_1d(axes), levels):
        rows = _sweep_rows(level)
        depths = sorted(set(rows[:, 1].astype(int)))
        cols = plt.cm.viridis(np.linspace(0, 0.9, len(depths)))
        for c, dep in zip(cols, depths):
            r = rows[rows[:, 1] == dep]
            x = r[:, 0] * 2 ** (0.12 * (dep - np.mean(depths)))       # spread depths horizontally
            ok = np.isfinite(r[:, 2])
            ax.plot(x[ok], r[ok, 2], "o", color=c, ms=5, label=f"depth {dep}")
            if (~ok).any():   # never crossed within the cap: plotted at the cap, open marker
                ax.plot(x[~ok], r[~ok, 3], "^", mfc="none", color=c, ms=6)
        ok = np.isfinite(rows[:, 2]) & (rows[:, 2] > 0)
        ww = np.geomspace(4, 256, 50)
        if len(set(rows[ok, 0])) >= 3:
            b, loga = np.polyfit(np.log(rows[ok, 0]), np.log(rows[ok, 2]), 1)
            ax.plot(ww, np.exp(loga) * ww ** b, "k--", lw=1, label=rf"fit $N = {np.exp(loga):.0f}\,w^{{{b:.2f}}}$")
            fits[level] = (np.exp(loga), b, int(ok.sum()))
        else:
            fits[level] = (np.nan, np.nan, int(ok.sum()))
            ax.text(0.03, 0.04, f"crossings at {len(set(rows[ok, 0]))} widths only: no fit",
                    transform=ax.transAxes, fontsize=7)
        if level == 0.2:
            ax.plot(ww, 315 * ww ** -0.74, color="0.6", lw=1, ls=":", label=r"paper: $315\,w^{-0.74}$")
        ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32, 64, 128, 256])
        ax.set_xticklabels([4, 8, 16, 32, 64, 128, 256])
        ax.set_xlabel("Network width"); ax.set_title(f"iterations to cross {CHI} = {level}", fontsize=9)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right")
        np.savetxt(os.path.join(RES, f"fig6_table_{level}.txt"), rows, fmt="%g",
                   header="width depth iters_to_cross n_iters chi0")
    np.atleast_1d(axes)[0].set_ylabel("Optimisation iterations (open: not reached, at cap)")
    np.atleast_1d(axes)[0].set_ylim(0, 130)
    fig.tight_layout()
    p = os.path.join(ROOT, "figures", "fig6.png"); fig.savefig(p, dpi=200)
    print("saved", rel(p), "| fits (a, b, n_runs):", {k: tuple(round(float(x), 3) for x in v) for k, v in fits.items()})


def load_runs(prefix):
    runs = {}
    for f in sorted(glob.glob(os.path.join(RES, "nn", f"{prefix}_*.npz"))):
        runs[os.path.basename(f)[:-4]] = dict(np.load(f))
    return runs


def snapshot(k, it):
    return os.path.join(RES, "nn", f"{k}_params_i{it:04d}.eqx")


def expected_snapshots(chi):
    """Iterations whose parameters nn_optimize.py saved: chi finite and >= 0.9 x the best chi
    of the earlier iterations (its --save_params rule)."""
    best, out = -1.0, []
    for it, c in enumerate(np.asarray(chi, dtype=float)):
        if np.isfinite(c) and c >= 0.9 * best:
            out.append(it)
        best = max(best, c)
    return out


def pick_circles(runs, order, n_circle):
    """The peak of each of the best trajectories, then (if fewer trajectories than circles)
    the best remaining iterations at least 25 iterations from any circle on the same
    trajectory; only iterations whose parameters were saved are eligible."""
    saved = {k: expected_snapshots(runs[k]["chi"]) for k in order}
    missing = [rel(snapshot(k, i)) for k in order for i in saved[k] if not os.path.exists(snapshot(k, i))]
    if missing:
        sys.exit(f"plot_nn.py fig7: cannot pick the circled pulses: {len(missing)} of "
                 f"{sum(map(len, saved.values()))} parameter snapshots are missing (first: {missing[0]}). "
                 "The picks depend on which snapshots exist, so they would differ from the published "
                 "ones. Run without --repick to reuse results/nn_circled.json, or restore the snapshots.")
    picks = []
    for k in order[:n_circle]:
        ok = set(saved[k])
        c = np.where([i in ok for i in range(len(runs[k]["chi"]))], runs[k]["chi"], -1)
        picks.append((k, int(np.argmax(c))))
    cand = sorted(((float(runs[k]["chi"][i]), k, i) for k in order for i in saved[k]), reverse=True)
    for chi, k, i in cand:
        if len(picks) >= n_circle:
            break
        if all(not (k == k2 and abs(i - i2) < 25) for k2, i2 in picks):
            picks.append((k, i))
    picks.sort(key=lambda x: -float(runs[x[0]]["chi"][x[1]]))
    return [dict(run=k, it=it, chi=float(runs[k]["chi"][it]), E=float(runs[k]["E"][it]),
                 params=rel(snapshot(k, it))) for k, it in picks]


def fig7(n_show=3, n_circle=4, repick=False):
    runs = load_runs("fig7")
    peak = {k: np.nanmax(d["chi"]) for k, d in runs.items()}
    order = sorted(peak, key=peak.get, reverse=True)
    path = os.path.join(RES, "nn_circled.json")
    if repick or not os.path.exists(path):
        circled = pick_circles(runs, order, n_circle)
        json.dump(circled, open(path, "w"), indent=1)
        print("picked the circled pulses; wrote", rel(path))
    else:
        circled = json.load(open(path))
        for c in circled:            # the stored picks must belong to these runs
            if c["run"] not in runs or float(runs[c["run"]]["chi"][c["it"]]) != c["chi"]:
                sys.exit(f"plot_nn.py fig7: {rel(path)} does not match results/nn/{c['run']}.npz "
                         f"(iteration {c['it']}); rerun with --repick")
        print("reused the circled pulses in", rel(path))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    show = order[:n_show]
    for j, k in enumerate(show):
        ax.plot(runs[k]["chi"], lw=1.1, label=f"init: {k[5:].replace('_s0', '')} shape")
    for j, c in enumerate(circled):
        ax.plot(c["it"], c["chi"], "o", mfc="none", mec="k", ms=10, mew=1.0)
        ax.annotate(str(j + 1), (c["it"], c["chi"]), xytext=(4, 6), textcoords="offset points", fontsize=9)
        if c["run"] not in show:
            ax.plot(runs[c["run"]]["chi"], lw=0.6, color="0.6")
    ax.set_xlabel("Iteration"); ax.set_ylabel(CHI)
    ax.set_title("Burn-averaged Lawson criterion over iterations", fontsize=9)
    ax.set_ylim(bottom=0); ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    p = os.path.join(ROOT, "figures", "fig7.png"); fig.savefig(p, dpi=200)
    print("saved", rel(p), "| peak chi per run:", {k: round(v, 3) for k, v in sorted(peak.items(), key=lambda x: -x[1])})
    print("circled:", [(c["run"], c["it"], round(c["chi"], 3), round(c["E"] / 25, 3)) for c in circled])


def pulse_panels(entries, out, title):
    """entries: list of (label, normalised pulse on NN grid, chi, E)."""
    import diffimplode.implosion as I
    import diffimplode.nn_pulse as NN
    cfg = I.Config(R_out=490e-4, M_ice=15e-6, T0=1.0, t_stop=NN.T_MAX, n_t=40000)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6), sharex=True)
    for a, (lab, y, chi, E) in zip(axes.flat, entries):
        P = np.asarray(y) * NN.P_PEAK
        t_ns = np.asarray(NN.T_GRID) * NN.T_MAX * 1e9
        h = I.run_history(cfg, (jnp.asarray(t_ns * 1e-9), jnp.asarray(P)), n_rec=1000)
        t = h["t"] * 1e9
        keep = np.concatenate([[True], np.diff(t) > 0])
        t, Y = t[keep], h["Y"][keep]
        a.semilogy(t_ns, np.maximum(P, 1e-3), "k", lw=1.1)
        a.set_ylim(1e-3, 50)
        a2 = a.twinx()
        a2.plot(0.5 * (t[1:] + t[:-1]), np.diff(Y) / np.diff(t) / 1e16, color="tab:red", lw=1)
        a2.set_ylim(bottom=0)
        a2.tick_params(axis="y", colors="tab:red")
        a.text(0.03, 0.95, f"{lab}\n{CHI} = {chi:.3f}\n$E/E_{{\\max}}$ = {E / NN.E_MAX:.3f}",
               transform=a.transAxes, va="top", fontsize=7.5)
    for a in axes[1]:
        a.set_xlabel("Time (ns)")
    for a in axes[:, 0]:
        a.set_ylabel("Laser power (TW)")
    fig.text(0.995, 0.5, r"$dY_n/dt$ ($10^{16}$ n/ns)", rotation=90, va="center", ha="right", color="tab:red")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    p = os.path.join(ROOT, "figures", out); fig.savefig(p, dpi=200)
    print("saved", rel(p))


def fig8():
    circled = json.load(open(os.path.join(RES, "nn_circled.json")))
    runs = load_runs("fig7")
    ent = [(f"Pulse {j+1}", runs[c["run"]]["pulses"][c["it"]], c["chi"], c["E"]) for j, c in enumerate(circled)]
    pulse_panels(ent, "fig8.png", "Circled pulses (exploration phase)")


def fig9():
    circled = json.load(open(os.path.join(RES, "nn_circled.json")))
    ent = []
    for j in range(len(circled)):
        d = np.load(os.path.join(RES, "nn", f"fig9_pulse{j+1}.npz"))
        ent.append((f"Pulse {j+1} (fine-tuned)", d["pulses"][-1], float(d["chi"][-1]), float(d["E"][-1])))
        print(f"pulse {j+1}: chi {circled[j]['chi']:.3f} -> {d['chi'][-1]:.3f}, "
              f"E/Emax {circled[j]['E']/25:.3f} -> {d['E'][-1]/25:.3f}")
    pulse_panels(ent, "fig9.png", "Pulses after fine-tuning")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("fig6", "fig7", "fig8", "fig9") or any(a != "--repick" for a in sys.argv[2:]) \
            or ("--repick" in sys.argv[2:] and what != "fig7"):
        sys.exit("usage: python scripts/plot_nn.py {fig6|fig7|fig8|fig9} (fig7 also takes --repick)")
    if what == "fig7":
        fig7(repick="--repick" in sys.argv[2:])
    else:
        {"fig6": fig6, "fig8": fig8, "fig9": fig9}[what]()
