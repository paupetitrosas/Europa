"""Print the README's results table (markdown) from the result files.

Usage: python scripts/summarize.py                         (prints the table)
       python scripts/summarize.py --campaign DIR          (campaign directory for Figs. 4-5;
                                                            default results/campaign_v3; given
                                                            as results/campaign_v2 or campaign_v2)
A row whose input files are missing is left out, and the reason is printed on stderr.
The Fig. 5 row is read from results/fig5_summary.npz, which plot_implosion.py writes for one
campaign; it is shown only if that file was made from the campaign selected here.
(The former --readme option, which rewrote README.md, was removed: it replaced the results
notes below the table as well.)
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda *p: os.path.join(ROOT, "results", *p)
DROPPED = []


def drop(fig, why):
    DROPPED.append(f"Fig. {fig}: {why}")


def fig2_row():
    if not os.path.exists(R("fig2_sigma1_eps14.npz")):
        return drop(2, "results/fig2_sigma1_eps14.npz missing")
    d = np.load(R("fig2_sigma1_eps14.npz"))
    r = d["ratios"]
    i_fd = int(np.argmin(np.abs(r - float(d["fd_ratio"]))))
    mean = {k: np.mean(d[k], axis=1) for k in ["random_smooth", "uniform_smooth", "uniform_cond"]}
    rs = mean["random_smooth"]
    first_inf = r[np.argmax(~np.isfinite(rs))] if np.any(~np.isfinite(rs)) else None
    ratio = mean["uniform_cond"][i_fd] / mean["uniform_smooth"][i_fd]
    return ("2", "AD–FD gradient MSE against Δt/Δt_stable", "dip at the FD time step; smooth Q below conditional Q "
            "for uniform P; growth towards Δt_stable",
            f"dip at {r[i_fd]:.3f} (FD Δt; min {rs[np.nanargmin(np.where(np.isfinite(rs), rs, np.nan))]:.1e}); "
            f"uniform P: conditional/smooth = {ratio:.0e}; diverges from Δt/Δt_stable = {first_inf:.2f}")


def fig3_row():
    if not os.path.exists(R("fig3.npz")):
        return drop(3, "results/fig3.npz missing")
    d = np.load(R("fig3.npz"))
    return ("3", "Sod inverse design, 10,000 epochs", "lowest loss falls below the true-IC loss",
            f"lowest MSE {float(d['mse_best']):.2e} < true-IC MSE {float(d['mse_true']):.2e}")


def campaign_rows(cdir="campaign_v3"):
    rows = []
    files = sorted(glob.glob(R(cdir, "target_*.jsonl")))
    if not files:
        drop("4-5", f"no target_*.jsonl in results/{cdir}")
        return rows
    peaks = []
    n_eval = []
    for f in files:
        L = [json.loads(l) for l in open(f)]
        ok = [x["chi"] for x in L if x["t_end"] >= x["t_stop"] * (1 - 1e-9)]
        peaks.append(max(ok)); n_eval.append(len(L))
    peaks = np.sort(peaks)[::-1]
    rows.append(("4", f"campaign, top {min(10, len(peaks))} of {len(peaks)} targets",
                 "best χ 0.527; convergence in O(1000) epochs (axis to ~2500)",
                 f"peak χ {peaks[min(9, len(peaks)-1)]:.2f}–{peaks[0]:.2f} after ≤ {max(n_eval)} evaluations"))
    if not os.path.exists(R("fig5_summary.npz")):
        drop(5, "results/fig5_summary.npz missing (written by plot_implosion.py --figs 5)")
        return rows
    s = np.load(R("fig5_summary.npz"))
    src = str(s["source"])
    src_dir = os.path.relpath(os.path.dirname(os.path.join(ROOT, src)), R())
    if src_dir != os.path.normpath(cdir):
        drop(5, f"results/fig5_summary.npz was made from results/{src_dir}, not results/{cdir}")
        return rows
    rows.append(("5", "best design", "R 400 µm, M 7.76 µg (9.02 µg of ice in its Fig. 5); χ 0.527, Y 1.93e15, ⟨ρR⟩ 190 mg/cm²; "
                 "Gopalaswamy fit β1 5.4, β2 2.9, t_rise 1.1 ns",
                 f"R {float(s['R_out'])*1e4:.0f} µm, M {float(s['M_ice'])*1e6:.2f} µg; χ {float(s['chi']):.3f}, "
                 f"Y {float(s['Y']):.2e}, ⟨ρR⟩ {float(s['rhoR'])*1e3:.0f} mg/cm², bang {float(s['t_bang']):.2f} ns; "
                 f"fit β1 {float(s['beta1']):.1f}, β2 {float(s['beta2']):.1f}, t_rise {float(s['t_rise']):.2f} ns" + (f", P0 {float(s['P0']):.1e} TW" if 'P0' in s.files else "")))
    return rows


def nn_rows():
    rows = []
    parts = []
    for level in ["0.2", "0.15"]:
        t = R(f"fig6_table_{level}.txt")
        if not os.path.exists(t):
            drop(6, f"results/fig6_table_{level}.txt missing (written by plot_nn.py fig6)")
            continue
        a = np.atleast_2d(np.loadtxt(t))
        ok = np.isfinite(a[:, 2]) & (a[:, 2] > 0)
        widths = sorted(set(a[ok, 0].astype(int)))
        if len(widths) >= 3:
            fit = np.polyfit(np.log(a[ok, 0]), np.log(a[ok, 2]), 1)
            f = f"N = {np.exp(fit[1]):.0f} w^{fit[0]:.2f}"
        else:
            f = "no fit (crossings at widths " + ", ".join(map(str, widths)) + " only)"
        parts.append(f"χ = {level}: {ok.sum()}/{len(a)} runs cross within 60 iterations, {f}")
    if parts:
        rows.append(("6", "iterations to cross χ against width (gauss start, lr 3e-3)",
                     "N = 315 w^−0.74 at χ = 0.2", "; ".join(parts)))
    runs = sorted(glob.glob(R("nn", "fig7_*.npz")))
    if runs:
        pk = {os.path.basename(f)[5:-4]: float(np.nanmax(np.load(f)["chi"])) for f in runs}
        rows.append(("7", "NN exploration trajectories", "χ ≈ 0.4 within 50 iterations; overshoot",
                     ", ".join(f"{k} {v:.2f}" for k, v in sorted(pk.items(), key=lambda x: -x[1]))))
    else:
        drop(7, "no results/nn/fig7_*.npz")
    if os.path.exists(R("nn_circled.json")):
        c = json.load(open(R("nn_circled.json")))
        rows.append(("8", "circled pulses", "similar χ; all exceed the energy budget by ≥ 2.6%, one by 59%",
                     "; ".join(f"{x['run'][5:]}: χ {x['chi']:.3f}, E/Emax {x['E']/25:.2f}" for x in c)))
        ft = [R("nn", f"fig9_pulse{j+1}.npz") for j in range(len(c))]
        if all(os.path.exists(f) for f in ft):
            s = []
            for j, f in enumerate(ft):
                d = np.load(f)
                s.append(f"{j+1}: χ {c[j]['chi']:.3f}→{d['chi'][-1]:.3f}, E/Emax {c[j]['E']/25:.2f}→{d['E'][-1]/25:.2f}")
            rows.append(("9", "after fine-tuning", "energy violation reduced; χ not always kept (pulse 2)", "; ".join(s)))
        else:
            drop(9, "results/nn/fig9_pulse*.npz missing")
    else:
        drop("8-9", "results/nn_circled.json missing (written by plot_nn.py fig7)")
    return rows


def table(cdir="campaign_v3"):
    rows = [("1", "schematic", "—", "redrawn (`figures/fig1.png`)"), fig2_row(), fig3_row()]
    rows += campaign_rows(cdir) + nn_rows()
    out = ["| Fig. | quantity | paper | this reproduction |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in (r for r in rows if r)]
    return "\n".join(out)


def campaign_arg(argv):
    """--campaign DIR, as results/<name>, <name>, or an absolute path inside results/."""
    if "--campaign" not in argv:
        return "campaign_v3"
    i = argv.index("--campaign")
    if i + 1 >= len(argv):
        sys.exit("summarize.py: --campaign needs a directory")
    d = argv[i + 1]
    full = d if os.path.isabs(d) else (os.path.join(ROOT, d) if os.path.isdir(os.path.join(ROOT, d)) else R(d))
    sub = os.path.relpath(os.path.normpath(full), R())
    if sub.startswith("..") or not os.path.isdir(R(sub)):
        sys.exit(f"summarize.py: campaign directory {d} not found under results/")
    return sub


if __name__ == "__main__":
    if "--readme" in sys.argv:
        sys.exit("summarize.py: --readme was removed (it also deleted the results notes in README.md); "
                 "copy the printed table into the README by hand")
    unknown = [a for a in sys.argv[1:] if a.startswith("--") and a != "--campaign"]
    if unknown:
        sys.exit(f"summarize.py: unknown option {unknown[0]}\n" + __doc__)
    print(table(campaign_arg(sys.argv)))
    for d in DROPPED:
        print("summarize.py: row left out:", d, file=sys.stderr)
