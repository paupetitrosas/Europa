"""Cross-evaluation, checks and figure for scripts/objective_study.py (docs/objective-study.md).

For each run, the final design is the stage-4 result (<tag>_stage4.npz). It is re-evaluated
with the stage-4 settings (T0 = 0.1 eV, 43 + 77 zones) and t_stop = burn-weighted time +
0.45 ns * s, and again with t_stop extended by 0.3 ns * s (check G3 of objective_study.py).
Every design is scored on all three objectives, which gives the loss table of Q1:
    L(A|B) = 1 - score_A(design optimised for B) / score_A(design optimised for A).

Pulse descriptors. `length_ns` and `tau_E` (energy-weighted mean time divided by the pulse
length) are the ones named in objective_study.py before the runs. Both include the part of
the pulse after t_stop, which the simulation never sees. The others were added after the
first look at the results and use only the simulated part, with time measured back from the
burn-weighted time t_burn:
    E_burn_frac, E_stop_frac   fraction of the pulse energy delivered before t_burn, t_stop;
    lead_1, lead_50            time before t_burn at which 1% and 50% of the energy delivered
                               before t_stop has arrived (ns);
    P_foot                     power 2 ns * s before t_burn (TW), None if the pulse has not
                               started by then.

Usage: python scripts/summarize_objective_study.py [--plot-only | --resolution | --timestep]
Writes results/objective_study/summary.json, results/objective_study/summary.md and
figures/objective_study_pulses.png. Runs whose files are missing are skipped.
--resolution and --timestep (after the default run) write resolution.* and timestep.*.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import diffimplode.objectives as O
import objective_study as S

RUNS = [(o, sc, init) for sc, inits in (("full", ("ramp", "flat")), ("tenth", ("ramp",)))
        for init in inits for o in O.OBJECTIVES]
NAME = dict(chi="χ", egas="fuel energy", rhor="areal density")
COLOR = dict(chi="#257de0", egas="#f47230", rhor="#00b894")      # validated: dataviz palette slots 1-3
STAGE4 = dict(T0=0.1, n_gas=43, n_ice=77)
SPREAD_KEYS = ("chi", "Y", "E_gas", "rhoR_max", "CR", "v_imp")
PULSE_KEYS = ("length_ns", "tau_E", "E_burn_frac", "E_stop_frac", "lead_1", "lead_50")


def tag(obj, scale, init):
    return f"{obj}_{scale}" + ("" if init == "ramp" else f"_{init}")


def pulse_shape(theta, s, t_burn, t_stop):
    t, P = [np.asarray(a) for a in O.scaled_pulse(jnp.asarray(theta), s)]
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    E_stop = np.interp(t_stop, t, E)
    lead = lambda f: float((t_burn - np.interp(f * E_stop, E, t)) * 1e9)
    t_foot = t_burn - 2e-9 * s
    return dict(t_ns=(t * 1e9).tolist(), P_TW=P.tolist(), length_ns=float(t[-1] * 1e9),
                tau_E=float(np.trapezoid(t * P, t) / E[-1] / t[-1]), energy_kJ=float(E[-1] * 1e9),
                peak_TW=float(P.max()), E_burn_frac=float(np.interp(t_burn, t, E) / E[-1]),
                E_stop_frac=float(E_stop / E[-1]), lead_1=lead(0.01), lead_50=lead(0.5),
                P_foot=float(np.interp(t_foot, t, P)) if t_foot > 0 else None)


def evaluate_design(theta, s):
    pulse_end = float(O.scaled_pulse(jnp.asarray(theta), s)[0][-1])
    m = S.evaluate(theta, s, pulse_end + 1.5e-9 * s, **STAGE4)
    t_stop = m["t_burn"] + 0.45e-9 * s
    m = S.evaluate(theta, s, t_stop, **STAGE4)
    m2 = S.evaluate(theta, s, t_stop + 0.3e-9 * s, **STAGE4)
    for mm, ts in ((m, t_stop), (m2, t_stop + 0.3e-9 * s)):
        assert mm["t_end"] >= ts * (1 - 1e-9) and mm["n_used"] < 60000
    g3 = {k: abs(m2[k] / m[k] - 1) for k in ("E_gas", "rhoR_max", "CR")}
    return m, g3, t_stop


def main():
    ref = json.load(open(S.REF_JSON))
    out = dict(reference=ref, designs={})
    for obj, scale, init in RUNS:
        tg = tag(obj, scale, init)
        if not os.path.exists(os.path.join(S.OUT, tg + "_stage4.npz")):
            print("skipped (no files):", tg)
            continue
        s = S.SCALES[scale]
        theta = np.load(os.path.join(S.OUT, tg + "_stage4.npz"))["theta"]
        m, g3, t_stop = evaluate_design(theta, s)
        log = [json.loads(l) for l in open(os.path.join(S.OUT, tg + ".jsonl"))]
        d = dict(objective=obj, scale=scale, init=init, s=s, t_stop=t_stop, metrics=m, g3=g3,
                 scores={o: float(O.score(m, o, ref[scale])) for o in O.OBJECTIVES},
                 pulse=pulse_shape(theta, s, m["t_burn"], t_stop), n_evals=len(log), wall_s=log[-1]["wall"],
                 best_logged_score=max(r["score"] for r in log if r["stage"] == 4))
        out["designs"][tg] = d
        print(tg, "scores", {k: round(v, 4) for k, v in d["scores"].items()},
              "G3", {k: f"{v:.1e}" for k, v in g3.items()}, flush=True)

    D = out["designs"]
    lines = []
    for scale in ["full", "tenth"]:
        s = S.SCALES[scale]
        own = {o: D[tag(o, scale, "ramp")]["scores"][o] for o in O.OBJECTIVES}
        loss = {a: {b: 1 - D[tag(b, scale, "ramp")]["scores"][a] / own[a] for b in O.OBJECTIVES}
                for a in O.OBJECTIVES}
        out.setdefault("loss", {})[scale] = loss
        E_kJ = 25.0 * s ** 3
        rows = [(o, init) for o in O.OBJECTIVES for init in ("ramp", "flat") if tag(o, scale, init) in D]
        label = lambda o, init: NAME[o] + (" (flat start)" if init == "flat" else "")
        lines += [f"### {scale} ({E_kJ:.1f} kJ, {25.0 * s * s:.1f} TW peak)", "",
                  "| design optimised for | χ | yield | peak ρR (mg/cm²) | fuel energy (J) | % of laser energy | CR | shell speed (km/s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for o, init in rows:
            m = D[tag(o, scale, init)]["metrics"]
            lines.append(f"| {label(o, init)} | {m['chi']:.3f} | {m['Y']:.2e} | {m['rhoR_max']*1e3:.0f} | "
                         f"{m['E_gas']/1e7:.1f} | {m['E_gas']/1e7/(E_kJ*1e3)*100:.2f} | {m['CR']:.1f} | {m['v_imp']/1e5:.0f} |")
        lines += ["", "Pulse. Times are measured back from the burn-weighted time.", "",
                  "| design optimised for | 1% of the energy delivered (ns before) | 50% (ns before) | energy before the burn-weighted time (%) | energy before the end of the simulation (%) | "
                  f"power {2*s:.2f} ns before (TW) | pulse length (ns) | τ_E |", "|---|---|---|---|---|---|---|---|"]
        for o, init in rows:
            p = D[tag(o, scale, init)]["pulse"]
            foot = "pulse not started" if p["P_foot"] is None else f"{p['P_foot']:.4f}"
            lines.append(f"| {label(o, init)} | {p['lead_1']:.2f} | {p['lead_50']:.2f} | {100*p['E_burn_frac']:.0f} | "
                         f"{100*p['E_stop_frac']:.0f} | {foot} | {p['length_ns']:.2f} | {p['tau_E']:.3f} |")
        lines += ["", "Loss L(A|B), in %: rows A (the objective scored), columns B (the objective the design was optimised for).", "",
                  "| scored on \\ optimised for | " + " | ".join(NAME[b] for b in O.OBJECTIVES) + " |", "|---|---|---|---|"]
        for a in O.OBJECTIVES:
            lines.append(f"| {NAME[a]} | " + " | ".join(f"{100*loss[a][b]:.1f}" for b in O.OBJECTIVES) + " |")
        lines.append("")

    spread = {}
    for o in O.OBJECTIVES:
        if tag(o, "full", "flat") not in D:
            continue
        a, b = D[tag(o, "full", "ramp")], D[tag(o, "full", "flat")]
        sp = {k: abs(b["metrics"][k] / a["metrics"][k] - 1) for k in SPREAD_KEYS}
        sp.update({k: abs(b["pulse"][k] / a["pulse"][k] - 1) for k in PULSE_KEYS})
        sp.update({"score_" + o2: abs(b["scores"][o2] / a["scores"][o2] - 1) for o2 in O.OBJECTIVES})
        spread[o] = sp
    a = D["chi_full"]
    out["checks"] = dict(G1_chi_full=a["metrics"]["chi"], G1_reference=ref["full"]["chi"],
                         G1_rel=a["metrics"]["chi"] / ref["full"]["chi"] - 1, G2_spread=spread["chi"],
                         spread_by_objective=spread,
                         G3_max=max(max(d["g3"].values()) for d in D.values()))
    lines += ["### Checks", "", f"- G1: χ of the χ run at full scale {a['metrics']['chi']:.4f}, existing campaign run "
              f"{ref['full']['chi']:.4f} ({100*out['checks']['G1_rel']:+.2f}%)."]
    for o, sp in spread.items():
        lines.append(f"- {'G2: s' if o == 'chi' else 'S'}pread between the two {NAME[o]} runs at full scale (ramp and flat start): "
                     + ", ".join(f"{k} {100*v:.2f}%" for k, v in sp.items()) + ".")
    lines += [f"- G3: largest change of E_gas, ρR_max or CR when t_stop is extended: {100*out['checks']['G3_max']:.3f}%.", ""]
    json.dump(out, open(os.path.join(S.OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(S.OUT, "summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
    plot(out)


LEVELS = [("1", 1, 1.0, 60000), ("1, time step / 4", 1, 0.25, 240000), ("2", 2, 0.25, 480000),
          ("4", 4, 0.0625, 1000000), ("8", 8, 0.0625, 2000000)]      # name, zones x, dt_max x, n_t


def resolution():
    """Check R1 (added after the runs). Every final design and the reference design are
    re-evaluated with 2, 4 and 8 times as many zones and a smaller cap on the time step,
    with t_stop unchanged. Scores at each level are normalised by the reference design
    evaluated at that level. Designs continued at twice the zones (`run --refine 2`, tag
    <objective>_full_refined) are included when their files exist.
    Writes results/objective_study/resolution.json and resolution.md."""
    summ = json.load(open(os.path.join(S.OUT, "summary.json")))
    refd = np.load(S.REF_THETA)
    designs = {tg: dict(objective=d["objective"], scale=d["scale"], s=d["s"], t_stop=d["t_stop"],
                        label=NAME[d["objective"]] + (" (flat start)" if d["init"] == "flat" else ""),
                        theta=np.load(os.path.join(S.OUT, tg + "_stage4.npz"))["theta"])
               for tg, d in summ["designs"].items()}
    fine = dict(T0=0.1, n_gas=86, n_ice=154, dt_max=2.5e-13)
    for o in O.OBJECTIVES:
        path = os.path.join(S.OUT, f"{o}_full_refined_stage5.npz")
        if os.path.exists(path):
            theta = np.load(path)["theta"]
            pulse_end = float(O.scaled_pulse(jnp.asarray(theta), 1.0)[0][-1])
            m = S.evaluate(theta, 1.0, pulse_end + 1.5e-9, n_t=480000, **fine)
            designs[f"{o}_full_refined"] = dict(objective=o, scale="full", s=1.0, t_stop=m["t_burn"] + 0.45e-9,
                                                label=NAME[o] + " (continued at zones × 2)", theta=theta)
    out = dict(levels={}, designs={tg: {k: v for k, v in d.items() if k != "theta"} for tg, d in designs.items()})
    for name, mult, dtf, n_t in LEVELS:
        kw = dict(T0=0.1, n_gas=43 * mult, n_ice=77 * mult, dt_max=1e-12 * dtf)
        lev = dict(reference={}, designs={}, loss={})
        for scale, s in S.SCALES.items():
            m = S.evaluate(refd["best_theta"], s, float(refd["t_stop"]) * s, n_t=n_t, **kw)
            assert m["t_end"] >= float(refd["t_stop"]) * s * (1 - 1e-9) and m["n_used"] < n_t, (name, scale, m)
            lev["reference"][scale] = m
        for tg, d in designs.items():
            m = S.evaluate(d["theta"], d["s"], d["t_stop"], n_t=n_t, **kw)
            assert m["t_end"] >= d["t_stop"] * (1 - 1e-9) and m["n_used"] < n_t, (name, tg, m)
            lev["designs"][tg] = dict(metrics=m, scores={o: float(O.score(m, o, lev["reference"][d["scale"]]))
                                                         for o in O.OBJECTIVES})
            print(name, tg, "n_used", int(m["n_used"]), {k: f"{m[k]:.4g}" for k in ("chi", "E_gas", "rhoR_max", "CR")}, flush=True)
        sets = [("full", "full", "{}_full"), ("tenth", "tenth", "{}_tenth")]
        if all(f"{o}_full_refined" in designs for o in O.OBJECTIVES):
            sets.append(("full, continued at zones × 2", "full", "{}_full_refined"))
        for key, scale, pat in sets:
            sc = {o: lev["designs"][pat.format(o)]["scores"] for o in O.OBJECTIVES}
            lev["loss"][key] = {a: {b: 1 - sc[b][a] / sc[a][a] for b in O.OBJECTIVES} for a in O.OBJECTIVES}
        out["levels"][name] = lev
    json.dump(out, open(os.path.join(S.OUT, "resolution.json"), "w"), indent=1)
    resolution_tables(out)


def resolution_tables(out):
    names = list(out["levels"])
    L = out["levels"]
    lines = []
    for scale in S.SCALES:
        lines += [f"### {scale}: metrics against the number of zones", "",
                  "| design optimised for | quantity | " + " | ".join(f"zones × {n}" for n in names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for tg, d in out["designs"].items():
            if d["scale"] != scale:
                continue
            for q, f, u in (("chi", 1.0, "χ"), ("E_gas", 1e-7, "fuel energy (J)"), ("rhoR_max", 1e3, "peak ρR (mg/cm²)"),
                            ("CR", 1.0, "CR"), ("v_imp", 1e-5, "shell speed (km/s)")):
                lines.append(f"| {d['label']} | {u} | " + " | ".join(f"{L[n]['designs'][tg]['metrics'][q]*f:.4g}" for n in names) + " |")
        lines.append("")
    for key in L[names[0]]["loss"]:
        lines += [f"### {key}: loss L(A|B) in % against the number of zones", "",
                  "| scored on A | optimised for B | " + " | ".join(f"zones × {n}" for n in names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for a in O.OBJECTIVES:
            for b in O.OBJECTIVES:
                if a != b:
                    lines.append(f"| {NAME[a]} | {NAME[b]} | " + " | ".join(f"{100*L[n]['loss'][key][a][b]:.1f}" for n in names) + " |")
        lines.append("")
    open(os.path.join(S.OUT, "resolution.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


def timestep():
    """Check R2 (added after the runs): the fuel energy and chi of the full-scale chi and
    fuel-energy designs against the cap on the time step, and of the fuel-energy design with
    the spike in its first knot removed (theta[0] set to theta[1]; the pulse is otherwise
    the same up to the 0.1% change of its time axis that keeps the energy at 25 kJ).
    Writes results/objective_study/timestep.json and timestep.md."""
    summ = json.load(open(os.path.join(S.OUT, "summary.json")))["designs"]
    res = json.load(open(os.path.join(S.OUT, "resolution.json")))["designs"]
    load = lambda name: np.load(os.path.join(S.OUT, name))["theta"]
    no_spike = load("egas_full_stage4.npz").copy()
    no_spike[0] = no_spike[1]
    cases = [("χ", load("chi_full_stage4.npz"), summ["chi_full"]["t_stop"], 1),
             ("fuel energy", load("egas_full_stage4.npz"), summ["egas_full"]["t_stop"], 1),
             ("fuel energy, first knot set to the second", no_spike, summ["egas_full"]["t_stop"], 1),
             ("fuel energy (continued at zones × 2)", load("egas_full_refined_stage5.npz"),
              res["egas_full_refined"]["t_stop"], 2)]
    caps = [(1.0, 60000), (0.25, 240000), (0.0625, 1000000), (0.015625, 3000000)]
    rows = []
    for label, theta, t_stop, mult in cases:
        first = [float(x) for x in np.asarray(O.scaled_pulse(jnp.asarray(theta), 1.0)[1])[:2]]
        for cap, n_t in caps:
            if mult == 2 and cap == 1.0:
                continue        # the first step fails at twice the zones with a 1 ps cap
            m = S.evaluate(theta, 1.0, t_stop, n_t=n_t * mult, T0=0.1, n_gas=43 * mult, n_ice=77 * mult,
                           dt_max=1e-12 * cap)
            assert m["t_end"] >= t_stop * (1 - 1e-9) and m["n_used"] < n_t * mult, (label, cap, m)
            rows.append(dict(design=label, zones=mult, cap_ps=cap, first_knots_TW=first, **m))
            print(label, mult, cap, f"E_gas {m['E_gas']/1e7:.2f} J, chi {m['chi']:.4f}", flush=True)
    json.dump(rows, open(os.path.join(S.OUT, "timestep.json"), "w"), indent=1)
    lines = ["Fuel energy and χ at full scale against the cap on the time step.", "",
             "| design | first two knots (TW) | zones | cap (ps) | fuel energy (J) | χ |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['design']} | {r['first_knots_TW'][0]:.2f}, {r['first_knots_TW'][1]:.2f} | × {r['zones']} | "
              f"{r['cap_ps']:g} | {r['E_gas']/1e7:.2f} | {r['chi']:.4f} |" for r in rows]
    open(os.path.join(S.OUT, "timestep.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(out):
    """Power against time before the burn-weighted time, on linear (top) and logarithmic
    (bottom) axes. Each line ends at t_stop, the end of the simulation."""
    D = out["designs"]
    ink, muted = "#191919", "#666666"
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), sharex="col",
                             gridspec_kw=dict(height_ratios=[1, 1.25]))
    for col, scale in enumerate(["full", "tenth"]):
        s = S.SCALES[scale]
        x_min = 0.0
        for row in (0, 1):
            ax = axes[row, col]
            for init in ("flat", "ramp"):
                for o in O.OBJECTIVES:
                    d = D.get(tag(o, scale, init))
                    if d is None:
                        continue
                    t, P = np.array(d["pulse"]["t_ns"]), np.array(d["pulse"]["P_TW"])
                    t_burn, t_stop = d["metrics"]["t_burn"] * 1e9, d["t_stop"] * 1e9
                    tt = np.append(t[t < t_stop], t_stop)
                    PP = np.append(P[t < t_stop], np.interp(t_stop, t, P))
                    x_min = min(x_min, -t_burn)
                    if init == "ramp":
                        ax.plot(tt - t_burn, PP, color=COLOR[o], lw=1.8, label=NAME[o])
                    else:
                        ax.plot(tt - t_burn, PP, color=COLOR[o], lw=1.0, ls=(0, (4, 2)))
            ax.axvline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
            ax.grid(True, axis="y", color="#e8e8e8", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#b0b0b0")
            ax.tick_params(colors=muted, labelsize=8)
            if row == 0:
                ax.set_ylim(0, 25.0 * s * s * 1.12)
                ax.set_title(f"{25.0 * s**3:.1f} kJ, R = {400 * s:.0f} µm", fontsize=10, loc="left", color=ink)
            else:
                ax.set_yscale("log")
                ax.set_ylim(4e-4 * s * s, 25.0 * s * s * 2.5)
                ax.set_xlabel("time relative to the burn-weighted time (ns)", color=muted, fontsize=9)
        axes[1, col].set_xlim(x_min * 1.02, 0.52 * s)
        axes[0, col].annotate("burn-weighted time", xy=(0.0, 25.0 * s * s * 1.12), xytext=(-4, -2),
                              textcoords="offset points", ha="right", va="top", fontsize=7.5, color=muted)
    axes[0, 0].set_ylabel("laser power (TW)", color=muted, fontsize=9)
    axes[1, 0].set_ylabel("laser power (TW), log scale", color=muted, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=muted, lw=1.0, ls=(0, (4, 2))))
    labels.append("the same, from a second start")
    axes[0, 0].legend(handles, labels, title="pulse optimised for", fontsize=8, title_fontsize=8,
                      frameon=False, loc="upper left", labelcolor=ink, alignment="left")
    fig.tight_layout()
    fig.savefig(os.path.join(S.ROOT, "figures", "objective_study_pulses.png"), dpi=200)
    print("saved figures/objective_study_pulses.png")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(json.load(open(os.path.join(S.OUT, "summary.json"))))
    elif "--resolution" in sys.argv:
        resolution()
    elif "--timestep" in sys.argv:
        timestep()
    else:
        main()
