"""Retest of two model choices that were introduced to control the uncorrected model
(conductivities 1/eV too large, since fixed) and were not retested afterwards:
  * docs/deviations.md item 2: the bremsstrahlung cutoff T^4 / (T^4 + (200 eV)^4);
  * docs/deviations.md item 3: the artificial viscosity acting on the velocity jump minus its
    homologous part, in compressing zones only ("homologous"), against plain VNR ("plain").
The four combinations are run on four designs: the paper's fitted pulse, the initial ramp
and the optimised pulse on the Fig. 5 target (400 um, 9.02 ug), and the campaign's best
design (target 14). The Noh test of the viscosity alone is scripts/noh_check.py.

Questions and decision rules, written before the first run:
  Q1 Is the choice still needed? A combination FAILS if on any design the run does not
     reach t_stop, or any recorded temperature is non-finite or negative.
  Q2 Which combination is closest to the paper's Fig. 5? For the paper's fitted pulse:
     score = mean |ln(model / paper)| over eight quantities: yield, burn-averaged rhoR,
     time of peak neutron production, peak density at that time, electron temperature at
     the density peak, T_i, T_e and rho at r = 1 um. Lower is closer; scores within 0.02
     are a tie. Paper values: text for yield and rhoR, the rest from the digitised Fig. 5
     (results/gap_diag/paper_fig5_digitised.npz).
     Negative control: the uncorrected model (results/gap_diag/base.json) must score worse
     than all four combinations.
  Q3 Does the exact adjoint still match finite differences? For the paper's fitted pulse
     (as 500 bounded-pulse parameters): central FD of chi along the gradient, s = 1e-3,
     3e-3, 1e-2, divided by |grad|, must be within 1% of 1.

Usage: python scripts/patch_retest.py run COMBO     (hom_cut, hom_nocut, plain_cut, plain_nocut)
       python scripts/patch_retest.py adjoint COMBO
       python scripts/patch_retest.py table
Outputs: results/patch_retest/<combo>.json, <combo>_<design>_bang.npz, adjoint_<combo>.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np

import diffimplode.implosion as I
import diffimplode.physics as ph
from diffimplode.reference import gopalaswamy_knots, gopalaswamy_pulse

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "patch_retest")
COMBOS = {"hom_cut": (True, 200.0), "hom_nocut": (True, 1e-3),
          "plain_cut": (False, 200.0), "plain_nocut": (False, 1e-3),
          # added after the four runs above (post hoc): scan of the cutoff temperature, to see
          # whether the residual against Fig. 5 (shell 34% too cold, peak density 15% high) is
          # a matter of the cutoff level. Fitting this number to the figure is a calibration.
          "hom_cut100": (True, 100.0), "hom_cut400": (True, 400.0), "hom_cut800": (True, 800.0),
          "plain_cut400": (False, 400.0), "plain_cut800": (False, 800.0)}
QUANT = ("Y", "rhoR", "t_bang", "rho_peak_bang", "Te_at_peak", "Ti_1um", "Te_1um", "rho_1um")


def paper_values():
    d = np.load(os.path.join(ROOT, "results", "gap_diag", "paper_fig5_digitised.npz"))
    j = int(np.argmax(d["rho"]))
    at = lambda r, y, x: float(np.interp(x, r, y))
    tb = float(d["dYdt_1e16_per_ns_t"][np.argmax(d["dYdt_1e16_per_ns"])]) * 1e-9
    return dict(Y=1.93e15, rhoR=0.190, t_bang=tb, rho_peak_bang=float(d["rho"][j]),
                Te_at_peak=at(d["r_Te"], d["Te"], d["r_rho"][j]), Ti_1um=at(d["r_Ti"], d["Ti"], 1.0),
                Te_1um=at(d["r_Te"], d["Te"], 1.0), rho_1um=at(d["r_rho"], d["rho"], 1.0))


def score(res, ref):
    return float(np.mean([abs(np.log(res[k] / ref[k])) for k in QUANT]))


def designs():
    th_ramp = -1.0 * np.abs(np.linspace(-1, 1, 500))
    f5 = np.load(os.path.join(ROOT, "results", "gap_diag", "campaign_kfix_fig5", "target_00_theta.npz"))
    t14 = np.load(os.path.join(ROOT, "results", "campaign_v3", "target_14_theta.npz"))
    t, P = gopalaswamy_knots(2000)
    fig5 = dict(R_out=400e-4, M_ice=9.02e-6)
    return {"paper_fit": (fig5, (jnp.asarray(t), jnp.asarray(P)), 2.3e-9),
            "ramp": (fig5, I.bounded_pulse(jnp.asarray(th_ramp)), None),
            "opt_fig5": (fig5, I.bounded_pulse(jnp.asarray(f5["best_theta"])), float(f5["t_stop"])),
            "opt_t14": (dict(R_out=float(t14["R_out"]), M_ice=float(t14["M_ice"])),
                        I.bounded_pulse(jnp.asarray(t14["best_theta"])), float(t14["t_stop"]))}


def run_combo(name):
    hom, tcut = COMBOS[name]
    ph.BREMS_TCUT = tcut
    out = {}
    for dname, (tgt, pulse, t_stop) in designs().items():
        base = I.Config(**tgt, q_homologous=hom, n_t=150000)
        if t_stop is None:      # ramp: burn-weighted time + 0.45 ns, as the campaign does
            probe = base.with_(t_stop=float(pulse[0][-1]) + 1.5e-9)
            m = jax.jit(lambda: I.metrics(probe, pulse))()
            t_stop = float(m["t_burn"]) + 0.45e-9
        cfg = base.with_(t_stop=t_stop)
        h = I.run_history(cfg, pulse, n_rec=1000)
        s = I.burn_summary(h)
        fin = np.isfinite(h["Y"])
        Tall = np.concatenate([h["Te"][fin].ravel(), h["Ti"][fin].ravel()])
        tt = h["t"][fin]
        j = int(np.argmin(np.abs(tt - s["t_bang"])))
        r, rho, Te, Ti = h["r"][fin][j], h["rho"][fin][j], h["Te"][fin][j], h["Ti"][fin][j]
        rc = 0.5 * (r[1:] + r[:-1]) * 1e4
        jp = int(np.argmax(rho))
        res = dict(combo=name, design=dname, t_stop=t_stop, t_end=float(s["t_end"]),
                   finished=bool(s["t_end"] >= t_stop * (1 - 1e-9)), all_finite=bool(fin.all() and np.all(np.isfinite(Tall))),
                   T_min_eV=float(np.nanmin(Tall)), Ti_max_keV=float(np.nanmax(h["Ti"][fin])) / 1e3,
                   Y=float(s["Y"]), chi=float(s["chi"]), rhoR=float(s["rhoR"]), t_bang=float(s["t_bang"]),
                   rho_max=float(np.nanmax(h["rho"][fin])), rho_peak_bang=float(rho[jp]),
                   r_peak_um=float(rc[jp]), Te_at_peak=float(Te[jp]) / 1e3,
                   Ti_1um=float(np.interp(1.0, rc, Ti)) / 1e3, Te_1um=float(np.interp(1.0, rc, Te)) / 1e3,
                   rho_1um=float(np.interp(1.0, rc, rho)))
        res["ok"] = bool(res["finished"] and res["all_finite"] and res["T_min_eV"] >= 0)
        out[dname] = res
        np.savez(os.path.join(OUT, f"{name}_{dname}_bang.npz"), r=r, rho=rho, Te=Te, Ti=Ti, m=h["m"])
        print(json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"), indent=1)


def adjoint(name):
    hom, tcut = COMBOS[name]
    ph.BREMS_TCUT = tcut
    _, t_end = gopalaswamy_pulse(0.0)
    P_ref, _ = gopalaswamy_pulse(np.linspace(0, 1, 501)[:-1] * t_end)
    th = jnp.asarray(np.clip(np.arctanh(np.clip(2 * P_ref / I.P_PEAK - 1, -1 + 1e-12, 1 - 1e-12)), -5, 5))
    base = I.Config(q_homologous=hom)
    m = jax.jit(lambda t: I.metrics(base.with_(t_stop=4.5e-9, n_t=120000), I.bounded_pulse(t)))(th)
    cfg = base.with_(t_stop=float(m["t_burn"]) + 0.45e-9, n_t=int(2.0 * float(m["n_used"])))
    f = jax.jit(lambda t: I.metrics(cfg, I.bounded_pulse(t))["chi"])
    g = np.asarray(jax.jit(jax.grad(lambda t: I.metrics(cfg, I.bounded_pulse(t))["chi"]))(th))
    gn = float(np.linalg.norm(g))
    out = dict(combo=name, chi=float(f(th)), grad_norm=gn, finite=bool(np.all(np.isfinite(g))))
    if out["finite"]:
        d = jnp.asarray(g / gn)
        out["fd_over_norm"] = {str(s): (float(f(th + s * d)) - float(f(th - s * d))) / (2 * s) / gn
                               for s in (1e-3, 3e-3, 1e-2)}
        out["exact"] = bool(all(abs(v - 1) < 0.01 for v in out["fd_over_norm"].values()))
    json.dump(out, open(os.path.join(OUT, f"adjoint_{name}.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)


def table():
    ref = paper_values()
    print("paper:", {k: float(f"{v:.4g}") for k, v in ref.items()})
    base = json.load(open(os.path.join(ROOT, "results", "gap_diag", "base.json")))
    bb = np.load(os.path.join(ROOT, "results", "gap_diag", "base_bang.npz"))
    base["Te_at_peak"] = float(bb["Te"][np.argmax(bb["rho"])]) / 1e3
    print(f"negative control (uncorrected model): score {score(base, ref):.3f}")
    for name in COMBOS:
        f = os.path.join(OUT, name + ".json")
        if not os.path.exists(f):
            continue
        res = json.load(open(f))
        p = res["paper_fit"]
        line = f"{name:12s} Q1 {'ok  ' if all(r['ok'] for r in res.values()) else 'FAIL'} Q2 score {score(p, ref):.3f} | " + \
               " ".join(f"{k} {p[k]/ref[k]:.2f}" for k in QUANT)
        a = os.path.join(OUT, f"adjoint_{name}.json")
        if os.path.exists(a):
            aj = json.load(open(a))
            line += " | Q3 " + (",".join(f"{v:.4f}" for v in aj["fd_over_norm"].values()) if aj["finite"] else "non-finite")
        print(line)
        for dn, r in res.items():
            print(f"     {dn:10s} ok {r['ok']!s:5s} chi {r['chi']:.3f} Y {r['Y']:.3e} rhoR {r['rhoR']*1e3:.0f} bang {r['t_bang']*1e9:.2f} "
                  f"rho_max {r['rho_max']:.0f} T_min {r['T_min_eV']:.2e} eV Ti_max {r['Ti_max_keV']:.0f} keV")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"run": run_combo, "adjoint": adjoint}.get(sys.argv[1], lambda *_: table())(*sys.argv[2:3])
