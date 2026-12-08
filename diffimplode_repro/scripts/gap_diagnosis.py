"""Diagnostic: why did the model, before the conductivity fix, give 4.7x less
yield than the paper for the paper's own best pulse on the paper's best target (400 um,
7.76 ug in the text)?

Each variant changes ONE model choice (or a named pair) from the repository default as it was
before the units fix (BASE below, the uncorrected model; the current library default is the
variant kfix_paper_fli_off), runs
the paper's fitted pulse (Eqs. 18-19), and records the burn metrics and the hot-spot state
at bang time. Nothing here is used by any figure.

Reference values, read from the paper (text and Fig. 5, top right / bottom left; figure
values read by eye, about +-5%):
    Y 1.93e15, burn-averaged rhoR 190 mg/cm2, bang time 1.83 ns, rho_max ~715 g/cc at
    r ~21.3 um; at bang: Ti(1 um) ~13.2 keV, Ti(10 um) ~11.0, Te(1 um) ~7.6, Te(10 um) ~6.9,
    rho(1 um) ~45 g/cc; peak dY/dt ~6.2e25 /s.

Hypotheses, written before the first run:
    H1 viscosity form: the homologous-subtracted q (docs/deviations.md item 3) removes ion heating
       that the paper's plain VNR q supplies during convergence (paper has Ti/Te ~1.7).
    H2 zoning: the paper's Fig. 5 zone radii follow equal-mass gas zones (r ~ k^(1/3));
       this code uses mass-matched geometric zoning.
    H3 resolution: the yield is not converged at 43 + 77 zones.
    H4 gas fill density (not given in the paper).
    H5 flux limiters (value not given in the paper).
    H6 electron-ion equilibration / conduction coefficients (Coulomb logarithm choices).
    H7 bremsstrahlung treatment.
    H8 EOS: degeneracy and cold-binding terms, initial temperature.
Added after the baseline run, from inspecting its bang-time profile and the
vector data of the paper's Fig. 5 (results/gap_diag/paper_fig5_digitised.npz):
    H9  conductivity units: physics.kappa_e and kappa_i are 1/EV = 6.24e11 too large
        (they return n T[erg] tau / m, which needs one more factor EV to be erg/(cm s eV)).
        Variants "kfix*" multiply both by EV.
    H10 target and zoning: Fig. 5's initial node radii are 42 equal-mass gas zones out to
        R_in = 381.2 um and 78 equal-mass ice zones; its bang-time profile gives 0.1155 ug
        per ice zone (9.0 ug of ice at 0.25 g/cc) and 0.116 ug of gas (5.0e-4 g/cc). The
        text's 7.76 ug is the "stagnated mass". Variants "*paper*" use that target/zoning.
    H11 pulse: "--pulse paper" drives with the digitised optimised pulse of Fig. 5 (bottom
        left) in place of the fitted form of Eqs. 18-19.
A variant "explains the gap" only if Y is within 30% of 1.93e15 while rhoR, bang time and
rho_max stay within 10% of the paper AND the hot-spot temperatures move toward the figure.

Usage: python scripts/gap_diagnosis.py <variant> [...]   (or "list"; "table" prints results)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax.numpy as jnp
import numpy as np

import diffimplode.implosion as I
import diffimplode.physics as ph
from diffimplode.reference import gopalaswamy_knots

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "gap_diag")
# Config values of the pre-fix defaults, spelled out so the variants keep their meaning
# after the library defaults moved to the corrected model.
BASE = dict(R_out=400e-4, M_ice=7.76e-6, T0=0.1, t_stop=2.3e-9, n_t=60000, rho_gas=6e-4, n_gas=43,
            n_ice=77, zoning="matched", flux_lim_i=0.06, freeze=("flux_e_grad",))

KFIX = {"kappa_e": ph.EV, "kappa_i": ph.EV}
PAPER_CFG = dict(M_ice=9.02e-6, rho_gas=5.0e-4, n_gas=42, n_ice=78, zoning="equal", n_t=120000)

# name: (Config overrides, physics patches {function name: scale factor})
VARIANTS = {
    "base": ({}, {}),
    # H1
    "q_plain": (dict(q_homologous=False), {}),
    "q_plain_C1_0": (dict(q_homologous=False, C1q=0.0), {}),
    "q_plain_C2_1": (dict(q_homologous=False, C2q=1.0, C1q=0.1), {}),
    "q_homol_C2_4": (dict(C2q=4.0), {}),
    # H2
    "zone_equal": (dict(zoning="equal"), {}),
    "zone_equal_q_plain": (dict(zoning="equal", q_homologous=False), {}),
    # H3
    "res_x2": (dict(n_gas=86, n_ice=154, n_t=200000), {}),
    "res_half": (dict(n_gas=22, n_ice=38), {}),
    # H4
    "gas_3e-4": (dict(rho_gas=3e-4), {}),
    "gas_1.2e-3": (dict(rho_gas=1.2e-3), {}),
    "gas_3e-3": (dict(rho_gas=3e-3), {}),
    # H5
    "fl_0.03": (dict(flux_lim_e=0.03, flux_lim_i=0.03), {}),
    "fl_0.15": (dict(flux_lim_e=0.15, flux_lim_i=0.15), {}),
    "fl_off": (dict(flux_lim_e=1e6, flux_lim_i=1e6), {}),
    # H6
    "nu_half": ({}, {"nu_ei": 0.5}),
    "nu_x2": ({}, {"nu_ei": 2.0}),
    "kappa_e_half": ({}, {"kappa_e": 0.5}),
    "kappa_i_half": ({}, {"kappa_i": 0.5}),
    "cond_i_off": (dict(cond_i=False), {}),
    "cond_e_off": (dict(cond_e=False), {}),
    # H7
    "brems_off": (dict(brems=False), {}),
    # H8
    "T0_1eV": (dict(T0=1.0), {}),
    "no_binding": ({}, {"p_cold": 0.0}),
    # H9
    "kfix": ({}, KFIX),
    "kfix_q_plain": (dict(q_homologous=False), KFIX),
    "kfix_fl_0.03": (dict(flux_lim_e=0.03, flux_lim_i=0.03), KFIX),
    "kfix_fl_0.15": (dict(flux_lim_e=0.15, flux_lim_i=0.15), KFIX),
    "kfix_fl_off": (dict(flux_lim_e=1e6, flux_lim_i=1e6), KFIX),
    "kfix_brems_off": (dict(brems=False), KFIX),
    "kfix_brems_nocut": ({}, {**KFIX, "=BREMS_TCUT": 1e-3}),
    "kfix_T0_1eV": (dict(T0=1.0), KFIX),
    "kfix_res_x2": (dict(n_gas=86, n_ice=154, n_t=200000), KFIX),
    # H10 (with and without H9)
    "paper": (PAPER_CFG, {}),
    "kfix_paper": (PAPER_CFG, KFIX),
    "kfix_paper_q_plain": ({**PAPER_CFG, "q_homologous": False}, KFIX),
    "kfix_paper_matched": ({**PAPER_CFG, "zoning": "matched"}, KFIX),
    "kfix_paper_fl_0.03": ({**PAPER_CFG, "flux_lim_e": 0.03, "flux_lim_i": 0.03}, KFIX),
    "kfix_paper_fl_0.15": ({**PAPER_CFG, "flux_lim_e": 0.15, "flux_lim_i": 0.15}, KFIX),
    "kfix_paper_fl_off": ({**PAPER_CFG, "flux_lim_e": 1e6, "flux_lim_i": 1e6}, KFIX),
    "kfix_paper_brems_off": ({**PAPER_CFG, "brems": False}, KFIX),
    "kfix_paper_brems_nocut": (PAPER_CFG, {**KFIX, "=BREMS_TCUT": 1e-3}),
    "kfix_paper_T0_1eV": ({**PAPER_CFG, "T0": 1.0}, KFIX),
    "kfix_paper_res_x2": ({**PAPER_CFG, "n_gas": 84, "n_ice": 156, "n_t": 300000}, KFIX),
    "kfix_paper_fli_off": ({**PAPER_CFG, "flux_lim_i": 1e6}, KFIX),
    "kfix_paper_fle_off": ({**PAPER_CFG, "flux_lim_e": 1e6}, KFIX),
    "kfix_paper_fl_0.3": ({**PAPER_CFG, "flux_lim_e": 0.3, "flux_lim_i": 0.3}, KFIX),
    "kfix_paper_fli_0.3": ({**PAPER_CFG, "flux_lim_i": 0.3}, KFIX),
    "kfix_paper_fli_1": ({**PAPER_CFG, "flux_lim_i": 1.0}, KFIX),
    "kfix_paper_nu_x3": (PAPER_CFG, {**KFIX, "nu_ei": 3.0}),
    "kfix_paper_cond_i_off": ({**PAPER_CFG, "cond_i": False}, KFIX),
    "kfix_paper_fli_off_q_plain": ({**PAPER_CFG, "flux_lim_i": 1e6, "q_homologous": False}, KFIX),
    "kfix_paper_fli_off_brems_nocut": ({**PAPER_CFG, "flux_lim_i": 1e6}, {**KFIX, "=BREMS_TCUT": 1e-3}),
    "kfix_paper_fli_off_fle_0.15": ({**PAPER_CFG, "flux_lim_i": 1e6, "flux_lim_e": 0.15}, KFIX),
    "kfix_paper_fli_off_fle_0.3": ({**PAPER_CFG, "flux_lim_i": 1e6, "flux_lim_e": 0.3}, KFIX),
    "kfix_paper_fli_off_res_x2": ({**PAPER_CFG, "flux_lim_i": 1e6, "n_gas": 84, "n_ice": 156, "n_t": 300000}, KFIX),
    "kfix_paper_fli_off_matched": ({**PAPER_CFG, "flux_lim_i": 1e6, "zoning": "matched"}, KFIX),
    "kfix_paper_fli_off_M776": ({**PAPER_CFG, "flux_lim_i": 1e6, "M_ice": 7.76e-6}, KFIX),
    "kfix_default_fli_off": (dict(flux_lim_i=1e6), KFIX),
    "kfix_paper_M776": ({**PAPER_CFG, "M_ice": 7.76e-6}, KFIX),
}


def apply_patches(patches):
    for name, s in patches.items():
        if name.startswith("="):
            setattr(ph, name[1:], s)
            continue
        f = getattr(ph, name)
        setattr(ph, name, (lambda f, s: (lambda *a, **k: s * f(*a, **k)))(f, s))


def at_radius(rc, y, r_um):
    return float(np.interp(r_um * 1e-4, rc, y))


def paper_pulse_knots():
    d = np.load(os.path.join(OUT, "paper_fig5_digitised.npz"))
    t, P = d["pulse_t_ns"], d["pulse_P_TW"]
    t = np.maximum.accumulate(t + 1e-9 * np.arange(len(t)))      # strictly increasing
    return np.append(t, t[-1] + 1e-6) * 1e-9, np.append(P, 0.0)


def run_variant(name, pulse_kind="fit"):
    over, patches = VARIANTS[name]
    patches = dict(patches)
    # physics.py carries the factor EV since the units fix; the variants above are written
    # relative to the old (uncorrected) model, so divide it back out. KFIX then nets to 1.
    for k in ("kappa_e", "kappa_i"):
        patches[k] = patches.get(k, 1.0) / ph.EV
    apply_patches(patches)
    cfg = I.Config(**{**BASE, **over})
    t, P = gopalaswamy_knots(2000) if pulse_kind == "fit" else paper_pulse_knots()
    if pulse_kind != "fit":
        name = name + "@paperpulse"
    h = I.run_history(cfg, (jnp.asarray(t), jnp.asarray(P)), n_rec=800)
    s = I.burn_summary(h)
    ok = np.isfinite(h["Y"])
    tt = h["t"][ok]
    j = int(np.argmin(np.abs(tt - s["t_bang"])))
    r, rho, Te, Ti = h["r"][ok][j], h["rho"][ok][j], h["Te"][ok][j], h["Ti"][ok][j]
    rc = 0.5 * (r[1:] + r[:-1])
    jp = int(np.argmax(rho))
    yz = h["ydot_z"][ok][j]
    half = s["ydot"] >= 0.5 * s["ydot"].max()
    fwhm = float(s["t_mid"][half][-1] - s["t_mid"][half][0])
    res = dict(
        variant=name, t_end=float(s["t_end"]), t_stop=cfg.t_stop,
        Y=float(s["Y"]), chi=s["chi"], rhoR=float(s["rhoR"]), t_bang=float(s["t_bang"]),
        rho_max=float(np.nanmax(h["rho"][ok])), ydot_peak=float(s["ydot"].max()), fwhm=fwhm,
        Ti_1um=at_radius(rc, Ti, 1.0) / 1e3, Ti_10um=at_radius(rc, Ti, 10.0) / 1e3,
        Te_1um=at_radius(rc, Te, 1.0) / 1e3, Te_10um=at_radius(rc, Te, 10.0) / 1e3,
        rho_1um=at_radius(rc, rho, 1.0), r_rhopeak_um=float(rc[jp] * 1e4), rho_peak_bang=float(rho[jp]),
        Ti_burn=float(np.sum(yz * Ti) / np.sum(yz)) / 1e3,
        m_inside_peak_ug=float(np.sum(h["m"][:jp]) * 1e6),
        m_gas_ug=float(np.sum(h["m"][:cfg.n_gas]) * 1e6),
        r_interface_um=float(r[cfg.n_gas] * 1e4),
    )
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
    np.savez(os.path.join(OUT, name + "_bang.npz"), r=r, rho=rho, Te=Te, Ti=Ti, m=h["m"],
             t_mid=s["t_mid"], ydot=s["ydot"])
    return res


PAPER = dict(variant="PAPER", Y=1.93e15, chi=0.527, rhoR=0.190, t_bang=1.83e-9, rho_max=715.0,
             ydot_peak=6.2e25, Ti_1um=13.2, Ti_10um=11.0, Te_1um=7.6, Te_10um=6.9, rho_1um=45.0,
             r_rhopeak_um=21.3)


def table():
    rows = [PAPER]
    for name in [n + sfx for sfx in ("", "@paperpulse") for n in VARIANTS]:
        f = os.path.join(OUT, name + ".json")
        if os.path.exists(f):
            rows.append(json.load(open(f)))
    print(f"{'variant':34s} {'Y/1e15':>7s} {'chi':>6s} {'rhoR':>5s} {'bang':>5s} {'rhomx':>6s} "
          f"{'Ti1':>5s} {'Ti10':>5s} {'Te1':>5s} {'Te10':>5s} {'rho1':>5s} {'Rpk':>5s} {'fwhm':>5s} {'done':>4s}")
    for r in rows:
        g = lambda k, sc=1.0: (f"{r[k]*sc:.3g}" if k in r else "-")
        done = "-" if "t_end" not in r else ("ok" if r["t_end"] >= r["t_stop"] * (1 - 1e-9) else "CUT")
        print(f"{r['variant']:34s} {g('Y',1e-15):>7s} {g('chi'):>6s} {g('rhoR',1e3):>5s} {g('t_bang',1e9):>5s} "
              f"{g('rho_max'):>6s} {g('Ti_1um'):>5s} {g('Ti_10um'):>5s} {g('Te_1um'):>5s} {g('Te_10um'):>5s} "
              f"{g('rho_1um'):>5s} {g('r_rhopeak_um'):>5s} {g('fwhm',1e12):>5s} {done:>4s}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "list":
        print("\n".join(VARIANTS))
    elif args[0] == "table":
        table()
    else:
        kind = "fit"
        if "--pulse" in args:
            kind = args[args.index("--pulse") + 1]
            args = [a for a in args if a not in ("--pulse", kind)]
        for a in args:      # one variant per process when it carries physics patches
            r = run_variant(a, kind)
            print(json.dumps(r))
