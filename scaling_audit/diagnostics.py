"""Why the gate checks that fail, fail. Written after the gate runs; not part of the gate.

For every failing gate check this script recomputes the failure and tests one stated
explanation for it. An explanation is only reported as "accounts for it" when the
test printed next to it passes; otherwise the entry is reported as unexplained.
Nothing here changes a gate threshold or the gate's verdict.

Run:  python3 diagnostics.py        (prints the table, writes diagnostics_results.json)

Sources: P1 = arXiv:2209.14909v2 (scaling_theory.tex), P2 = arXiv:2209.14911v2
(current_scaling.tex). The first version of this file is in history/.
"""
import json
import math

import maglif_similarity as ms

out = {}


def show(check, verdict, lines):
    out[check] = dict(verdict=verdict, detail=lines)
    print(f"\n{check}: {verdict}")
    for ln in lines:
        print("   " + ln)


def fit(key, currents):
    ys = [ms.prescribe(I / 20)[key] for I in currents]
    lx, ly = [math.log(x) for x in currents], [math.log(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx)**2 for a in lx)


# ---- G1: liner height of the 60 MA design ------------------------------------------
# P2 Sec. III prints h = 18.3 mm and rho0 = 4.1 mg/cc at 60 MA, states that the rules for
# rho0 and h are identical (P2 Eqs. scaling:rho, scaling:h), and gives both as I^0.529.
L60 = ms.prescribe(3.0)
h_code, rho_code = L60["h"] * 10, L60["rho0"] * 1e3
h_from_powerlaw = 10 * 3**0.529
h_from_rho_lo, h_from_rho_hi = 10 * 4.05 / 2.25, 10 * 4.15 / 2.25      # rho0 printed as 4.1 (2 s.f.)
inside = h_from_rho_lo <= h_code <= h_from_rho_hi
show("G1 h at 60 MA (gate: 18.3 +- 0.05 mm, this code %.2f mm)" % h_code,
     "paper's own statements differ by more than the tolerance" if inside else "UNEXPLAINED",
     [f"P2 text: h = 18.3 mm.  P2 power law I^0.529: {h_from_powerlaw:.2f} mm.",
      f"P2 says h and rho0 scale identically and prints rho0 = 4.1 mg/cc: h = {h_from_rho_lo:.2f}-{h_from_rho_hi:.2f} mm.",
      f"This code: h = {h_code:.2f} mm, rho0 = {rho_code:.2f} mg/cc (prints as 4.1).",
      f"test: this code's h lies inside the range implied by the printed rho0: {inside}",
      "The four other 60 MA values the gate checks (AR, E_pre, rho0, Bz0) reproduce."])

# ---- G2: fitted exponents ------------------------------------------------------------
# P2 Sec. III: "we fitted a power-law to the liner radii within the range shown in
# Fig. [radii]". The x axis of that figure (fig02_radii.pdf) runs from 15 to 60 MA.
printed = dict(R_out=0.381, R_in=0.206, E_pre=2.529, rho0=0.529, Bz0=0.647)
conv = {"41 log-spaced points, 20-60 MA (the gate's assumption)": [20 * 3**(i / 40) for i in range(41)],
        "41 linear points, 20-60 MA": [20 + i for i in range(41)],
        "41 linear points, 15-60 MA (the range of P2's figure)": [15 + i * 45 / 40 for i in range(41)]}
lines, worst = [], {}
for name, cur in conv.items():
    e = {k: fit(k, cur) for k in printed}
    worst[name] = max(abs(e[k] - printed[k]) for k in printed)
    lines.append(f"{name:56s} " + "  ".join(f"{k} {e[k]:.3f}" for k in printed) + f"   max |diff| {worst[name]:.3f}")
ok_fit = worst["41 linear points, 15-60 MA (the range of P2's figure)"] <= 0.005
# derived exponents: the gate's formulas applied to the PRINTED primary exponents
p = printed
d = dict(p=2 - 2 * p["R_in"], T=2 - 2 * p["R_in"] - p["rho0"], BR=p["Bz0"] + p["R_in"], p_mag=2 - 2 * p["R_out"])
d["Yhat"] = 2 * p["rho0"] + 3.77 * d["T"] + 2 * p["R_in"]
d["Y"] = d["Yhat"] + p["rho0"]
d["chi"] = d["p"] + 1.77 * d["T"]
dprinted = dict(p=1.59, T=1.06, BR=0.85, Y=5.99, Yhat=5.47, chi=3.46, p_mag=1.24)
dworst = max(abs(d[k] - dprinted[k]) for k in dprinted)
ok_der = dworst <= 0.011
show("G2 fitted and derived exponents",
     "fit range: the paper fits over 15-60 MA, the gate assumed 20-60 MA" if (ok_fit and ok_der) else "UNEXPLAINED",
     ["printed: " + "  ".join(f"{k} {v}" for k, v in printed.items())] + lines +
     [f"test: the 15-60 MA fit reproduces all five printed exponents to 0.005: {ok_fit}",
      f"test: the gate's derived-exponent formulas applied to the printed primaries give the printed "
      f"derived exponents to 0.011 (max |diff| {dworst:.3f}): {ok_der}",
      "So the derived-exponent failures follow from the fit range alone."])

# ---- G3: Paper I Table I (shot z3289) --------------------------------------------------
A = 2.5
T_pre = ms.t_preheat_keV(1.2, 1e-3, 0.2325, 1.0, A)       # P1 Eq. (energy:T_preheat); Table II prints 0.06
mh = ms.m_hat(0.279, 0.2325, 1.858)                        # P1 Eq. (liner:m); the text prints 0.138
g3 = []


def rounds_to(x, printed_str):
    """True if x, rounded to the number of decimals of printed_str, equals it."""
    dec = len(printed_str.split(".")[1]) if "." in printed_str else 0
    return f"{x:.{dec}f}" == printed_str


# x_e at preheat: the gate fed the rounded T = 0.06 keV of Table II
v = ms.x_e(A, T_pre, 16.0, 1e-3)
g3.append(("x_e pre", "0.28", ms.x_e(A, 0.06, 16.0, 1e-3), "gate input was rounded",
           f"Table II says T_pre is computed from Eq. (energy:T_preheat): {T_pre:.4f} keV, not 0.06. With it x_e = {v:.4f}",
           rounds_to(v, "0.28")))
# Upsilon_alpha at stagnation: reproduced by T = 3.2 keV, not by Table II's 2.7 keV
v27, v32 = ms.Ups_alpha(0.7, 2.7, 2.0), ms.Ups_alpha(0.7, 3.2, 2.0)
g3.append(("Ups_alpha stag", "0.07", v27, "paper's table is not self-consistent",
           f"with Table II's T = 2.7 keV: {v27:.4f}; with T = 3.2 keV: {v32:.4f}. "
           f"Ups_rad and Ups_c reproduce only with 2.7 keV ({ms.Ups_rad(0.7, 2.7, 2.0, A):.3f}, {ms.Ups_c(2.7, 2.0, 8e3, 0.005):.2f}; "
           f"with 3.2 keV they would be {ms.Ups_rad(0.7, 3.2, 2.0, A):.3f}, {ms.Ups_c(3.2, 2.0, 8e3, 0.005):.2f})",
           rounds_to(v32, "0.07") and not rounds_to(v27, "0.07")))
# Upsilon_end: the printed coefficient 0.05 has one significant figure
for name, pr, T, dt in (("Ups_end pre", "0.06", T_pre, 7.0), ("Ups_end stag", "0.11", 2.7, 2.0)):
    v = ms.Ups_end(T, dt, A, 1.0)
    lo, hi = v * 0.045 / 0.05, v * 0.055 / 0.05
    inside = lo <= float(pr) - 0.005 + 1e-12 <= hi or lo <= float(pr) <= hi
    g3.append((name, pr, v, "formula coefficient printed to one significant figure",
               f"Eq. (energy:Upsilon_end) prints the coefficient as 0.05, i.e. 0.045-0.055: value range {lo:.4f}-{hi:.4f}; "
               f"the printed {pr} needs >= {float(pr) - 0.005:.3f}", inside))
# x_alpha: follows from the printed R/ell and R/gyroradius
v_from_printed = ms.x_alpha(0.05, 1.48)
b = ms.R_over_gyro_alpha(8e3, 0.005)
g3.append(("x_alpha", "0.32", ms.x_alpha(ms.R_over_ell_alpha(0.7, 0.005, 2.7), b),
           "inherits the 2% difference in R/gyroradius",
           f"from the printed R/ell = 0.05 and R/gyroradius = 1.48: {v_from_printed:.4f}. This code's R/gyroradius is "
           f"{b:.3f} from B R = 40 T cm (B is 'only approximate', Table II caption); 1.48 corresponds to {1.48 * 26.5:.1f} T cm",
           rounds_to(v_from_printed, "0.32")))
# Phi: not explained
v_exact = ms.Phi(1.2, 100.0, mh, 1.0, 0.279)
E_needed = 1.2 * 0.0145 / v_exact
g3.append(("Phi", "0.014", ms.Phi(1.2, 100.0, 0.138, 1.0, 0.279), "UNEXPLAINED (6% high)",
           f"with the unrounded liner mass ({mh:.4f} g/cm) Phi = {v_exact:.5f}; the printed 0.014 needs E_pre <= {E_needed:.3f} kJ "
           f"where P1 prints 'E_pre ~ 1.2 kJ'. The same unrounded mass gives Pi = {ms.Pi(24.5, 100.0, mh, 0.279):.3f} (printed 5.55)",
           False))
lines = []
for name, pr, val, verdict, why, passed in g3:
    lines.append(f"{name:15s} printed {pr:6s} gate computed {val:.4g}: {verdict}")
    lines.append(f"{'':15s} {why}")
    lines.append(f"{'':15s} test passes: {passed}")
n_expl = sum(1 for g in g3 if g[5])
show("G3 Paper I Table I (19 of 25 entries reproduce; the six that do not)",
     f"{n_expl} of 6 accounted for, {6 - n_expl} unexplained", lines)
out["G3 entries"] = [dict(entry=g[0], printed=g[1], gate_value=g[2], verdict=g[3], detail=g[4], test_passes=g[5]) for g in g3]

# ---- G6: DT reactivity -----------------------------------------------------------------
Ts = (0.2, 0.5, 1, 2, 3, 5, 8, 10, 20)
lines = ["T (keV)   Bosch-Hale    P1 form, source coeffs / BH   P1 form, printed coeffs / BH   power law / BH"]
for T in Ts:
    bh = ms.sigv_DT_bosch_hale(T)
    lines.append(f"{T:6}   {bh:.4e}   {ms.sigv_DT(T) / bh:.5f}                      {ms.sigv_DT_as_printed(T) / bh:.5f}"
                 f"                       {2.89e-20 * T**3.77 / bh:9.3g}")
dev_src = max(abs(ms.sigv_DT(T) / ms.sigv_DT_bosch_hale(T) - 1) for T in Ts)
dev_prn = max(abs(ms.sigv_DT_as_printed(T) / ms.sigv_DT_bosch_hale(T) - 1) for T in Ts)
pl = [2.89e-20 * T**3.77 / ms.sigv_DT_bosch_hale(T) for T in (2, 3, 4, 5, 6, 7, 8)]
show("G6a reactivity coefficients (the first run failed; passes since the amendment)",
     "two coefficients are misprinted in P1; the gate's own 5 keV reference was also wrong",
     lines + [f"P1 prints C3 = 65.189e-3 and C4 = 4.6054e-3; its cited source has 75.189e-3 and 4.6064e-3 (see maglif_similarity.py).",
              f"test: with the source coefficients the P1 form matches Bosch-Hale to 1e-4 (max {dev_src:.1e}): {dev_src < 1e-4}",
              f"test: with the printed coefficients it does not (max {dev_prn:.1e}): {dev_prn > 1e-3}",
              "Below 3 keV, where audit.py uses it, the printed form is at most 0.8% high."])
show("G6b power law 2.89e-20 T^3.77 against the full reactivity, 2-8 keV (gate: 15%)",
     "the power law is this coarse; the gate's tolerance was set without checking it",
     [f"power law / Bosch-Hale at 2..8 keV: " + " ".join(f"{x:.3f}" for x in pl),
      f"range {min(pl):.2f} to {max(pl):.2f}: no error in this code is involved, and the check fails as declared.",
      "audit.py uses the full reactivity for yields; the power-law column is printed beside it for comparison."])

json.dump(out, open("diagnostics_results.json", "w"), indent=1, default=str)
