"""Acceptance gate for the scaling-down audit.

DECLARED BEFORE ANY RUN. The thresholds in GATE are not to be
edited after the first run; a check that needs its threshold moved has failed.

Run:  python3 gate.py        (exit code 0 only if every gated check passes)

The gate as first run, and its output, are kept in history/ (gate_first_run.py,
gate_output_first_run.txt). One amendment has been made since, to G6 only; every
threshold and every other check is unchanged:

  AMENDMENT (G6a). The reference table of the first run was typed from
  memory and its 5 keV entry was wrong (1.317e-17; Bosch-Hale gives 1.366e-17). It is
  replaced by the Table VIII values as transcribed in two code repositories (PlasmaPy,
  bosch_hale_table_viii.json; fusion_neutron_utils, tests/test_reactivity.py), which
  agree with each other and with the Bosch-Hale formula to 3e-4. The 1992 paper itself
  was not opened. The function under test also changed: maglif_similarity.sigv_DT now
  uses the coefficients of Paper I's cited source in place of the two that Paper I
  misprints (see its comment and diagnostics.py). The 1% tolerance is unchanged.

Checks that still fail are not errors to be tuned away: diagnostics.py reproduces
each failure and tests what accounts for it.

Checks
  G1  Planted truth: the closed-form prescriptions, evaluated UP to 60 MA,
      must reproduce the 60 MA design printed in Paper II Sec. III.
  G2  The power-law exponents printed in Paper II must come out of a log-log
      least-squares fit of the exact prescriptions over 20-60 MA.
      (The paper does not state its fit convention; the gate uses 41 log-spaced points.)
  G3  The dimensionless-parameter definitions must reproduce Paper I Table I
      for shot z3289. Reported per entry; an entry outside tolerance is
      classified, not hidden.
  G4  Independent route: solving "six invariants = anchor values" numerically
      from the definitions must agree with the closed forms, at reserved
      (current, rise-time) points, to >= DIGITS_LO digits at 40-digit working
      precision and >= DIGITS_HI at 80 (the count must deepen).
  G5  Negative controls: G4 with a wrong density exponent (0.66 for 2/3), and
      G1 with gamma = 1.923 for 2.25, must FAIL.
  G6  The DT reactivity must match the Bosch-Hale Table VIII values (see the
      amendment above for their provenance) and the Paper I power law
      2.89e-20 T^3.77 at its stated range.
"""
import json
import math
import sys

import mpmath

import maglif_similarity as ms

GATE = dict(
    G1_targets=dict(AR=(3.1, 0.05), E_pre=(34.0, 0.5), rho0_mg=(4.1, 0.05), h_mm=(18.3, 0.05), Bz0=(30.0, 0.5)),
    G2_targets=dict(R_out=0.381, R_in=0.206, E_pre=2.529, rho0=0.529, h=0.529, Bz0=0.647),
    G2_tol=0.01,
    G2_derived=dict(p=1.59, T=1.06, BR=0.85, Y=5.99, Yhat=5.47, chi=3.46, p_mag=1.24),
    G2_derived_tol=0.02,
    G3_rel_tol=0.02,
    G4_points=[(60, 1.0), (10, 1.0), (7, 1.0), (4, 1.0), (2, 1.0), (1, 1.0), (4, 0.5), (4, 0.25), (2, 0.1), (20, 4.0)],
    DIGITS_LO=25, DIGITS_HI=55,
    G5_max_digits=3,
    G6_table={1.0: 6.857e-21, 2.0: 2.977e-19, 5.0: 1.366e-17, 10.0: 1.136e-16, 20.0: 4.330e-16},   # amended (5 keV entry)
    G6_tol=0.01,
    G6_powerlaw_tol=0.15,
)

results = {}
ok_all = True


def record(name, passed, detail):
    global ok_all
    results[name] = dict(passed=bool(passed), detail=detail)
    ok_all = ok_all and bool(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def design_60(gamma=ms.GAMMA_P2):
    L = ms.prescribe(3.0, gamma=gamma)
    return dict(AR=L["R_out"] / (L["R_out"] - L["R_in"]), E_pre=L["E_pre"], rho0_mg=L["rho0"] * 1e3,
                h_mm=L["h"] * 10, Bz0=L["Bz0"])


def check_design(d):
    bad = {k: (round(d[k], 4), t) for k, (t, tol) in GATE["G1_targets"].items() if abs(d[k] - t) > tol}
    return bad


# ---- G1 --------------------------------------------------------------------
d60 = design_60()
bad = check_design(d60)
record("G1 60 MA design", not bad, {k: round(v, 3) for k, v in d60.items()} if not bad else f"outside tolerance: {bad}")


# ---- G2 --------------------------------------------------------------------
def fit_exponent(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx)**2 for a in lx)


ratios = [math.exp(math.log(3.0) * i / 40) for i in range(41)]
loads = [ms.prescribe(r) for r in ratios]
expo = {k: fit_exponent(ratios, [L[k] for L in loads]) for k in GATE["G2_targets"]}
bad = {k: round(expo[k], 4) for k, t in GATE["G2_targets"].items() if abs(expo[k] - t) > GATE["G2_tol"]}
record("G2 fitted exponents", not bad, {k: round(v, 3) for k, v in expo.items()} if not bad else f"outside +-{GATE['G2_tol']}: {bad}")

e = expo
derived = dict(
    p=2 - 2 * e["R_in"],                                   # P2 Eq. (stagnation:pion)
    T=2 - 2 * e["R_in"] - e["rho0"],                       # P2 Eq. (stagnation:tion)
    BR=e["Bz0"] + e["R_in"],                               # P2 Eq. (stagnation:BzR)
    p_mag=2 - 2 * e["R_out"],                              # P2 Sec. IV
)
derived["Yhat"] = 2 * e["rho0"] + 3.77 * derived["T"] + 2 * e["R_in"]   # P2 Eq. (performance:yieldhat)
derived["Y"] = derived["Yhat"] + e["h"]                                 # P2 Eq. (performance:yield)
derived["chi"] = derived["p"] + 1.77 * derived["T"]                     # P2 Sec. VII
bad = {k: round(derived[k], 3) for k, t in GATE["G2_derived"].items() if abs(derived[k] - t) > GATE["G2_derived_tol"]}
record("G2 derived exponents", not bad, {k: round(v, 3) for k, v in derived.items()} if not bad else f"outside +-{GATE['G2_derived_tol']}: {bad}")

# ---- G3 --------------------------------------------------------------------
cz = ms.CIRCUIT_Z
Istar = ms.I_star(cz["phi0"], cz["Z0"], cz["L0"], cz["L1"], cz["t_phi"])
cc = ms.circuit_c(cz["Z0"], cz["L0"], cz["L1"], cz["C"], cz["R_loss_i"], cz["R_loss_f"], cz["t_phi"], 1.0)
z = dict(R_in=0.2325, R_out=0.279, mhat=0.138, E_pre=1.2, h=1.0, rho0=1e-3, Bz0=16.0, t=100.0)   # P1 Sec. VIII, z3289
eos = ms.EOS_P1
pre = dict(R=0.2325, rho=0.001, T=0.06, B=16.0, dt=7.0)       # P1 Table II
stg = dict(R=0.005, rho=0.7, T=2.7, B=8e3, dt=2.0)
a_ = ms.R_over_ell_alpha(stg["rho"], stg["R"], stg["T"])
b_ = ms.R_over_gyro_alpha(stg["B"], stg["R"])
xa = ms.x_alpha(a_, b_)
A = 2.5
computed = {
    "I_star": (Istar, 24.5), "c1": (cc["c1"], 0.66), "c2": (cc["c2"], 1.23), "c3": (cc["c3"], 0.01),
    "c4": (cc["c4"], 549), "c5": (cc["c5"], 1.71), "c6": (cc["c6"], 0.14),
    "Pi": (ms.Pi(24.5, z["t"], z["mhat"], z["R_out"]), 5.55),
    "Phi": (ms.Phi(z["E_pre"], z["t"], z["mhat"], z["h"], z["R_out"]), 0.014),
    "Lambda": (ms.Lambda(eos["p_ref"], eos["rho_ref"], z["t"], z["R_out"]), 0.614),
    "Sigma": (ms.Sigma(z["Bz0"], z["R_in"], z["t"], z["mhat"], z["R_out"]), 3.2e-4),
    "Psi": (ms.Psi(z["R_out"], eos["rho_ref"], 24.5, z["mhat"], eos["p_ref"], eos["gamma"]), 14.23),
    "Ups_alpha stag": (ms.Ups_alpha(stg["rho"], stg["T"], stg["dt"]), 0.07),
    "Ups_rad pre": (ms.Ups_rad(pre["rho"], pre["T"], pre["dt"], A), 0.008),
    "Ups_rad stag": (ms.Ups_rad(stg["rho"], stg["T"], stg["dt"], A), 0.23),
    "Ups_c pre": (ms.Ups_c(pre["T"], pre["dt"], pre["B"], pre["R"]), 0.02),
    "Ups_c stag": (ms.Ups_c(stg["T"], stg["dt"], stg["B"], stg["R"]), 1.08),
    "Ups_end pre": (ms.Ups_end(pre["T"], pre["dt"], A, 1.0), 0.06),
    "Ups_end stag": (ms.Ups_end(stg["T"], stg["dt"], A, 1.0), 0.11),
    "R/ell_alpha": (a_, 0.05), "R/gyro_alpha": (b_, 1.48), "x_alpha": (xa, 0.32), "eta_alpha": (ms.eta_alpha(xa), 0.27),
    "x_e pre": (ms.x_e(A, pre["T"], pre["B"], pre["rho"]), 0.28),
    "x_e stag": (ms.x_e(A, stg["T"], stg["B"], stg["rho"]), 58.0),
}


def last_digit_unit(printed):
    s = f"{printed:.10g}"
    if "e" in s:
        mant, ex = s.split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return 10.0**(int(ex) - dec)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 10.0**(-dec)


g3 = {}
n_out = 0
for k, (val, printed) in computed.items():
    tol = max(GATE["G3_rel_tol"] * abs(printed), 0.5 * last_digit_unit(printed) * 1.0001)
    inside = abs(val - printed) <= tol
    n_out += (not inside)
    g3[k] = dict(computed=float(f"{val:.4g}"), printed=printed, reproduces=inside)
    print(f"      {k:16s} computed {val:10.4g}   printed {printed:<8g} {'reproduces' if inside else 'OUTSIDE TOLERANCE'}")
record("G3 Paper I Table I", n_out == 0, f"{len(g3) - n_out}/{len(g3)} entries reproduce" + ("" if n_out == 0 else f"; outside: {[k for k, v in g3.items() if not v['reproduces']]}"))
results["G3 entries"] = g3


# ---- G4 / G5 ---------------------------------------------------------------
def digits_agree(I_MA, t_ratio, dps, rho_exp=None):
    mpmath.mp.dps = dps
    Ir = mpmath.mpf(I_MA) / 20
    num = ms.solve_from_definitions(Ir, mpmath.mpf(t_ratio))
    cf = ms.prescribe(Ir, mpmath.mpf(t_ratio), anchor={k: mpmath.mpf(v) for k, v in ms.ANCHOR.items()},
                      gamma=mpmath.mpf(ms.GAMMA_P2), C=0, mp=True, rho_exp=rho_exp)
    worst = None
    for k in ("R_out", "R_in", "m_hat", "rho0", "Bz0", "h", "E_pre"):
        rel = abs(num[k] / cf[k] - 1)
        d = dps if rel == 0 else float(-mpmath.log10(rel))
        worst = d if worst is None else min(worst, d)
    return worst


g4 = {}
passed = True
for (I_MA, tr) in GATE["G4_points"]:
    lo, hi = digits_agree(I_MA, tr, 40), digits_agree(I_MA, tr, 80)
    okp = lo >= GATE["DIGITS_LO"] and hi >= GATE["DIGITS_HI"] and hi > lo
    passed = passed and okp
    g4[f"{I_MA} MA, t x{tr}"] = dict(digits_40=round(lo, 1), digits_80=round(hi, 1), ok=okp)
    print(f"      {I_MA:>4} MA, t_phi x{tr:<4}: {lo:5.1f} digits at dps=40, {hi:5.1f} at dps=80")
record("G4 definitions vs closed forms", passed, f"min digits {min(v['digits_40'] for v in g4.values())} / {min(v['digits_80'] for v in g4.values())} (need {GATE['DIGITS_LO']} / {GATE['DIGITS_HI']})")
results["G4 points"] = g4

neg = digits_agree(4, 1.0, 40, rho_exp=mpmath.mpf("0.66"))
record("G5a negative control (density exponent 0.66)", neg <= GATE["G5_max_digits"], f"agreement collapses to {neg:.1f} digits")
bad = check_design(design_60(gamma=1.923))
record("G5b negative control (gamma 1.923 in G1)", bool(bad), f"G1 rejects it: {bad}" if bad else "G1 accepted a wrong gamma")
mpmath.mp.dps = 15

# ---- G6 --------------------------------------------------------------------
bad = {T: ms.sigv_DT(T) for T, v in GATE["G6_table"].items() if abs(ms.sigv_DT(T) / v - 1) > GATE["G6_tol"]}
record("G6a reactivity vs Bosch-Hale Table VIII", not bad, "all within 1%" if not bad else f"outside: {bad}")
dev = max(abs(ms.sigv_DT(T) / (2.89e-20 * T**3.77) - 1) for T in (2, 3, 4, 5, 6, 7, 8))
record("G6b Paper I power law, 2-8 keV", dev <= GATE["G6_powerlaw_tol"], f"max deviation {dev:.1%}")

print("\nVERDICT:", "CLOSED (all gated checks pass)" if ok_all else "OPEN (see FAIL lines)")
json.dump(results, open("gate_results.json", "w"), indent=1, default=str)
sys.exit(0 if ok_all else 1)
