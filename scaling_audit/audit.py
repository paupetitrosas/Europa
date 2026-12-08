"""Scaling-down audit: Ruiz similarity scaling applied below the 20 MA anchor.

Run:  python3 audit.py     (prints tables, writes audit_results.json)
Run gate.py first: this script only evaluates the formulas, it does not check them.

Three kinds of numbers are printed and kept apart:
  PRESCRIBED  scaled inputs from Paper I/II closed forms (checked by gate G4)
  PROJECTED   no-alpha stagnation values = anchor value x similarity ratio
              (Paper II Eq. (stagnation:q)); anchor values are 2D clean HYDRA
  ADDED       quantities the papers do not scale, evaluated here from the
              papers' own formulas or from handbook constants (flagged)
"""
import json
import math

import maglif_similarity as ms

A0 = ms.ANCHOR
ETA_BE = 36e-9          # Ohm m, Be at 20 C. Handbook value (not from the Ruiz papers).
RHO_SOLID = A0["rho_liner"]
T_ANCHOR_STAG = 2.9     # keV, P2 Sec. V: burn-averaged ion temperature of the 20 MA baseline
Y_ANCHOR_KJ = 8.6       # kJ,  P2 Sec. VII: no-alpha yield of the 20 MA baseline (2D clean HYDRA)
XE_STAG_Z3289 = 58.0    # P1 Table I, stagnation, shot z3289 (NOT the Paper II anchor)
XE_BOHM_MIN = 30.3 * A0["A"]**0.5   # P1 Sec. V: Bohm-like result "remains valid when ... x_e > 30.3 A^{1/2}"
MEV17_6_J = 17.6 * 1.602176634e-13


def p_mag_Mbar(I_MA, R_cm):
    """External magnetic pressure mu0 I^2 / (8 pi^2 R^2). P1 Eq. (liner:pmag)."""
    return I_MA**2 / (200 * math.pi * R_cm**2)


def model_liner_density(p_mag, eos=ms.EOS_P1):
    """Liner density implied by P1's polytropic EOS in the quasi-equilibrium
    that defines the IFAR, P1 Eq. (stability:IFAR): p_liner = p_mag / 2."""
    return eos["rho_ref"] * (p_mag / (2 * eos["p_ref"]))**(1 / eos["gamma"])


def evaluate(I_MA, t_ratio=1.0, gamma=ms.GAMMA_P2, C=ms.C_CORR):
    r = I_MA / A0["I_peak"]
    L = ms.prescribe(r, t_ratio, gamma=gamma, C=C)
    B = ms.prescribe(1.0, 1.0, gamma=gamma, C=C)                      # anchor through the same code path
    inv = ms.invariants(L, ms.I_STAR_Z * r, gamma=gamma)
    inv0 = ms.invariants(B, ms.I_STAR_Z, gamma=gamma)
    T = ms.t_preheat_keV(L["E_pre"], L["rho0"], L["R_in"], L["h"], L["A"])
    T0 = ms.t_preheat_keV(B["E_pre"], B["rho0"], B["R_in"], B["h"], B["A"])
    wall = L["R_out"] - L["R_in"]
    pm = p_mag_Mbar(L["I_peak"], L["R_out"])
    t_s = L["t_phi"] * 1e-9
    skin = math.sqrt(ETA_BE * t_s / ms.MU0)                              # m
    T_stag = T_ANCHOR_STAG * T / T0
    # yield ratio: P2 Sec. VII rule Y ~ rho0^2 <sigma v>(T) R_in^2 h x (time), with the
    # full reactivity in place of the T^3.77 power law, which is only stated for 2-8 keV.
    y_ratio = ((L["rho0"] / B["rho0"])**2 * ms.sigv_DT(T_stag) / ms.sigv_DT(T_ANCHOR_STAG)
               * (L["R_in"] / B["R_in"])**2 * (L["h"] / B["h"]) * t_ratio)
    xe_ratio = (T / T0)**1.5 * (L["Bz0"] / B["Bz0"]) / (L["rho0"] / B["rho0"])
    return dict(
        I_MA=I_MA, t_phi_ns=L["t_phi"],
        # PRESCRIBED
        R_out_mm=L["R_out"] * 10, R_in_mm=L["R_in"] * 10, wall_um=wall * 1e4, AR=L["R_out"] / wall,
        m_hat_mg_cm=L["m_hat"] * 1e3, h_mm=L["h"] * 10, rho0_mg_cc=L["rho0"] * 1e3, Bz0_T=L["Bz0"],
        E_pre_J=L["E_pre"] * 1e3, T_pre_eV=T * 1e3, p_pre_kbar=ms.p_preheat_Mbar(L["E_pre"], L["R_in"], L["h"]) * 1e3,
        L_circuit_nH=(ms.CIRCUIT_Z["L0"] + ms.CIRCUIT_Z["L1"]) * L["h"] / B["h"],
        phi0_MV=ms.CIRCUIT_Z["phi0"] * r * (L["h"] / B["h"]) / t_ratio,
        # conserved by construction (ratios to anchor; 1 means conserved)
        conserved={k: inv[k] / inv0[k] for k in inv},
        # NOT conserved
        Lambda_ratio=(B["R_out"] / L["R_out"])**2 * t_ratio**2,
        Sigma_ratio=ms.Sigma(L["Bz0"], L["R_in"], L["t_phi"], L["m_hat"], L["R_out"]) / ms.Sigma(B["Bz0"], B["R_in"], B["t_phi"], B["m_hat"], B["R_out"]),
        Ups_alpha_ratio=ms.Ups_alpha(L["rho0"], T, L["t_phi"]) / ms.Ups_alpha(B["rho0"], T0, B["t_phi"]),
        xe_pre=ms.x_e(L["A"], T, L["Bz0"], L["rho0"]), xe_ratio=xe_ratio,
        xe_stag_if_z3289=XE_STAG_Z3289 * xe_ratio,
        # ADDED
        p_mag_Mbar=pm, B_theta_T=ms.MU0 * L["I_peak"] * 1e6 / (2 * math.pi * L["R_out"] * 1e-2),
        J_lin_MA_cm=L["I_peak"] / (2 * math.pi * L["R_out"]),
        rho_model_over_solid=model_liner_density(pm) / RHO_SOLID,
        wall_over_skin=wall * 1e-2 / skin, skin_um=skin * 1e6,
        # E_pre = 3 N k T_pre for N ion-electron pairs (P1 Eqs. liner:pfuel, liner:p_preheat),
        # so ionising hydrogen-like fuel (13.6 eV per atom) costs this fraction of E_pre:
        ionisation_over_preheat=13.6 / (3 * T * 1e3),
        # PROJECTED (no-alpha, similarity)
        p_stag_ratio=(L["E_pre"] / L["h"]) / (B["E_pre"] / B["h"]) * (B["R_in"] / L["R_in"])**2,
        T_stag_keV=T_stag, BR_ratio=L["Bz0"] * L["R_in"] / (B["Bz0"] * B["R_in"]),
        yield_ratio=y_ratio, yield_J=Y_ANCHOR_KJ * 1e3 * y_ratio,
        neutrons_DT=Y_ANCHOR_KJ * 1e3 * y_ratio / MEV17_6_J,
        yield_ratio_powerlaw=r**5.99 if t_ratio == 1.0 else None,
    )


def table(rows, cols, fmt):
    head = "| " + " | ".join(c for c, _ in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r, key) for _, key in cols) + " |")
    return "\n".join(lines)


def g(x, n=3):
    return "-" if x is None else f"{x:.{n}g}"


def cell(r, key):
    v = r
    for k in key.split("."):
        v = v[k]
    return g(v)


if __name__ == "__main__":
    out = {}
    currents = [60, 20, 10, 7, 4, 2, 1]
    rows = [evaluate(I) for I in currents]
    out["fixed_rise_time"] = rows

    print("\n## 1. PRESCRIBED inputs, rise time fixed at 100 ns (gamma = 2.25, C = 1.43%)\n")
    print(table(rows, [("I (MA)", "I_MA"), ("R_out (mm)", "R_out_mm"), ("wall (um)", "wall_um"), ("AR", "AR"),
                       ("m (mg/cm)", "m_hat_mg_cm"), ("h (mm)", "h_mm"), ("rho0 (mg/cc)", "rho0_mg_cc"),
                       ("Bz0 (T)", "Bz0_T"), ("E_pre (J)", "E_pre_J"), ("T_pre (eV)", "T_pre_eV"),
                       ("phi0 (MV)", "phi0_MV"), ("L (nH)", "L_circuit_nH")], cell))

    print("\n## 2. Invariants: ratio to anchor (1 = conserved)\n")
    print(table(rows, [("I (MA)", "I_MA"), ("Pi", "conserved.Pi"), ("Psi", "conserved.Psi"), ("Phi", "conserved.Phi"),
                       ("Ups_rad", "conserved.Ups_rad"), ("Ups_c", "conserved.Ups_c"), ("Ups_end", "conserved.Ups_end"),
                       ("Lambda", "Lambda_ratio"), ("Sigma", "Sigma_ratio"), ("Ups_alpha", "Ups_alpha_ratio"),
                       ("x_e", "xe_ratio")], cell))

    print("\n## 3. ADDED: drive, liner state, field diffusion\n")
    print(table(rows, [("I (MA)", "I_MA"), ("p_mag (Mbar)", "p_mag_Mbar"), ("B_theta (T)", "B_theta_T"),
                       ("I/2piR (MA/cm)", "J_lin_MA_cm"), ("model rho / solid", "rho_model_over_solid"),
                       ("wall / skin depth", "wall_over_skin"), ("ionisation / E_pre", "ionisation_over_preheat"), ("x_e at preheat", "xe_pre"),
                       ("x_e stag (z3289-ref.)", "xe_stag_if_z3289")], cell))
    print(f"\nskin depth sqrt(eta t/mu0) = {rows[0]['skin_um']:.1f} um for eta = 36 nOhm m, t = 100 ns;"
          f"  Bohm-model validity needs x_e > {XE_BOHM_MIN:.1f}")

    print("\n## 4. PROJECTED no-alpha stagnation (anchor: 2D clean HYDRA at 20 MA)\n")
    print(table(rows, [("I (MA)", "I_MA"), ("p ratio", "p_stag_ratio"), ("T_stag (keV)", "T_stag_keV"),
                       ("BR ratio", "BR_ratio"), ("DT yield (J)", "yield_J"), ("DT neutrons", "neutrons_DT"),
                       ("yield ratio, full reactivity", "yield_ratio"), ("yield ratio, I^5.99", "yield_ratio_powerlaw")], cell))

    # ---- thresholds along the fixed-rise-time family ------------------------
    def bisect(f, lo, hi):
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if (f(lo) > 0) == (f(mid) > 0):
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    thr = {}
    for gam in (1.923, 2.25, 2.75):
        thr[f"gamma={gam}"] = dict(
            I_model_density_equals_solid=bisect(lambda I: evaluate(I, gamma=gam)["rho_model_over_solid"] - 1, 0.5, 20),
            I_wall_equals_skin=bisect(lambda I: evaluate(I, gamma=gam)["wall_over_skin"] - 1, 0.2, 20),
            I_wall_equals_3skin=bisect(lambda I: evaluate(I, gamma=gam)["wall_over_skin"] - 3, 0.2, 20),
            I_Tstag_1keV=bisect(lambda I: evaluate(I, gamma=gam)["T_stag_keV"] - 1, 0.5, 20),
            I_Tpre_13p6eV=bisect(lambda I: evaluate(I, gamma=gam)["T_pre_eV"] - 13.6, 0.5, 20),
            I_1e9_DT_neutrons=bisect(lambda I: evaluate(I, gamma=gam)["neutrons_DT"] - 1e9, 0.5, 20),
            xe_ratio_at_10MA=evaluate(10, gamma=gam)["xe_ratio"], xe_ratio_at_4MA=evaluate(4, gamma=gam)["xe_ratio"],
        )
    out["thresholds"] = thr
    print("\n## 5. Currents (MA) at which each breakdown sets in, for three liner gammas\n")
    keys = list(next(iter(thr.values())).keys())
    print("| quantity | " + " | ".join(thr.keys()) + " |\n|---|" + "---|" * len(thr))
    for k in keys:
        print(f"| {k} | " + " | ".join(g(v[k]) for v in thr.values()) + " |")

    # ---- second knob: rise time ---------------------------------------------
    rows_t = [evaluate(4, tr) for tr in (2.0, 1.0, 0.5, 0.25)] + [evaluate(I, I / 20) for I in (10, 4, 2)]
    out["rise_time_family"] = rows_t
    print("\n## 6. Varying the rise time as well (last three rows: t_phi proportional to I)\n")
    print(table(rows_t, [("I (MA)", "I_MA"), ("t_phi (ns)", "t_phi_ns"), ("R_out (mm)", "R_out_mm"), ("AR", "AR"),
                         ("h (mm)", "h_mm"), ("rho0 (mg/cc)", "rho0_mg_cc"), ("Bz0 (T)", "Bz0_T"), ("E_pre (J)", "E_pre_J"),
                         ("p_mag (Mbar)", "p_mag_Mbar"), ("Lambda", "Lambda_ratio"), ("T_stag (keV)", "T_stag_keV"),
                         ("x_e ratio", "xe_ratio"), ("wall/skin", "wall_over_skin"), ("phi0 (MV)", "phi0_MV")], cell))

    # ---- size floor: same Pi and a chosen fraction f of the anchor drive pressure ----
    # Pi ~ I^2 t^2/(m R^2) and p_mag ~ I^2/R^2  =>  m = m0 f (t/t0)^2 ; a liner cannot hold more
    # than a solid rod, m <= pi rho R^2  =>  I >= I0 f (t/t0) sqrt(m0/(pi rho)) / R0
    mh0 = ms.m_hat(A0["R_out"], A0["R_in"], A0["rho_liner"])
    pm0 = p_mag_Mbar(20, A0["R_out"])

    def I_floor(f, t_ratio=1.0, rho=RHO_SOLID, AR=None):
        fill = 1.0 if AR is None else 1 - (1 - 1 / AR)**2
        return 20 * f * t_ratio * math.sqrt(mh0 / (math.pi * rho * fill)) / A0["R_out"]

    floor = dict(p_mag_anchor_Mbar=pm0, p_mag_60MA_Mbar=evaluate(60)["p_mag_Mbar"],
                 Be_solid_rod=I_floor(1), Be_AR2=I_floor(1, AR=2), Be_AR6=I_floor(1, AR=6),
                 Au_solid_rod=I_floor(1, rho=19.3), Be_solid_50ns=I_floor(1, 0.5),
                 t_phi_needed_at_4MA_Be_AR2_ns=100 * 4 / I_floor(1, AR=2))
    out["size_floor"] = floor
    print("\n## 7. Size floor for a Pi-conserving liner at the anchor's drive pressure "
          f"({pm0:.2f} Mbar; the 60 MA design has {floor['p_mag_60MA_Mbar']:.1f})\n")
    for k, v in floor.items():
        print(f"  {k:36s} {v:.3g}")

    # ---- a small-machine example: 4 MA on a 1 mm radius liner (not similarity-scaled) ----
    R = 0.1
    pm = p_mag_Mbar(4, R)
    m_pi = mh0 * (4 / 20)**2 * (A0["R_out"] / R)**2                    # mass that conserves Pi at 100 ns
    rin = ms.r_in_from_mass(R, m_pi, RHO_SOLID)
    psi_ratio = (R / A0["R_out"])**(2 - 2 / ms.GAMMA_P2) * (4 / 20)**(2 / ms.GAMMA_P2) * mh0 / m_pi
    m_ar6 = ms.m_hat(R, R * (1 - 1 / 6), RHO_SOLID)
    sim4 = evaluate(4)
    ex = dict(p_mag_Mbar=pm, B_theta_T=ms.MU0 * 4e6 / (2 * math.pi * 1e-3), frac_of_anchor=pm / pm0,
              frac_of_60MA=pm / floor["p_mag_60MA_Mbar"], J_lin_MA_cm=4 / (2 * math.pi * R),
              m_hat_for_Pi_mg_cm=m_pi * 1e3, R_in_mm=rin * 10, AR_for_Pi=R / (R - rin), Psi_ratio=psi_ratio,
              Pi_ratio_if_AR6=(4 / 20)**2 * mh0 / m_ar6 * (A0["R_out"] / R)**2,
              similarity_R_out_mm=sim4["R_out_mm"], similarity_p_mag_Mbar=sim4["p_mag_Mbar"])
    out["example_4MA_1mm"] = ex
    print("\n## 8. Example: 4 MA on a 1 mm radius liner (not similarity-scaled)\n")
    for k, v in ex.items():
        print(f"  {k:28s} {v:.3g}")

    # ---- sensitivity of the headline numbers to C and gamma ------------------------
    sens = {f"gamma={gm}, C={'paper' if c else 0}": {k: evaluate(4, gamma=gm, C=c)[k] for k in ("AR", "wall_um", "T_stag_keV", "p_mag_Mbar", "xe_ratio", "Bz0_T")}
            for gm in (1.923, 2.25, 2.75) for c in (ms.C_CORR, 0.0)}
    out["sensitivity_4MA"] = sens
    print("\n## 9. Sensitivity at 4 MA\n")
    for k, v in sens.items():
        print(f"  {k:24s} " + "  ".join(f"{kk}={g(vv)}" for kk, vv in v.items()))

    json.dump(out, open("audit_results.json", "w"), indent=1)
