"""Post-hoc diagnostics, written AFTER the first gate run failed G1, G2, G3, G6.
Not part of the gate and certifies nothing; it records why those checks failed.

Run:  python3 diagnostics.py
"""
import math

import maglif_similarity as ms


def fit(key, currents):
    ys = [ms.prescribe(I / 20)[key] for I in currents]
    lx, ly = [math.log(x) for x in currents], [math.log(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx)**2 for a in lx)


print("G2: fitted exponents under different (unstated) fit conventions; paper prints "
      "R_out 0.381, R_in 0.206, E_pre 2.529, rho0 0.529, Bz0 0.647")
for name, cur in {"41 log-spaced points, 20-60 MA (gate)": [20 * 3**(i / 40) for i in range(41)],
                  "41 linear points, 20-60 MA": [20 + i for i in range(41)],
                  "41 linear points, 15-60 MA": [15 + i * 45 / 40 for i in range(41)]}.items():
    print(f"  {name:40s}", {k: round(fit(k, cur), 3) for k in ("R_out", "R_in", "E_pre", "rho0", "Bz0")})

print("\nG1: the paper's own statements about the 60 MA inner radius disagree at the 1-2% level")
L = ms.prescribe(3.0)
print(f"  this code: R_in = {L['R_in']*10:.3f} mm, h = {L['h']*10:.2f} mm")
print(f"  paper power law R_in ~ I^0.206: {2.325*3**0.206:.3f} mm;  h ~ I^0.529: {10*3**0.529:.2f} mm;  paper text: h = 18.3 mm")
print(f"  R_in implied by the printed h = 18.3 mm through the exact rule: {2.325*(3**(2/3)/1.83)**1.5:.3f} mm")
print(f"  local d ln R_in / d ln I: " + ", ".join(
    f"{I} MA: {math.log(ms.prescribe(I/20*1.0001)['R_in']/ms.prescribe(I/20*0.9999)['R_in'])/math.log(1.0001/0.9999):.3f}" for I in (10, 20, 40, 60)))


def bosch_hale_original(T):
    """Bosch & Hale 1992 DT parametrisation, typed from memory (background, not read this session)."""
    BG, mrc2 = 34.3827, 1124656.0
    C1, C2, C3, C4, C5, C6, C7 = 1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35e-2, -1.0675e-4, 1.366e-5
    th = T / (1 - T * (C2 + T * (C4 + T * C6)) / (1 + T * (C3 + T * (C5 + T * C7))))
    xi = (BG**2 / (4 * th))**(1 / 3)
    return C1 * th * math.sqrt(xi / (mrc2 * T**3)) * math.exp(-3 * xi)


print("\nG6: DT reactivity (cm^3/s): form printed in Paper I vs original Bosch-Hale vs Paper I power law")
for T in (0.2, 0.3, 0.6, 1, 2, 2.9, 5, 8, 10, 20):
    a, b, c = ms.sigv_DT(T), bosch_hale_original(T), 2.89e-20 * T**3.77
    print(f"  T = {T:4} keV   paper form {a:.3e}   original {b:.3e}   ratio {a/b:.4f}   power law / paper form {c/a:8.3g}")
