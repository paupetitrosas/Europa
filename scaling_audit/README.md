# scaling_audit: MagLIF similarity scaling evaluated below 20 MA

Ruiz et al. give rules for scaling a MagLIF load from the 20 MA baseline on Z up to 60 MA
while keeping a set of dimensionless parameters fixed (Phys. Plasmas 30 (2023);
arXiv:2209.14909v2, "Paper I", and arXiv:2209.14911v2, "Paper II"). This folder
implements those rules from the papers' TeX sources and evaluates them in the other
direction, from 20 MA down to 1 MA, to see which of the model's assumptions stop holding
on a small machine.

It contains no implosion dynamics. Every number below 20 MA is the papers' formulas
evaluated outside the 15-60 MA range their simulations cover. **A projected yield here is
not a prediction of an experiment.**

## What it found

Rise time fixed at 100 ns, liner polytropic index 2.25 (`audit_output.txt`, sections 1-5):

- **The six parameters the rules conserve stay conserved** (Π, Ψ, Φ, Υ_rad, Υ_c, Υ_end:
  within 3% from 20 MA down to 1 MA and within 6% up to 60 MA; the drift is Paper II's
  correction factor on the outer radius).
  The quantities the rules do not conserve are what change.
- **The liner becomes a thin foil.** The aspect ratio goes from 6 at 20 MA to 15.5 at 4 MA
  (wall 100 µm), and the drive pressure falls from 8.2 to 1.06 Mbar.
- **Four assumptions of the reduced model fail between about 5 and 9 MA:**

  | assumption | fails below |
  |---|---|
  | the liner is compressed above solid density (polytropic model density ≥ solid) | 8.5 MA |
  | the wall is thicker than three magnetic skin depths (Be at room-temperature resistivity) | 6.6 MA |
  | the stagnation temperature is above 1 keV | 6.6 MA |
  | the preheat temperature is above 13.6 eV, so the fuel can be treated as ionised | 5.3 MA |

  With the liner index between 1.92 and 2.75 these move by up to 0.8 MA (section 5).
- **Electron magnetisation is not conserved.** The Hall parameter at 4 MA is 0.12 of its
  20 MA value. Paper I's conduction-loss model is stated for a Hall parameter above 48;
  shot z3289 has 58 at stagnation, so the scaled value is about 7.
- **Rise time proportional to current keeps the liner but not the fuel.** At 4 MA and
  20 ns the aspect ratio is 5.9 and the drive pressure 8.4 Mbar, as at 20 MA, and the
  projected stagnation temperature is 1.0 keV. The Hall parameter stays at 0.13 of the
  baseline, and the liner is 1.2 mm tall, so the circuit inductance, which the rules scale
  with the liner height, would be 1.7 nH (section 6).
- **A fixed geometry cannot conserve both Π and Ψ.** For 4 MA on a 1 mm radius liner at
  100 ns, conserving Π needs an aspect ratio of 2.0, which gives Ψ = 0.25 of the baseline;
  an aspect-ratio-6 liner has 2.4 times the baseline Π (section 8).

The same comparison for the fuel at 4 MA, 100 ns:

| quantity | 20 MA baseline | similarity-scaled 4 MA |
|---|---|---|
| preheat energy / temperature | 2.1 kJ / 48 eV | 39 J / 10.5 eV |
| ionisation energy / preheat energy (13.6 eV per atom; not in the papers' model) | 9% | 43% |
| Hall parameter, ratio to baseline | 1 | 0.12 |
| stagnation temperature, no alpha heating (projected) | 2.9 keV | 0.64 keV |
| alpha-heating parameter Υ_α, ratio to baseline | 1 | 0.007 |
| DT yield, no alpha heating (projected) | 8.6 kJ | 0.07 J (2.6e10 neutrons) |

The 20 MA column is Paper II's baseline (2D HYDRA without alpha heating for the last three rows).

## Running it

```
pip install -r requirements.txt     # mpmath only
python3 gate.py           # checks the implementation against the papers (about 15 s)
python3 diagnostics.py    # reproduces each failing check and tests what accounts for it
python3 audit.py          # prints the tables in audit_output.txt
```

Units are the papers' "convenient units": MA, ns, cm, g/cm, kJ, keV, T, Mbar.
`audit.py` labels every number as one of three kinds:

- PRESCRIBED: scaled inputs from the papers' closed forms;
- PROJECTED: a 20 MA simulation result of the papers multiplied by a similarity ratio;
- ADDED: quantities the papers do not scale (drive pressure, model liner density, skin
  depth, ionisation cost), computed here from the papers' formulas or handbook constants.

## Status of the checks

`gate.py` holds the checks and their tolerances, written before its first
run. Its verdict is **OPEN**: five of its nine checks fail the declared tolerances (G2 is two
checks, the fitted exponents and the exponents derived from them). The
tolerances have not been changed. One reference table was corrected later (G6a);
the gate as first run and its output are in `history/`. `diagnostics.py` recomputes each
failure and tests one explanation for it; an explanation is reported only if its test
passes (`diagnostics_output.txt`).

| check | result | what accounts for it |
|---|---|---|
| G1 60 MA design printed in Paper II | fails on liner height (18.04 against 18.3 mm); the other four values reproduce | Paper II's statements about the height differ among themselves: 18.3 mm in the text, 17.9 mm from its power law, 18.0-18.4 mm from its printed fuel density |
| G2 fitted exponents | fails by up to 0.03 | fit range: the gate fitted over 20-60 MA; Paper II fits over the range of its figure, 15-60 MA, and that fit reproduces all five exponents to 0.002 |
| G3 Paper I Table I, shot z3289 | 19 of 25 entries reproduce | five of the six others are accounted for (a rounded gate input; a coefficient printed to one figure, twice; an entry inherited from another; and one table value, Υ_α, that corresponds to 3.2 keV where the table's conditions give 2.7 keV). **Φ is 6% high and unexplained** |
| G4 closed forms against a numerical solution of "six invariants = baseline values" | passes | the two routes agree to 40 digits at 40-digit precision and 80 at 80 |
| G5 negative controls (wrong density exponent; wrong liner index) | pass (both are rejected) | |
| G6a DT reactivity against Bosch-Hale | passes since the amendment | the first run failed for two reasons: the gate's 5 keV reference value, typed from memory, was wrong; and Paper I misprints two coefficients (below) |
| G6b Paper I power law T^3.77 over 2-8 keV | fails (25% against 15%) | the power law is that coarse (0.90 to 1.32 of the full reactivity); the tolerance was set without checking. The audit uses the full reactivity |

No failure has been traced to an error in `maglif_similarity.py`. One is not explained.

**A misprint in Paper I.** Its Eq. for the DT reactivity lists C3 = 65.189e-3 keV⁻¹ and
C4 = 4.6054e-3 keV⁻². Two reproductions of the table it cites (Atzeni and Meyer-ter-Vehn)
give 75.189e-3 and 4.6064e-3, which are the Bosch-Hale values; with them the formula
matches Bosch-Hale to 5e-5, with the printed ones it is up to 2.4% high near 10 keV. The
book and the 1992 Bosch-Hale paper were not opened; the sources actually read are listed
in `maglif_similarity.py`.

## Limits

- The rules are evaluated outside the 15-60 MA range in which Paper II tests them against
  simulations. Below 15 MA nothing here has been compared with a simulation or a shot.
- The breakdown currents come from the reduced model's own assumptions, not from physics
  it lacks (laser preheat delivery, mix, the Nernst effect).
- The skin depth uses the room-temperature resistivity of beryllium (36 nΩ m). A heated
  liner is more resistive, so the field diffuses further than this estimate.
- The rise-time rows use Paper I's general rules. They have not been compared with
  Paper III of the series, which treats rise-time scaling.
- G4 checks the algebra of the implementation, not the physics of the model.

## Files

`maglif_similarity.py` (the formulas, each with its location in the TeX source), `gate.py`,
`diagnostics.py`, `audit.py`, their saved outputs, and `history/` (the gate, diagnostics
and outputs of the first run; dates were removed from their file names and from one header
line).
