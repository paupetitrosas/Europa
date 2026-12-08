# Pulse design for objectives other than χ

Part of [diffimplode_repro](../README.md).

The paper optimises the laser pulse for χ_noα (its Eq. 11), a measure of how close an
implosion is to ignition. An experiment far below ignition scale is more likely to be judged
by how much energy reaches the fuel, or by how far the fuel is compressed. This study reruns
the pulse optimisation of the paper's Fig. 5 target with those two quantities as the
objective and compares the pulses with the χ-optimal one, at 25 kJ and at 2.5 kJ of laser
energy.

## Results

1. **Areal density and χ need different pulses.** The pulse optimised for peak areal
   density reaches 43–54% more of it than the χ-optimal pulse at 25 kJ and 49–65% more at
   2.5 kJ (the ranges cover 1 to 8 times the zones). Its shell is half as fast (332
   against 648 km/s at 25 kJ), its χ is 75% lower and its yield 84 times lower. At 25 kJ it
   also converges further than the χ design, by 3% with the zones of the optimisation and
   by 12% with 8 times as many, although the objective penalises exactly that.
2. **The χ-optimal pulse is within about 6% of the best fuel energy found.** The best pulse
   for the energy of the gas fill gains 6.2% over the χ-optimal pulse at 25 kJ (with 8
   times the zones, and still falling as zones are added) and 5.5% at 2.5 kJ. It has 58%
   and 43% less χ.
3. **For fuel energy, the optimiser first returned a gain that was numerical error.** With
   the campaign's settings (120 zones, time step capped at 1 ps) the fuel-energy gain at
   25 kJ was 12%, and a second run from a different start agreed with it to 0.02%.
   Re-evaluated with a smaller time step and more zones, the gain lies between +1.8% and
   −1.3%, inside the 2% set in advance as the smallest difference to report. The 6.2% of
   result 2 comes from continuing the optimisation with twice the zones.
4. **The three pulses differ before the main drive.** In each, the power rises through half
   its limit about 0.7 ns before the burn-weighted time and stays above it for 0.7 to
   1.0 ns (times at 25 kJ). The χ pulse has a foot that starts at 0.001 TW and rises over
   the 2.4 ns before the main drive. The areal-density pulse has a foot 24 times higher
   that starts 1.5 ns earlier. The fuel-energy pulse has no foot: a 7 ps spike, 0.3 ns at
   low power, then full power.
5. **At one tenth of the energy the same pattern holds**, with pulses that start at the
   scaled times of the 25 kJ ones.
6. **Of the two predictions written before the runs, one was wrong in both parts and the
   other held in one part** ([Predictions](#predictions)).

![Pulses for the three objectives](../figures/objective_study_pulses.png)

Laser power against time measured from the burn-weighted time, on linear (top) and
logarithmic (bottom) axes, for the designs as optimised with 120 zones. Each line ends
where the simulation ends. Dashed lines: the same optimisation from a second starting pulse.

## Setup

The target is that of the paper's Fig. 5: outer radius 400 µm, 9.02 µg of DT ice around a
gas fill. The pulse is the paper's bounded pulse (Eqs. 13–15): 500 parameters, each the
power at one knot; at most 25 TW; the time axis is stretched so that the energy is exactly
25 kJ. The optimiser and its four stages are those of `scripts/campaign_bounded.py`. Only
the maximised quantity changes (`scripts/objective_study.py`, `diffimplode/objectives.py`):

| name | quantity |
|---|---|
| χ | χ_noα of Eq. 11, as in the paper |
| fuel energy | the largest internal energy that the gas fill reaches during the run |
| areal density | the largest areal density of gas and ice together during the run, minus 50 × (CR/CR_ref − 1)² when the convergence ratio CR exceeds that of the reference design |

Terms used below:

- **Zones.** The optimisation ends with 43 Lagrangian zones in the gas and 77 in the ice.
  "Twice the zones" means 86 + 154.
- **Burn-weighted time.** The mean time weighted by the fusion rate. Each simulation ends
  0.45 ns after it.
- **Convergence ratio.** The initial radius of the gas–ice interface divided by its
  smallest radius.
- **Shell speed.** The largest inward speed of the ice, averaged over its mass.
- **Fuel energy.** The internal energy of the gas fill only, without the ice.
- **Reference design.** The χ-optimal pulse that the campaign found for this target
  (χ = 0.5803). Each objective is divided by its value for the reference design, so that
  the smoothness term of the paper's Eq. 17 has the same weight in every run.

The second scale has one tenth of the laser energy. Lengths and times are multiplied by
s = 0.1^(1/3) = 0.464, masses by s³ and powers by s²: R = 186 µm, 0.90 µg, 2.5 kJ, at most
5.4 TW, and the simulation ends 0.21 ns after the burn-weighted time. For ideal
hydrodynamics this scaling reproduces the implosion exactly (tested to 1e-8 in
`tests/test_objectives.py`). Heat conduction, electron–ion equilibration and bremsstrahlung
do not scale, so the designs can differ.

The header of `scripts/objective_study.py` states three checks (G1–G3), two questions (Q1,
Q2) and two predictions (H1, H2). It was written before the first optimisation run; the
commit that adds the script precedes the commit that adds the run outputs. Its rule for
differences: the same optimisation is run from two starting pulses, the difference between
the two results is the spread, and two objectives are said to differ in a quantity only if
they differ by at least twice the spread and by at least 2%. The spreads were measured at
25 kJ only and are applied to 2.5 kJ as well.

Five things were added after the first results were seen, and are marked as such below:
the pulse descriptors measured from the burn-weighted time, the second starts for fuel
energy and areal density, the re-evaluations with more zones and with smaller time steps,
and the continuation runs.

## Designs as optimised

All numbers in this section are for 120 zones, the resolution of the optimisation. The loss
is L(A|B) = 1 − score_A(design optimised for B) / score_A(design optimised for A).

25 kJ:

| pulse optimised for | χ | yield | peak ρR (mg/cm²) | fuel energy (J) | convergence ratio | shell speed (km/s) |
|---|---|---|---|---|---|---|
| χ | 0.580 | 2.35e15 | 271 | 147.6 | 49.4 | 648 |
| fuel energy | 0.229 | 8.42e14 | 107 | 165.8 | 33.7 | 649 |
| areal density | 0.148 | 2.81e13 | 417 | 50.9 | 50.8 | 332 |

| loss in %, scored on ↓, optimised for → | χ | fuel energy | areal density |
|---|---|---|---|
| χ | 0 | 60.5 | 74.6 |
| fuel energy | 10.9 | 0 | 69.3 |
| areal density | 33.2 | 73.7 | 0 |

2.5 kJ:

| pulse optimised for | χ | yield | peak ρR (mg/cm²) | fuel energy (J) | convergence ratio | shell speed (km/s) |
|---|---|---|---|---|---|---|
| χ | 0.294 | 1.31e14 | 125 | 13.8 | 53.2 | 666 |
| fuel energy | 0.161 | 6.08e13 | 71 | 14.6 | 40.6 | 650 |
| areal density | 0.049 | 3.78e11 | 206 | 3.5 | 55.6 | 282 |

| loss in %, scored on ↓, optimised for → | χ | fuel energy | areal density |
|---|---|---|---|
| χ | 0 | 45.4 | 83.2 |
| fuel energy | 5.7 | 0 | 75.7 |
| areal density | 37.8 | 64.8 | 0 |

Two entries at 25 kJ do not survive the re-evaluation of the
[next section](#re-evaluation-with-smaller-time-steps-and-more-zones): the 10.9% loss in
fuel energy of the χ design, and the 33.2% loss in areal-density score of the χ design. The
areal-density scores include the convergence penalty.

## Re-evaluation with smaller time steps and more zones

These checks were added after the runs. Every final design was re-evaluated with 2, 4 and 8
times as many zones and a smaller cap on the time step, with the end time unchanged
(`scripts/summarize_objective_study.py --resolution`; all numbers in
`results/objective_study/resolution.md`). The designs at 25 kJ were also continued: one
more optimisation stage with twice the zones and a 0.25 ps cap, started from the design as
optimised (`scripts/objective_study.py run ... --refine 2`).

**Fuel energy at 25 kJ.** Fuel energy in joules of the χ design and of the fuel-energy
design, as optimised (left) and continued (right):

| zones | time-step cap (ps) | χ design | fuel-energy design | difference | χ design, continued | fuel-energy design, continued | difference |
|---|---|---|---|---|---|---|---|
| × 1 | 1 | 147.6 | 165.8 | +12.3% | 148.8 | 139.0 | −6.6% |
| × 1 | 0.25 | 147.6 | 156.1 | +5.8% | 148.8 | 163.9 | +10.1% |
| × 2 | 0.25 | 150.1 | 152.8 | +1.8% | 151.3 | 164.6 | +8.8% |
| × 4 | 0.0625 | 150.7 | 150.2 | −0.3% | 151.9 | 162.9 | +7.2% |
| × 8 | 0.0625 | 150.9 | 149.0 | −1.3% | 152.1 | 161.5 | +6.2% |

The fuel-energy pulse opens with a spike in its first knot: 5.4 TW, falling to 0.2 TW at
the second knot 7.4 ps later, about 0.02 kJ. The solver takes its time step from the
Courant condition with a cap of 1 ps, and in the cold fuel at the start of the run the cap
is the smaller of the two. `results/objective_study/timestep.md` gives the fuel energy of
three pulses against the cap, with 120 zones:

| pulse | cap 1 ps | 0.25 ps | 0.0625 ps | 0.0156 ps |
|---|---|---|---|---|
| χ design | 147.6 | 147.6 | 147.5 | 147.4 |
| fuel-energy design | 165.8 | 156.1 | 155.9 | 155.8 |
| fuel-energy design with the first knot set to the second | 141.6 | 141.5 | 141.2 | 141.2 |

The spike raises the fuel energy by 10% when the time step resolves it (155.8 against
141.2 J), and by 17% with the 1 ps cap. The cap matters only for the pulse with the spike.
The 12% gain of the optimised design was therefore part time-step error (9.7 of 18.2 J).
More zones remove the rest.

The run from the second start has the same features (spike of 5.7 TW, fuel energy equal to
0.02%). Agreement between two starts did not detect this error, because both runs
maximised the same inaccurate function.

The continued design keeps the spike (6.3 TW) and the main drive. Its fuel energy with
twice the zones depends on the cap by 0.07% (164.60, 164.57 and 164.49 J for caps of
0.25, 0.0625 and 0.0156 ps). Its gain over the continued χ design falls from 8.8% at the
resolution it was optimised at to 6.2% with 8 times the zones, by one point at the last
doubling. The gain is still falling there, and this study does not determine its limit.

**Fuel energy at 2.5 kJ.** The gain of the design as optimised is 6.0% with the campaign's
settings and 5.5% with 2, 4 and 8 times the zones.

**χ.** The losses in χ move by at most 6 points: 54.8–60.5% (fuel-energy design) and
74.6–76.3% (areal-density design) at 25 kJ, 42.0–45.4% and 83.2–84.6% at 2.5 kJ. The value
of χ itself is not converged: for the χ design at 25 kJ it is 0.580, 0.609, 0.629 and 0.640
with 1, 2, 4 and 8 times the zones. The campaign's 120 zones (43 + 77) match the 120 of
the paper's Fig. 5 (42 + 78), so the comparison with the paper in the README is made at the
paper's resolution.

**Areal density.** Peak ρR and convergence ratio of the areal-density design as optimised,
relative to the χ design at the same resolution:

| zones | 25 kJ: ρR | 25 kJ: convergence ratio | 2.5 kJ: ρR | 2.5 kJ: convergence ratio |
|---|---|---|---|---|
| × 1 | +54% | +2.9% | +65% | +4.5% |
| × 2 | +48% | +5.7% | +55% | +1.7% |
| × 4 | +44% | +8.9% | +51% | +0.8% |
| × 8 | +43% | +12.1% | +49% | +0.4% |

The penalty on convergence is a soft one, and at 25 kJ the areal-density design already
converges 2.9% further than the reference with 120 zones. With more zones its convergence
ratio rises by about 4% at each doubling (50.8, 53.1, 55.5, 57.7), faster than that of the
χ design (49.4 to 51.4). With 8 times the zones the penalty outweighs the gain in ρR, and
the areal-density design has a lower areal-density score than the χ design. The continued
areal-density design behaves the same way (ρR +47%, convergence ratio +9.8% with 8 times
the zones). So at 25 kJ the extra ρR is established, and the claim that it comes at the
convergence of the χ design is not. At 2.5 kJ the convergence ratios of the two designs
agree within 2% from twice the zones on, and the gain in ρR is 49% with 8 times the zones.

## Pulse shapes

The header of `objective_study.py` names two descriptors: the pulse length, and τ_E, the
energy-weighted mean time divided by the pulse length. Both turned out to be unusable. The
500 knots also describe the power after the end of the simulation. That part has no effect
on any objective, and the two χ runs from different starts, whose χ agree to 0.05%, differ
by 22% in pulse length and in τ_E.

The descriptors below were chosen after seeing this. They use only the simulated part of
the pulse and measure time back from the burn-weighted time. The two χ runs agree on the
times and energy fractions to 1.5% and on the foot power to 12%. The foot power is read
2 ns before the burn-weighted time at 25 kJ and 0.93 ns before at 2.5 kJ.

| | pulse optimised for | 1% of the energy delivered (ns before) | 50% delivered (ns before) | foot power (TW) | energy before the burn-weighted time | energy before the end of the simulation |
|---|---|---|---|---|---|---|
| 25 kJ | χ | 0.78 | 0.25 | 0.0027 | 74% | 98% |
| | fuel energy | 0.75 | 0.38 | pulse not started | 66% | 73% |
| | areal density | 1.24 | 0.30 | 0.065 | 70% | 89% |
| 2.5 kJ | χ | 0.35 | 0.12 | 0.0005 | 75% | 99% |
| | fuel energy | 0.35 | 0.15 | pulse not started | 68% | 81% |
| | areal density | 0.60 | 0.17 | 0.015 | 77% | 85% |

- **Part of the energy arrives after the simulation ends.** The parameterisation fixes the
  pulse energy at 25 kJ, and the fuel-energy pulses place 19–27% of it after the end of the
  simulation, the areal-density pulses 7–15% (second starts included). That energy cannot
  affect the result. A comparison at equal energy delivered before the burn-weighted time
  was not made.
- **Scaling.** The time at which 1% of the energy has been delivered, multiplied by s,
  predicts the 2.5 kJ values to 4% (0.36, 0.35 and 0.58 ns against 0.35, 0.35 and 0.60).
  The other descriptors scale less well: the time of 50% is 13% and 15% off for the
  fuel-energy and areal-density pulses.
- **Second starts** (25 kJ) reproduce the foot and the main drive of each pulse (dashed
  lines in the figure). The dip in the main drive of the fuel-energy pulse sits at a
  different time in the two starts, and their times of 50% differ by 18%.

## Checks

- **G1, replication.** The χ run at 25 kJ gives χ = 0.58034. The campaign's run for the
  same target gave 0.58032. Passed (criterion: within 1%).
- **G2, spread.** Two χ runs at 25 kJ, from a ramp and from a flat pulse, differ by 0.05%
  in χ, 0.7% in fuel energy, 1.6% in peak ρR, 0.2% in convergence ratio, 0.8% in shell
  speed and 2.9% in yield. Second starts for the other two objectives, added later, differ
  by 0.02% in fuel energy and 0.6% in peak ρR. Under the rule, these comparisons count as
  "no difference": the fuel energy of the fuel-energy design as optimised against the χ
  design with 2, 4 and 8 times the zones (+1.8%, −0.3%, −1.3%); the convergence ratios of
  the areal-density and χ designs at 2.5 kJ from twice the zones on; the shell speeds of
  the fuel-energy and χ designs at 25 kJ; and τ_E.
- **G3, end time.** Extending each run by 0.3 ns (× s at 2.5 kJ) leaves the three extremes
  unchanged to all digits for all nine designs: the time steps before the original end
  time are the same, and every extreme is reached before it.
- **Replay.** For each run, the best score in its log equals the score recomputed from the
  saved design to four decimals (`results/objective_study/summary.json`).
- **Scaling and gradients.** `tests/test_objectives.py`: the scaling is exact for ideal
  hydrodynamics and fails when either of two parameters of the drive, the beam radius and
  a small power offset, is left unscaled. The gradients of the three new quantities agree
  with finite differences to 1%, in a test with a fixed time step; the optimisations use
  the Courant step.
- **Shortfall.** At 2.5 kJ the χ run ends 0.8% below the χ of the 25 kJ reference design
  scaled down, so the optimum at that scale is located no better than that.

## Predictions

- **H1: the areal-density design delivers its energy later than the χ design and has a
  lower shell speed.** The speed is lower (332 against 648 km/s; 282 against 666 at
  2.5 kJ). The timing is undecided. In the descriptor named in advance, τ_E is 38% higher
  at 25 kJ and 44% higher at 2.5 kJ, both below twice the 22.3% spread (the second by less
  than a point). Measured from the
  burn-weighted time, the areal-density pulse starts earlier at both scales; it delivers
  less of its energy before that time at 25 kJ (70% against 74%) and more at 2.5 kJ (77%
  against 75%).
- **H2: the fuel-energy design has a higher shell speed and a higher convergence ratio than
  the χ design.** Both wrong. The speed is the same at 25 kJ (649 and 648 km/s) and 2.4%
  lower at 2.5 kJ (650 against 666). The convergence ratio is a third lower at 25 kJ (33.7
  against 49.4) and a quarter lower at 2.5 kJ (40.6 against 53.2).
- **Q2: do the losses change at one tenth of the energy?** The pattern is the same. For the
  designs as optimised, the loss in χ of the fuel-energy design is smaller at 2.5 kJ (45.4%
  against 60.5% with 120 zones, 42.8% against 54.8% with 8 times as many) and that of the
  areal-density design larger (83.2% against 74.6%, and 84.6% against 76.3%).

## Limits

- **Laser drive.** The model is a laser-driven sphere. The pulse shapes say nothing about a
  current-driven target; the transferable parts are the method and the observation that the
  choice among these three objectives changes the design.
- **One dimension.** There is no instability in the model. The penalty on convergence is
  the only stand-in for one, and at 25 kJ it did not hold the convergence at the
  reference value.
- **Resolution.** χ rises by 10% from 1 to 8 times the zones and is still rising. The
  fuel-energy gain at 25 kJ is 6.2% with 8 times the zones and its limit is not known.
- **The spike.** The spike that opens the fuel-energy pulse is one knot wide, the narrowest
  feature that the 500 knots can describe. Its best shape is not resolved.
- **Local optimiser.** There are two starts per objective at 25 kJ and one at 2.5 kJ.
  Better designs may exist for any of the objectives.
- **One target, one pair of limits.** Other masses, radii, peak powers or energies were not
  tried.
- **The model's known deviations** from the paper apply here too ([deviations.md](deviations.md)).

## Reproduce

From `diffimplode_repro/`, each run on one core:

```
python scripts/objective_study.py reference
python scripts/objective_study.py run chi full        # also: egas, rhor; tenth; --init flat
python scripts/objective_study.py run egas full --refine 2
python scripts/summarize_objective_study.py
python scripts/summarize_objective_study.py --resolution
python scripts/summarize_objective_study.py --timestep
```

The twelve optimisation runs took 11.7 hours in total, each pinned to one core (648 to 933
evaluations per four-stage run, 106 to 201 per continuation). Outputs are in
`results/objective_study/` and logs in `logs/objective_study/`.
