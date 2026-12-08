# Diagnostics

Part of [diffimplode_repro](../README.md).

## Diagnostic: is the gap in Figs. 4–5 the optimiser or the model?

*Uncorrected model.* `campaign_bounded.py --init reference --first_stage 3`
started the same optimiser from the paper's fitted best pulse (Eqs. 18–19, converted to θ)
instead of the paper's initial ramp. This is not the paper's protocol, and these runs are
not used in any figure. χ rose from 0.297 to 0.404 on the paper's target and from 0.495 to
0.542 on target 6 (`results/campaign_refinit*/`),
so the gradients worked in the compressive basin, and the shock-flash designs of the
uncorrected campaign came from its start. With the corrected model the optimiser reaches
the compressive basin from the paper's ramp ([results notes](results-detail.md)), so this diagnostic is
superseded.

## Diagnostic: cause of the gap

`scripts/gap_diagnosis.py` runs the paper's best pulse on the paper's best target with one
model choice changed at a time. The hypotheses were written in its header before the first
run; H9–H11 were added after the baseline run and are marked as such. The corrections were
applied at run time during the diagnostic; since the units fix they are the
library defaults ([change log](CHANGELOG.md), "the corrected model becomes the default").

**1. The conductivities were 1/eV too large (now fixed).** Before the fix,
`kappa_e` and `kappa_i` returned n·T[erg]·τ/m, which is the Braginskii coefficient for
q = −κ∇(kT). The solver uses it as q = −κ∇T with T in eV, which needs one more factor `EV`.
- At ρ = 1 g/cc and T = 1 keV the uncorrected code gave κ_e = 1.530e28. The Epperlein–Haines / NRL
  value (γ0 = 3.2 for Z = 1, the coefficient this code uses; the paper cites both sources
  for its transport coefficients) is 2.452e16 erg/(cm s eV), Braginskii's γ0 = 3.16 gives
  2.42e16, and Spitzer's 1.84e-5 T^{5/2}/lnΛ gives 2.448e16. The ratio is
  6.242e11 = 1/`EV`. For κ_i the ratio is 1/`EV` exactly.
- `tests/test_physics.py::test_spitzer_conductivity_value` then computed its expected value
  from the same expression, so it could not detect this. It now compares with Spitzer's
  formula ([change log](CHANGELOG.md), "the corrected model becomes the default").
- Effect in the uncorrected model: the heat flux sat on the flux limiter wherever any
  gradient existed. In the baseline run the whole shell is isothermal at 0.54 keV at bang time, no ice enters the
  hot spot (0.10 µg at 5 g/cc), and the gas ions are at 130 keV. With the limiters off the
  uncorrected model collapses (variant `fl_off`).

**2. The target in Fig. 5 holds 9.02 µg of ice; the text gives a stagnated mass of
7.76 µg.** The figures in the arXiv source of the paper are vector PDFs. The curves of
Fig. 5 were read from the plotted coordinates, which fixes them to within the plotting
precision (`results/gap_diag/paper_fig5_digitised.npz`). An independent extraction of the
initial radii and the bang-time density profile reproduces that file to 0.015 µm and
1e-4 g/cc. The paper is distributed under arXiv's non-exclusive licence; no figure, text or
file of the paper is redistributed here, only these numbers read from it.
- The initial node radii are 42 equal-mass gas zones out to R_in = 381.2 µm, then 78
  equal-mass ice zones out to 400 µm. This code used 43 + 77 zones with matched zoning and
  R_in = 384 µm.
- The bang-time density profile has one point per zone. Integrated, it gives 0.1155 µg per
  ice zone and 9.02 µg of ice in total. The initial shell volume times 0.25 g/cc gives
  9.0 µg as well; 0.25 g/cc is this work's assumption, as the paper does not state the ice
  density or the inner radius.
- The gas is 0.116 µg, which is 5.0e-4 g/cc over the gas volume (this code had 6e-4).
- The text reports the best design as "outer fuel radius of 400 um and stagnated mass of
  7.76 ug". With the quoted yield and ρR, Eq. 11 gives χ = 0.527 for 7.76 µg (0.500 for
  9.02 µg), so the paper's χ divides by 7.76 µg. The model description says "we only
  consider the unablated fuel which has mass equal to the stagnated mass". The paper does
  not define how the stagnated mass is computed.
- One reading consistent with both numbers (a reading, not established): 7.76 µg is a
  mass diagnosed at stagnation, and 9.02 µg the sampled ice mass. In the bang-time profile
  of Fig. 5 the mass at densities above 0.1 ρ_max is 7.65 µg, within one zone of 7.76 µg;
  the outermost ~11 ice zones are at lower density. This code takes the simulated ice mass
  from the figure (9.02 µg). With 7.76 µg of ice the bang time here is 1.76 ns; with
  9.02 µg it is 1.82 ns (paper 1.83).

**3. With both corrected, the remaining gap is ion heat conduction.** With the default
harmonic limiter (f = 0.06) on the ions, the gas ions cannot cool and stay near 145 keV.
With the ion limiter off the hot spot matches Fig. 5.

| variant (fitted pulse) | Y / 1e15 | ⟨ρR⟩ | bang (ns) | ρ_max (whole run) | T_i, T_e at 1 µm (keV) | ρ at 1 µm | r of ρ peak (µm) |
|---|---|---|---|---|---|---|---|
| paper (text, Fig. 5) | 1.93 | 190 | 1.83 | 713 (at bang time) | 13.1, 7.6 (at 1.16 µm) | 42.8 (at 1.16 µm) | 21.2 |
| uncorrected model, the default before the units fix (`base`) | 0.41 | 178 | 1.77 | 739 | 130, 6.0 | 5.1 | 13.9 |
| κ corrected (`kfix`) | 1.05 | 106 | 1.76 | 640 | 151, 7.4 | 3.7 | 23.5 |
| κ corrected + Fig. 5 target and zoning (`kfix_paper`) | 1.15 | 149 | 1.82 | 831 | 145, 7.8 | 5.2 | 20.9 |
| … + ion limiter off (`kfix_paper_fli_off`) | 2.31 | 201 | 1.82 | 836 | 14.7, 8.1 | 48 | 20.5 |
| … + electron limiter 0.15 (`kfix_paper_fli_off_fle_0.15`) | 2.06 | 204 | 1.82 | 867 | 13.3, 7.6 | 49 | 20.5 |
| … + both limiters off (`kfix_paper_fl_off`) | 1.90 | 205 | 1.82 | 874 | 12.3, 7.3 | 49 | 20.5 |
| Fig. 5 target, κ not corrected (`paper`) | 0.54 | 302 | 1.84 | 1200 | 77, 5.9 | 9.8 | 11.4 |

`python scripts/gap_diagnosis.py table` prints all variants. The ρ_max column is the
maximum over the whole run (`rho_max` in `results/gap_diag/<variant>.json`); the peak at
bang time is `rho_peak_bang` in the same files (822 g/cc for `kfix_paper_fli_off`).
Driving with the digitised optimised pulse instead of the fitted form lowers the yield by
0.3–1.6% (`--pulse paper`; `results/gap_diag/*@paperpulse.json`).

**What this does not settle.**
- The paper says its conduction is flux-limited but gives neither the form nor the value.
  Several limiter settings land within 20% of the paper's yield, so the paper's setting
  cannot be identified from this.
- ρ_max is 17–23% above the paper's 713 g/cc over the whole run (15–18% at bang time: 822–843 g/cc),
  and the shell is colder (0.07–0.08 keV against 0.13–0.14 keV at bang time). The
  substitute EOS is a candidate; this was not tested.
- The closeness of the uncorrected model's ρ_max to the paper's (739 over the run, 649 at
  bang time, against 713 at bang time) came from two errors offsetting: a lighter shell,
  heated by the runaway conduction.

**4. The unstable adjoint ([item 6](deviations.md)) is a consequence of the same error.** With the flux
pinned to the limiter, the lagged conductance is f·q_FS/|∇T|, which is singular as the
profile flattens. `scripts/gap_adjoint_check.py` compares the exact gradient of χ
(nothing frozen, adaptive Δt) with a central finite difference along itself, on the
Fig. 5 target:

| conductivity | limiters (ion, electron) | design | exact gradient | FD / \|g\| |
|---|---|---|---|---|
| uncorrected | 0.06, 0.06 | initial ramp | finite | 0.80–0.81 |
| uncorrected | 0.06, 0.06 | paper's fitted pulse | NaN | — |
| corrected | 0.06, 0.06 | initial ramp | finite | 0.996 |
| corrected | 0.06, 0.06 | paper's fitted pulse | finite | 0.90–0.98 |
| corrected | off, 0.06 | initial ramp | finite | 0.997 |
| corrected | off, 0.06 | paper's fitted pulse | finite | 1.0004–1.0006 |
| corrected | off, off | paper's fitted pulse | finite | 1.004–1.005 |

At these designs the corrected model needs no frozen coefficient.

**5. With the corrected model, the optimiser reaches a compressive design from the paper's
ramp.** `scripts/gap_campaign.py` ran the unchanged optimiser and schedule ([item 7](deviations.md)) from
the initial ramp on the Fig. 5 target (400 µm, 9.02 µg;
`results/gap_diag/campaign_kfix_fig5/`) and on Sobol targets 0–4
(`results/gap_diag/campaign_kfix/`, copied into `results/campaign_v3/`). Each run used its
full budget (904–916 evaluations, 3.2–4.2 h on one core) with no invalid evaluation.

| Fig. 5 target | paper's design | paper's fitted pulse, this model | optimised here |
|---|---|---|---|
| χ, divided by the simulated mass (9.14 µg) | — | 0.548 | 0.580 |
| χ, divided by the paper's stagnated mass (7.76 µg) | 0.527 | 0.579 | 0.613 |
| yield | 1.93e15 | 2.31e15 | 2.35e15 |
| ⟨ρR⟩ (mg/cm²) | 190 | 201 | 219 |
| peak neutron production (ns) | 1.83 | 1.82 | 3.13 |
| peak ρ at bang time (g/cc) | 713 | 822 | 885 |
| rise fit β1, β2, t_rise (ns) | 5.4, 2.9, 1.1 | — | 3.9, 1.9, 2.41 |
| foot power (TW) | 0.014–0.019 over 0.05–0.5 ns (digitised Fig. 5; 0.015 is the fixed P0 of its fit) | 0.015 | 1.0e-3 (fitted P0; the parameterisation's lower bound is 1.1e-3) |

- The design is a continuous rise to a flat top with burn at stagnation
  (`python scripts/plot_implosion.py --campaign results/gap_diag/campaign_kfix_fig5 --figs 5 --suffix _paper_target`
  draws it to `figures/fig5_paper_target.png` and writes
  `results/fig5_paper_target_summary.npz`), not the shock-flash design of the uncorrected
  model. The logged best χ (0.5803) equals the value recomputed from the saved θ.
- χ in this code divides by the total simulated mass (9.14 µg); the paper's divides by its
  stagnated mass, 7.76 µg. Both are given above (recomputed from
  `results/gap_diag/kfix_paper_fli_off.json` and the best line of
  `results/gap_diag/campaign_kfix_fig5/target_00.jsonl`).
- **It is not the paper's pulse.** The foot sits on the lower bound of the parameterisation
  (25 TW × ½(1 + tanh(−5)) = 1.1e-3 TW), 14× below the paper's foot, and the rise takes
  2.2× longer. Why the paper's optimum keeps a higher foot is not explained here; the
  substitute EOS, which is degenerate at both starting temperatures ([item 1](deviations.md)), is a
  candidate and was not tested.
- χ rose from 0.468 to 0.579 in stage 3 (T0 1 → 0.1 eV) and by 0.001 in stage 4.
- Sobol targets 0–4, best χ, uncorrected (`campaign_v2`) → corrected: 0.243 → 0.434,
  0.002 → 0.459, 0.161 → 0.474, 0.171 → 0.560, 0.202 → 0.390. Target 1 had stalled at its
  starting design in the uncorrected model.
