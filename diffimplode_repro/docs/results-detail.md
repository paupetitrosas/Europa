# Results: notes per figure

Part of [diffimplode_repro](../README.md). The results table and the model check are on the front page.

All implosion results below are from the corrected model (conductivity units fixed, Fig. 5
target and zoning, ion flux limiter off, nothing frozen in the adjoint; [change log](CHANGELOG.md)).
The uncorrected results are in `results/uncorrected_kappa/` and
`results/campaign_v2/`.

**Figs. 2–3 (Sod).** These features that the paper describes appear:
- the error minimum at the finite-difference time step;
- smooth Q giving far smaller gradient errors than conditional Q for uniform pressure
  (with ε = 1e-14; with ε = 1e-20 the two are a factor 2 apart, [item 14](deviations.md));
- growth of the gradient error as Δt approaches the stability limit (slower than in the
  paper; [item 14](deviations.md) and `figures/fig2_comparison.png`);
- an inverse-design loss that falls below the loss of the true initial conditions.

One does not: the paper finds the smoothed viscosity beneficial "when operated at ≲ 0.1 of
the CFL stable forward time step". Here the gradient error stays within a factor 100 of
its plateau up to 0.72 of each member's forward limit. The time integrator decides this:
with a forward-Euler step in place of the leapfrog the structure of the paper's Fig. 2
appears, though not its levels ([item 14](deviations.md), `figures/fig2_euler_comparison.png`).

The numbers differ. The paper's values below were read from the vector data of its
figures in the arXiv source; the values here are from `results/fig3.npz` and
`results/fig2_sigma1_eps14.npz`.

| | paper | here |
|---|---|---|
| Fig. 3, loss with the true initial conditions | ≈ 1.13e-4 | 4.58e-5 (MSE) |
| Fig. 3, lowest loss | ≈ 8.7e-5 | 2.88e-5 (MSE) |
| Fig. 2, uniform P, conditional / smooth at Δt/Δt_stable = 1e-3 | ≈ 4e3 (medians) | 2.2e4 (means) |
| Fig. 2, the same at Δt/Δt_stable = 0.064 | ≈ 2e2 | 6.6e4 |
| Fig. 2, random P, largest Δt/Δt_stable with a finite result | 1 | 0.256 with Δt_stable of the unperturbed state (9 of 10 members non-finite at 0.36); 1 with each member's measured limit ([item 14](deviations.md)) |

The paper does not say whether its plotted Fig. 3 loss includes the regularisation term
(Eq. 5); the values here are the MSE (Eq. 4).

**Figs. 4–5 (bounded-pulse campaign).** All 16 targets are complete. Targets 5, 11 and 15
were killed by the out-of-memory killer during the run and restarted from scratch.
- **χ.** The top 10 reach χ = 0.42–0.66, against 0.16–0.29 with the uncorrected model
  (campaign v2). Every one of the 16 targets ends higher than in v2. Five have a logged
  χ above the paper's best of 0.527: targets 14 (0.659), 6 (0.618), 12 (0.588), 3 (0.560)
  and 11 (0.537). The logged χ divides by each target's whole simulated mass (ice and gas);
  the paper's χ divides by a stagnated mass, which the paper does not define further. A
  like-for-like value needs a stagnated-mass diagnostic, which the campaign logs do not
  contain. Dividing by a smaller stagnated mass would raise the values here (by 5.7% for
  the ratio 7.76 / 9.14 µg of the paper's Fig. 5 target; not computed per target). For the
  paper's own target and pulse this model gives χ 4% above the paper's with the simulated
  mass and 10% above with the paper's 7.76 µg ([model check](../README.md#model-check)). The targets differ, so
  this is the paper's level, not a better design.
- **Compressive designs.** The burn-weighted time of the best designs of the 14 targets that did not stall is
  1.9–4.0 ns, with
  burn at stagnation. The uncorrected campaign found shock-flash designs instead (burn at
  0.7–1.35 ns, before the shell stagnates).
- **The jump at the T0 drop.** χ jumps when T0 falls from 1 to 0.1 eV (start of stage 3,
  function evaluation ~450), e.g. target 6 from 0.47 to 0.62 and target 3 from 0.38 to 0.56. The paper
  describes this "rapid rise"; the uncorrected model barely showed it.
- **Two stalled targets.** Targets 13 and 5 stay at χ 0.098 and 0.115, where their starting
  ramps give almost no yield (v2 had five such targets with best χ < 0.04: targets 1, 5,
  9, 10 and 13, `results/campaign_v2/target_XX.jsonl`).
- **Not converged.** Nine of the 16 targets found their best χ in the last two evaluations
  of their ~900-evaluation budget (723–919 function evaluations per target,
  `results/campaign_v3/target_XX.jsonl`). The paper reports convergence in O(1000) epochs; its
  Fig. 4 x axis runs to 2000 epochs and its top-10 trajectories end between about 940 and
  2000.
- **Gradient norms** are noisy in stages 3–4, as the paper reports near the optimum, without
  the off-scale spikes of v2.
- **Fig. 5.** The best design (target 14: R 328 µm, 5.45 µg) gives χ 0.659, Y 2.06e15,
  ⟨ρR⟩ 218 mg/cm², bang 2.22 ns and ρ_max 1074 g/cc. Its pulse is a very low foot
  (≈ 1.5e-3 TW) followed by a Gopalaswamy-type rise: the fit with free foot power gives
  β1 4.2, β2 2.2, t_rise 1.68 ns, rms of log P 0.09 (paper: 5.4, 2.9, 1.1 ns, foot
  0.015 TW, a fixed parameter of the paper's fit). The rise is steeper than Nuckolls'
  isentropic drive. The paper says its optimised pulse "resembles" the literature result for
  isentropic compression and does not compare steepness. With the
  foot held at the paper's 0.015 TW the fit sits on its β1 = 30 bound, because the foot here
  is 10× lower.
- **The paper's own target** (`results/gap_diag/campaign_kfix_fig5/`, 400 µm, 9.02 µg, from
  the paper's initial ramp, `python scripts/gap_campaign.py 0 --target 400 9.02 --outdir results/gap_diag/campaign_kfix_fig5`): χ 0.580 divided by the simulated mass (0.613
  divided by the paper's 7.76 µg; paper 0.527), Y 2.35e15,
  ⟨ρR⟩ 219 mg/cm², ρ_max 885 g/cc, fit β1 3.9, β2 1.9, foot 1.0e-3 TW.
- **Difference from the paper: late burn.** Bang is at 2.22 ns for the best design and
  3.13 ns on the paper's target, against the paper's 1.83 ns. The designs use a foot about
  10× below the paper's and start the rise later. One candidate cause, not tested: t_stop is
  re-planned to follow the burn ([item 7](deviations.md)), so nothing in this schedule penalises later burn.
  The paper does not say how it set t_stop.

**Figs. 6–9 (NN pulses).** Same protocol as before, including the learning-rate deviation
([item 12](deviations.md)).
- **Fig. 6.** At χ = 0.2, 9 of 12 runs cross within 60 iterations: every run at widths
  16–256 and none at width 4. The fit is N = 140 w^−0.57 (paper 315 w^−0.74). All three
  width-16 points lie below the paper's curve (27–38 against 40.5). At widths 64 and 256
  the depth-4 points lie below it and the depth-2 and depth-6 points above it (width 64:
  8, 10 and 21 against 14.5; width 256: 4, 8 and 8 against 5.2;
  `results/fig6_table_0.2.txt`). The width-4 runs, for which the
  paper's own curve predicts ~113 iterations, are censored at the cap and left out of the
  fit, so the true slope is steeper than −0.57. At χ = 0.15: 10 of 12 cross,
  N = 112 w^−0.68. Depth matters little. With the uncorrected model only 4 runs crossed 0.2.
- **Fig. 7.** χ reaches 0.29–0.38 in 250 iterations (paper: ≈ 0.4 within 50 "in some cases"), and all three
  trajectories are still rising at the cap. The gauss climb is monotonic. The picket run
  drops from χ 0.274 to 0.155 at iteration 1 and oscillates until about iteration 20; the
  rect run has drops of up to 0.019 near iteration 42 and is jagged between iterations
  ~100 and 180 (`results/nn/fig7_*_s0.npz`).
- **Fig. 8.** Two kinds of pulse. Pulses 3–4 (picket and rect starts) are a foot, a ramp and
  a 25 TW flat top, with burn at the end of the drive. Pulses 1–2 are iterations 249 and
  224 of the same gauss_s0 trajectory. They reach peak power by ≈ 0.6 ns (read from the
  figure), burn at 1.54 and 1.49 ns (burn-weighted time, `results/nn/fig7_gauss_s0.npz`) and
  carry a second power spike after burn. All four
  exceed the energy budget, by 5–18% (paper: by at least 2.6%, one by 59%).
- **Fig. 9.** Fine-tuning brings all four pulses to the energy budget (E/Emax 1.000–1.001)
  and raises χ on all four, to 0.34–0.405. It removes most of the post-burn spike of pulses
  1–2 and delays their burn to 2.09 and 2.06 ns, so all four end with the same
  foot-ramp-flat-top structure. Pulses 1 and 2, which started from the same trajectory,
  end at χ 0.4055 and 0.4050 with the same shape in the figure (pointwise they differ by
  up to 38% of peak power, at the edges of the flat top), so Fig. 9 shows three distinct
  designs (`results/nn/fig9_pulse*.npz`). The paper reports that χ was not always kept; here it was. With the
  uncorrected model, fine-tuning lost χ on three of the four pulses.

## Result files that no figure uses

Result files from the uncorrected model that no figure uses:
`results/campaign_pilot/`, `results/nn_pilot/` and `results/nn_lrpilot/` (short pilot
runs of the campaign, the NN optimiser and the learning-rate choice),
`results/fig5_v1_summary.npz` (Fig. 5 replay of campaign v1) and
`results/reference_pulse_on_targets.json` (the paper's fitted pulse on every campaign
target; `scripts/reference_on_targets.py`).
