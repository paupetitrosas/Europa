# Model choices and deviations

Part of [diffimplode_repro](../README.md).

Each item lists what the paper says and what this code does instead.

1. **Equation of state.** The paper uses tables produced by the FEOS model; the tables are
   not distributed with the paper. This code uses
   an analytic, thermodynamically consistent substitute (`physics.py` docstring):
   - ideal fully ionised DT;
   - degenerate-electron interpolation, exact in both the classical and degenerate limits;
   - a cold binding pressure, so that DT ice at 0.25 g/cc and T = 0 sits at P = 0.

   Tests check P_F = 2.17 ρ^{5/3} Mbar and the consistency relation to 1e-8. At 0.1 and
   1 eV the ice is degenerate in this EOS. The 1 eV → 0.1 eV drop in T0 therefore changes
   the adiabat less than it would with FEOS (expected; not tested, as the paper gives no
   FEOS adiabat). With the uncorrected model the paper's "rapid
   rise in χ" at that point in Fig. 4 was weak, and this item was offered as the reason;
   with the corrected model the rise is strong (target 6: 0.47 → 0.62), so it was not.
2. **Bremsstrahlung.** The loss is the NRL Z = 1 formula multiplied by
   T⁴/(T⁴ + (200 eV)⁴). Without the cutoff, the cold, dense, optically thick shell radiates
   away its compression energy. The paper describes "a local radiative loss model based on
   the DT bremsstrahlung emission" and gives no formula. Retested with the corrected model (`scripts/patch_retest.py`):
   - *The cutoff is still needed.* Without it the electron temperature at the density peak
     at bang time is about 1 eV (paper's Fig. 5: 128 eV) and the peak density is 24–39%
     above the paper's. With plain viscosity as well, temperatures go negative on three of
     the four test designs.
   - *The cutoff temperature sets the shell state and little else.* From 100 to 800 eV the
     shell temperature at bang time goes from 0.30× to 2.1× the paper's and the peak density
     from 1.23× to 0.83×, while χ for the paper's pulse stays within 0.546–0.562. At the
     default 200 eV the shell is 34% colder and 15% denser than Fig. 5; at 400 eV it is 37%
     hotter and 4% less dense, so a value in between would match both (not run). The default
     was not changed: choosing it from the figure would be a calibration.
3. **Artificial viscosity.** The paper's Eq. 2 smoothing is used. The viscosity acts on the
   velocity jump minus its homologous part, and only in compressing zones ("homologous";
   `q_homologous=False` gives plain VNR, the form the paper states). In the uncorrected
   model plain VNR q heated the 30× lighter gas zones to 150–350 keV and made Ti negative
   under expansion. Retested with the corrected model:
   - *No longer needed for robustness.* Plain q runs all four test designs with no negative
     temperature and gas ions below 20 keV (`scripts/patch_retest.py`). The exact adjoint
     matches finite differences to 0.8% with plain q and to 0.06% with the homologous form.
   - *Against Fig. 5 the two forms tie* (score 0.139 against 0.137; rule in the script
     header). Homologous is closer in ⟨ρR⟩ (1.06× the paper against 0.87×) and central
     density (1.12× against 0.74×). Plain is closer in peak density (1.02× against 1.15×)
     and yield (1.14× against 1.20×). χ for the paper's pulse is 0.548 (homologous) and
     0.480 (plain), dividing by the simulated mass; the paper has 0.527, dividing by its
     stagnated mass (see the [model check](../README.md#model-check)).
   - *Noh's problem does not separate them either* (`scripts/noh_check.py`, gate in
     `diffimplode/noh.py`). Verdict by the declared rule: neither form meets the 2% plateau /
     1% shock-position bar at N = 400 in cylindrical or spherical geometry, and the
     preference is "mixed" (lower L1: homologous at 2 of 3 resolutions in the sphere, plain
     at 3 of 3 in the cylinder). Both converge to the exact solution at first order and meet
     the bar at N = 800 (cylinder) and N = 1600 (sphere) (`results/noh/noh_highres.json`;
     no script in `scripts/` writes this file). Away from the centre the two forms
     agree to 2% in every metric from N = 200. They differ in the innermost zones. Plain q
     gives the classic wall heating: the innermost zone is at 0.11× the exact density in the
     sphere and 0.26× in the cylinder. The homologous form never heats the innermost zone,
     whose velocity jump is homologous by construction; at N = 400 it ends 55× (sphere) and
     125× (cylinder) too dense.
   - The default stays homologous. The paper's stated plain form would change every
     implosion number (χ −12% for the paper's pulse) and needs the campaign re-run.
4. **Zoning.** Since the units fix: equal-mass zones in each region, 42 gas + 78 ice by
   default, as read from the paper's Fig. 5 (the campaign stages 2–4 use 43 + 77, stage 1
   20 + 40). Before, the code used geometric zoning with zone masses matched at the gas/ice
   interface, because equal-mass zones (a 30:1 mass jump at the interface) tangled in the
   uncorrected model. With the corrected conductivities, equal-mass zoning has not
   tangled in any run so far (`Config.zoning = "matched"` restores the old zoning).
5. **Time step.** The paper uses a fixed Δt (stated for the NN runs; for the campaign the
   number of steps N_t is a scheduled hyperparameter). This code uses a Courant-limited Δt (CFL 0.3,
   capped at 1 ps), with Δt held constant in the adjoint (`stop_gradient`). It is about
   3× cheaper than the fixed Δt that is stable, for the one design measured: the paper's
   fitted pulse on the default target (t_stop 2.3 ns) takes 15,286 adaptive steps; a fixed
   Δt is unstable (NaN) with 2× and 2.5× as many steps and stable with 3× (χ within 0.4%)
   (`scripts/dt_ratio.py`; output in `logs/dt_ratio.log`). Earlier versions of
   the README said 7×, and of the `implosion.py` docstring ~10×; neither was recorded.
   `adaptive=False` restores a fixed step.
6. **The adjoint.** Since the units fix nothing is frozen (`Config.freeze = ()`): the adjoint
   is the exact derivative of the discrete scheme, apart from the Courant time step, which
   is held constant. The exponential growth described in the rest of this item was a
   consequence of the conductivity units error (["Diagnostic: cause of the gap"](diagnostics.md#diagnostic-cause-of-the-gap), point 4).
   The rest of this item is the record for the uncorrected model.

   The electron heat flux is flux-limited
   with a lagged (previous-step) harmonic limiter. This is this code's reading of the
   paper's "solved semi-implicitly with operator splitting of equilibration and diffusion";
   the paper does not give the limiter's form.
   - The exact derivative of this scheme grows exponentially in time. At fixed dt it
     reaches |∇χ| ≈ 1e28–1e112, independent of step size. A predictor (Picard) update of
     the limiter does not cure it.
   - The code therefore applies `stop_gradient` to the lagged |∇T_e| inside the limiter
     (`Config.freeze = ("flux_e_grad",)`). The temperature dependence of κ and q_FS stays
     differentiated.
   - Evidence that the AD machinery itself is correct (`tests/test_implosion.py`, limiter
     off, dt fixed, nothing frozen):
     - Without conduction, AD matches central finite differences to 1e-4 per component.
     - With conduction, the forward map is rough at the 1e-6 level. The directional finite
       difference along the gradient therefore wanders between 0.9130 and 0.9192 for
       steps from 1e-4 to 1e-2, without converging. AD (0.9119) lies 0.1–0.8% from these
       values.
     - Negative control: the same check applied to the all-coefficients-frozen
       approximation (0.9019) fails at 1.6–1.7%. The 1% test can therefore tell an
       approximate gradient from the exact one.
   - With the limiter on, the default gradient is an ascent direction. Its directional
     rate is 0.6–1.0× the finite-difference value at most designs tested.
   - The earlier choice, freezing all of q_FS(T) as well (`("flux_e",)`), was not an
     ascent direction at every converged design of the first campaign (FD/|g| from
     −0.32 to −0.13). That run is kept in `results/campaign/` (v1); its figures were deleted.
     `python scripts/plot_implosion.py --campaign results/campaign --figs 4 --suffix _v1`
     redraws its Fig. 4 as `figures/fig4_v1.png` (a Fig. 5 replay would now use the
     corrected model).
   - The paper also reports gradient values becoming "increasingly noisy approaching the
     optimum", and relates this to adjoint stability.
7. **Campaign schedule.** The paper gives the hyperparameters that change (T0, λ, N_t,
   N_r, t_stop) but not their values, apart from T0 (1 eV, then 0.1 eV). This code uses
   four stages:

   | stage | T0 (eV) | λ | zones | evaluation budget |
   |---|---|---|---|---|
   | 1 | 1 | 1e-2 | 20 + 40 | 250 |
   | 2 | 1 | 1e-3 | 43 + 77 | 200 |
   | 3 | 0.1 | 1e-3 | 43 + 77 | 250 |
   | 4 | 0.1 | 1e-4 | 43 + 77 | 200 |

   - t_stop is set to the burn-weighted time + 0.45 ns at the start of each stage. The
     stage is re-planned if burn drifts to within 0.2 ns of t_stop.
   - L-BFGS-B is restarted from the stage's best point until two restarts in a row gain
     less than 0.2%.
   - There are 16 Sobol targets (seed 2606), against the paper's ~50, with a budget of
     900 function evaluations each (723–919 were used), against the paper's "O(1000)" epochs (its Fig. 4 x axis runs to
     2000 epochs).
8. **Drive.** The intensity for Eq. 1 is laser power / (4πR0²) × erf(A0/A_beam), with a
   358 µm beam radius. A 1e-4 TW offset keeps d(P^{2/3})/dP finite at zero power.
9. **Bounded pulse.** Eqs. 13–15 give len(τ̂) = len(θ) + 1. The extra knot is set to zero
   power, so the pulse ends at zero.
10. **Gas fill.** The DT vapour density is 5e-4 g/cc: the gas mass of 0.116 µg integrated
    from the bang-time density profile of the paper's Fig. 5, divided by the gas volume
    inside its initial zoning. The paper's text does not mention a gas fill. Before the units fix it was 6e-4 g/cc,
    chosen because lower values made the gas zones less stable in the uncorrected model.
11. **Bang time.** Fig. 4 plots the burn-weighted time ⟨t⟩_Y, which is differentiable and
    logged every evaluation, in place of the time of peak neutron production. Fig. 5
    reports both.
12. **NN pulse.**
    - The MLP is sampled on 1024 uniform points in [0, 3.5 ns] and linearly interpolated;
      the paper does not give its sampling (it gives the normalised time t ∈ [0, 1] and a
      fixed 100,000 simulation steps over 3.5 ns).
    - The four pretraining families are re-implemented from their one-line descriptions.
    - **The exploration learning rate is 1e-4, not 3e-3.** With the corrected model, at
      3e-3 the network saturates to full power within three iterations (E/Emax 3.5;
      χ 0.274 → 0.189 → 0.101, then frozen; `results/nn_lrprobe_v3/probe_lr3e-3_picket.npz`).
    - The rate was first lowered under the uncorrected model, where at 3e-3 the first Adam
      step cut χ from 0.24 to 0.03 and the network then saturated to zero power, where the
      gradient vanishes. A step probe in that model showed why: the loss was linear in Adam's sign-like
      step only up to about 3e-5 per weight. The paper reports that its
      "initial optimiser settings appear to cause overshoot of these optima, possibly
      because of momentum terms" in Adam.
    - The log of the corrected-model probe above is
      `logs/nn/probe_lr3e-3_picket.log`; the deviation stands.
    - Fine-tuning follows the paper: lr 1e-4, cosine decay over 300 iterations, λ ramped
      from 0.1 to 10 over 100 iterations.
13. **Fig. 6 sweep.**
    - Networks are pretrained on the gauss s0 shape (χ 0.040–0.042 at width 256, column
      `chi0` of `results/fig6_table_0.2.txt`; 0.06 in the uncorrected model), because the
      picket shape already starts above the χ = 0.2 crossing level.
    - The grid is widths {4, 16, 64, 256} × depths {2, 4, 6}, with the paper's exploration
      lr of 3e-3 and a 60-iteration cap. The paper's grid is widths 4–256 × depths 2–6.
    - The paper's own fit predicts 40–113 iterations for widths 4–16, so the cap cuts off
      the narrow end. Those runs are plotted at the cap as lower bounds.
    - With the corrected model every run at widths 16–256 crosses χ = 0.2. With the
      uncorrected model, at lr 3e-3 some wide networks saturated the output sigmoid within
      the first three steps. χ then freezes (width 64, depth 6 stays at 0.143). This may be related to
      the overshoot the paper reports at the same learning rate, but the mechanism here
      (output saturation that stops the optimisation) differs from a χ peak followed by a
      fall.
    - Fig. 6 has a second panel: the same runs, measured at χ = 0.15. More runs reach that
      level, so a width scaling can be fitted.
    - The circled pulses of Fig. 7 are the peak of each trajectory, filled up to four with
      the next-best saved iterations at least 25 iterations from a circle on the same
      trajectory. The paper circles four points on three trajectories ("four high-performing
      pulses of interest") and does not state a selection rule.
      Only three of the four families (picket, gauss, rect) were run for Fig. 7, which shows
      three trajectories.
14. **Fig. 2.** `figures/fig2_comparison.png` draws the paper's four curves, read from the
    vector data of its figure, over this code's. The curves depend on four things that
    the paper does not state: what Δt_stable,fwd is (the text says "the CFL stable forward
    time step"), the size of the random perturbations, the ε used for the figure
    (Eq. 2 gives 1e-20 as an example), and the time integrator (the text says the scheme
    follows von Neumann and Richtmyer). The first three were varied here with the
    repository's leapfrog solver; the integrator is the last bullet. The first three: `scripts/fig2_probe.py`
    (three members per setting unless noted) and `scripts/fig2_tie_check.py`, with outputs
    in `results/fig2_probe/`. The 10-member runs are `results/fig2_sigma1_eps14.npz`
    (drawn in `figures/fig2.png`) and `results/fig2_measured_*.npz` (drawn in the
    comparison). Both use θ = θ_true + N(0, σ²) with σ = 1, and ε = 1e-14.
    - **Uniform P: ε sets the distance between the two curves, through the
      finite-difference gradient.** With uniform P nothing moves, so every velocity jump
      is zero until a parameter is perturbed; a finite-difference step of 1e-8 induces
      jumps of about 1e-9. The AD gradients of the two forms agree to about 1% of the
      gradient (mean squared difference 3.7e-10 for ε = 1e-20, 1e-16 and 1e-14; JAX
      differentiates min(0, x) at x = 0 with slope ½, which is the slope of the smooth
      form). What ε changes is how well the finite-difference gradient agrees with them:

      | | MSE(∇AD, ∇FD) at small Δt |
      |---|---|
      | conditional q | 5.8e-8 to 9.4e-8 (paper: 1.1e-7) |
      | smooth q, ε = 1e-20 | 4.0e-8 to 4.3e-8 |
      | smooth q, ε = 1e-17 | 5.4e-10 to 1.1e-9 |
      | smooth q, ε = 1e-16 | 6.4e-11 to 1.4e-10 |
      | smooth q, ε = 1e-14 | 1.5e-12 (median of 10) |
      | paper, smooth q | 2.8e-11 |

      The smooth form agrees with finite differences once √ε exceeds the induced jumps.
      The paper's level corresponds to ε ≈ 3e-16 in this code's units (interpolated). With
      the paper's example value, ε = 1e-20, the two curves here are a factor 2 apart; the
      paper's are a factor 4e3 apart.
    - **Random P: the two forms coincide**, here as in the paper, for every ε tested.
    - **Δt_stable.** `figures/fig2.png` divides Δt by the Courant-1 step of the unperturbed
      true initial state. The perturbed members stay finite only up to a fraction of that
      step: 0.30–0.37 of it for random P and 0.41–0.61 for uniform P at σ = 1, 0.70 at
      σ = 0.1, 0.05–0.10 at σ = 3. So above x ≈ 0.3 the forward run itself fails
      in that figure: at x = 0.36 nine of the ten random-P members give a non-finite loss,
      and at x ≥ 0.51 all ten do (the open markers at the top right). The paper's curves
      are finite up to x = 1. `fig2_gradcheck.py --norm measured` finds each member's
      largest finite Δt by bisection and divides by that; every point of every member is
      then finite. The comparison figure uses these runs. (At σ = 3 the bisection is less
      reliable: for three of the six members the AD gradient is finite at the limit it
      finds and non-finite at 0.97 of it.)
    - **Perturbation size sets the level for random P.** The plateau at small Δt is 2e-13
      to 3e-13 for σ = 0.1, 1e-11 to 4e-11 for σ = 1, and 5e-10 to 4e-9 for σ = 3 (six
      members: three centred on the true initial conditions, three on θ = 0). The paper's
      is 2.5e-9, inside the σ = 3 range. Centring on θ = 0 instead of θ_true changes the
      level by less than the spread between members. At σ = 3 the dip at the
      finite-difference Δt is 2% or less, so no σ tested gives both the paper's level and
      its dip.
    - **The dip.** The paper's dip is a factor 27 below its plateau. Here it is a factor
      6.7 in `fig2.png` and 12% in the per-member normalisation, where the
      finite-difference Δt is three times smaller relative to the unperturbed step.
    - **Not reproduced with the leapfrog solver: how fast the error grows with Δt.** Ratio
      of the random-P error to its plateau:

      | x | paper | here, x = Δt / member's forward limit |
      |---|---|---|
      | 0.25 | 49 | 4 |
      | 0.5 | 1.4e3 | 30 |
      | 0.72–0.75 | 1e7 | 90 |
      | 0.85–0.87 | 2e10 | 180 |
      | 0.97 | | 700 |
      | 1 | 5e14 | 8e4 |

      In `fig2.png` (x in units of the unperturbed step) the ratio is 38 at x = 0.26, close
      to the paper's, and the forward runs fail above that. For uniform P the paper's
      conditional curve leaves its plateau at x ≈ 0.15 and is eight decades higher by
      x = 0.37; here it stays flat to 0.72 of the forward limit and exceeds 1e11 from 0.85.
      The smooth curve here stays below 4e-11 up to 0.97 of the limit.
      The paper concludes that the smoothed viscosity "was beneficial, when operated at
      ≲ 0.1 of the CFL stable forward time step". This code shows the benefit of smoothing
      for uniform P near the forward limit, and no restriction to a tenth of the forward
      limit: the error stays within a factor 100 of its plateau up to 0.72 of it. The
      viscosity coefficients do not change this: for six (C1, C2) pairs from (0.1, 1) to
      (0.5, 32) and (2, 8), the ratio at x = 0.9 is between 10 and 900 (paper: 3e11).
    - **The time integrator decides the shape** (`scripts/fig2_integrator_scan.py`,
      `results/fig2_probe/integrators/`, `figures/fig2_euler_comparison.png`). The solver
      here advances velocity, then position with the new velocity (the staggered leapfrog
      of von Neumann and Richtmyer). The same equations were also advanced with explicit
      Runge-Kutta steps (forward Euler, Heun, midpoint, RK4), with x = Δt / each member's
      forward limit as before. With forward Euler the structure of the paper's figure
      appears (10 members, perturbations uniform in ±1 about the true state, C1 = 0.5,
      C2 = 2, ε = 1e-14):

      | feature | paper | forward Euler | leapfrog |
      |---|---|---|---|
      | random P: smooth and conditional curves coincide | yes | yes (within 20%) | yes |
      | random P: dip at the finite-difference Δt, below the plateau by | 23× | 6× | 1.1× |
      | random P: error / plateau at x = 0.25, 0.5 | 55, 1.9e3 | 30, 330 | 4, 30 |
      | random P: error / plateau at x = 0.9, 1.0 | 3e11, 5e14 | 3e6, 1.5e11 | 180–360 (x = 0.85–0.93), 8e4 |
      | random P: all members finite up to x = 1 | yes | yes | yes |
      | uniform P, conditional: leaves its plateau at x | 0.10–0.15 | 0.15–0.20 | 0.72–0.85 |
      | uniform P, smooth: sharp rise at x | 0.45–0.50 | 0.60–0.65 (0.50–0.55 with Gaussian σ = 1) | none below 1 |
      | uniform P: plateau at x = 0.004, conditional / smooth | 1.1e-7 / 1.8e-11 | 5.5e-8 / 1.4e-11 | 4.7e-8 / 1.4e-12 |

      The leapfrog column is the 10-member Gaussian σ = 1 run of the comparison figure.
      Heun and midpoint steps lie between the two (uniform P: conditional leaves its
      plateau at x = 0.45–0.55, smooth at 0.75–0.80; two members each); RK4 shows no
      early rise.
      Not reproduced with forward Euler either:
      - the level of the random-P curve: it is 80× below the paper's from x = 0.004 to
        0.15 (apart from the dip), where the two curves have the same shape, and falls
        further behind above
        x = 0.5 (7.8e-5 against 6.6e2 at x = 0.9);
      - the rise of the uniform-P smooth curve before its sharp rise: same slope as the
        paper's, 150–500× lower;
      - the levelling-off of the paper's uniform-P curves (near 1e8 and 1e3); here they
        keep growing (1e65 and 4e15 at x = 1).

      Two further measurements with forward Euler:
      - *AD against finite differences at the same Δt* (random P, one member). The two
        agree at every step tested: MSE 5e-12, 4e-12, 1.5e-11, 3e-12, 6e-9 at x = 0.3,
        0.5, 0.7, 0.9, 0.97, while the mean squared gradient itself grows from 2.4e-7 to
        1.3e-5 and 4.3e-2 at x = 0.9 and 0.97. So in this variant the growth in the
        Fig. 2 comparison is the gradient of the discrete solution changing with Δt, which
        AD computes correctly. It is not an error of the backward pass.
      - *Forward accuracy.* The loss with the true initial conditions is 4.4e-5, 2.3e-4
        and 2.4e-2 at 0.05, 0.2 and 0.5 of the forward limit (leapfrog: 4.6e-5 at all
        three). The forward-Euler run is finite up to its limit and accurate only well
        below it.

      What this does and does not show: a first-order explicit step, kept stable by the
      artificial viscosity, gives a Fig. 2 with the paper's structure, and the leapfrog
      does not. It does not show which integrator the paper used. The scan covered one
      Euler variant, two perturbation distributions and 2–10 members per setting.
    - The variants with σ = 0.1 and/or ε = 1e-20 are drawn by `python scripts/plot_sod.py
      variants` (to `figures/variant_fig2*.png`), with the normalisation of `fig2.png`.
15. **Flux limiters.** The paper says the conduction is flux-limited but gives neither the
    form nor the value. The electron flux is limited (harmonic, f = 0.06). Since
    the units fix the ion flux is not (`flux_lim_i = 1e6`): with the ion limiter at 0.06 the
    gas ions cannot cool and stay near 145 keV at bang time (["Diagnostic: cause of the
    gap"](diagnostics.md#diagnostic-cause-of-the-gap), point 3). Several limiter settings land within 20% of the paper's yield, so the
    paper's own setting cannot be identified. The ion setting was chosen because it makes
    the hot spot match Fig. 5, so the Fig. 5 agreement is partly a calibration on that
    figure; the bremsstrahlung cutoff (item 2) was not tuned to it.
16. **Target mass of Fig. 5.** The text gives the best design's stagnated mass, 7.76 µg,
    which its χ uses. The initial zoning of Fig. 5 holds 9.02 µg of ice ("Diagnostic: cause
    of the gap", point 2); this code simulates that ice mass. The default
    target and `campaign_bounded.py --paper_target` use 9.02 µg since the units fix. The
    campaign's Sobol targets sample the ice mass directly, as before.
