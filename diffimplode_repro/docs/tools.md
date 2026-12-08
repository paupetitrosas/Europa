# Tools: what each one is for and how to check it

Part of [diffimplode_repro](../README.md).

## Run times and the GPU

Run times in [Reproducing the figures](../README.md#reproducing-the-figures) were measured with the corrected model, 18–19 processes on 20
cores (2× oversubscribed). A campaign target takes 3–4 h because the corrected model keeps
improving and uses its whole ~900-evaluation budget, and its stage 2–4 evaluations take
15–25 s (about 12k–17k steps, against ~8k in the uncorrected model). On a quiet machine (3
campaign processes) a target took 1.3–1.5 h.
The GPU was measured and rejected for the simulations. The solver is a long sequential
scan of small kernels: one NN iteration had not finished after 9 minutes on an RTX 4060,
against about 12 s on one CPU core. Batching 16 campaign targets ran at 70 µs per step
per target. The GPU is used only for pretraining.

## Modules and scripts

**`diffimplode.sod`**
- *What:* VNR solution of Sod's problem (γ = 5/3, 450 equal-mass zones) and the exact
  Riemann solution sampled in JAX.
- *When:* AD gradient checks and inverse-design demonstrations on a problem with a known
  answer. For implosions use `implosion`.
- *Output:* zone states at t = 0.2. The loss is Eq. 4. The MSE of the true initial
  conditions is 4.58e-5, the error left by the numerical smearing of the discontinuities.
  The paper's Fig. 3 shows a true-IC loss of about 1.13e-4 (read from its vector data);
  the difference is not explained here.
- *Checks:* the Toro star state (γ = 1.4) is matched to 2e-5, ExactPack to 1e-9, and
  AD agrees with central finite differences at the same Δt to 1e-4.

**`diffimplode.implosion` + `physics`**
- *What:* spherical Lagrangian DT implosion under an ablation-pressure drive.
  `metrics(cfg, pulse)` returns χ_noα, Y, burn-averaged ρR, burn-weighted time,
  `t_end` and the number of steps used. `run_history` records full profiles for plots.
- *When:* any implosion objective or plot. The default adjoint freezes nothing but the
  Courant Δt; add `adaptive=False` when the derivative must be exact to roundoff.
  `Config.freeze` selects approximate adjoints (kept for the record of the uncorrected model).
- *Output:* CGS units, T in eV, pulses as (knot times in s, power in TW). **A run that
  exhausts `n_t` before `t_stop` returns `t_end < t_stop` and a yield that is too low,
  with no error**: check `t_end`.
- *Checks:* `pytest tests/test_implosion.py tests/test_physics.py` passes. This covers
  energy conservation to 2%, the exact-adjoint checks, the ascent check of the default
  adjoint, χ(paper's numbers) = 0.527, and κ_e against Spitzer's value (test tolerance 2%;
  the measured difference is below 0.2%). The
  paper's fitted pulse on the default target gives Y 2.31e15, χ 0.548 (divided by the
  simulated mass)
  (`scripts/gap_diagnosis.py kfix_paper_fli_off` gives the same yield to 14 digits).

**`diffimplode.nn_pulse`**
- *What:* the MLP pulse (331,777 parameters at width 256, depth 6), the energy (Eq. 24) and
  penalty (Eq. 25), the four pretraining families, and pretraining with best-parameter
  tracking.
- *When:* NN-parameterised pulses. For a 500-knot bounded pulse use
  `implosion.bounded_pulse`.
- *Output:* a normalised pulse on 1024 points. `pulse()` gives solver knots.
- *Checks:* the parameter count is 331,777 and the pretraining MSE is < 1e-3 (the
  "rect" family is ~4e-4 because of its discontinuities). No test checks the parameter
  count; it is stated in the `nn_pulse.py` docstring.

**`diffimplode.reference`**
- *What:* the Gopalaswamy rise (Eqs. 18–19), the paper's full fitted pulse, and a
  log-space fit of (β1, β2, t_rise).
- *When:* Fig. 5 and any comparison against the paper's pulse.
- *Output:* power in TW, times in ns. A fit that sits on a bound (β1 = 30 or β2 = 0.3)
  means the pulse does not have this shape, or that its foot is not at the fixed P0: fit
  with `P0=None` (foot power free, used by Fig. 5) before concluding the former.
- *Checks:* fitting the paper's own pulse returns 5.4 / 2.9 / 1.1 (test), and with
  `P0=None` also P0 = 0.015 TW, and a synthetic pulse with a 1e-3 TW foot is recovered (test).

**`scripts/campaign_bounded.py`**
- *What:* one target of the bounded-pulse campaign. It appends every function evaluation
  (χ, Y, ρR, burn time, ‖∇O‖, wall time) to `target_XX.jsonl` and saves the best θ.
- *When:* Figs. 4–5.
- *Output:* a JSON line per evaluation. Lines with `t_end < t_stop` are invalid and are
  excluded from the plots.
- *Checks:* the best χ in the log equals the χ that `plot_implosion.py` recomputes from
  the saved θ. For the best design of the current campaign (target 14), 0.6591 was logged
  and 0.6591 recomputed (`logs/make_figures/plot_fig5.log`).

**`diffimplode.objectives`**
- *What:* `metrics_ext(cfg, pulse)` returns the outputs of `implosion.metrics` and four
  extremes over the run: the largest internal energy of the gas fill (`E_gas`), the largest
  total areal density (`rhoR_max`), the convergence ratio of the gas–ice interface (`CR`)
  and the largest inward mass-averaged speed of the ice (`v_imp`). `scaled_config` and
  `scaled_pulse` scale a target and a pulse by a length factor s (radii and times × s,
  mass × s³, power × s²). `score` divides an objective by its value for a reference design.
- *When:* an objective other than χ, or a target at another scale.
- *Output:* CGS units. The extremes are taken over the steps up to `t_stop`, so a `t_stop`
  before the extreme cuts it off: rerun with a later `t_stop` and compare.
- *Checks:* `tests/test_objectives.py`. The shared outputs equal those of
  `implosion.metrics`. Without conduction, equilibration and bremsstrahlung, a target and
  pulse scaled by s = 0.5 give the same CR and speed and ρR × s, E_gas × s³, Y × s⁴ to
  1e-8; the test fails when the beam radius or the power offset is left unscaled. The
  gradients of `E_gas`, `rhoR_max` and `CR` agree with finite differences along the
  gradient to 1%.

**`scripts/objective_study.py`, `summarize_objective_study.py`**
- *What:* the optimiser and stage schedule of `campaign_bounded.py` with the maximised
  quantity as an argument (`chi`, `egas`, `rhor`) and the target at full scale or at one
  tenth of the laser energy. `run ... --refine 2` continues a finished run with twice the
  zones. The second script re-evaluates the final designs, scores each on all three
  objectives, repeats the evaluation with up to eight times the zones (`--resolution`) and
  with smaller caps on the time step (`--timestep`), and draws
  `figures/objective_study_pulses.png`.
- *When:* [objective-study.md](objective-study.md). To add an objective, add its metric to
  `objectives.metrics_ext` and its score to `objectives.score`.
- *Output:* `results/objective_study/`: a JSON line per evaluation, the design at the end
  of each stage, `summary.md`, `resolution.md` and `timestep.md`. The part of a pulse after `t_stop` is
  not simulated; `summarize_objective_study.py` reports how much of the energy it holds.
- *Checks:* the questions, predictions and pass criteria are in the header of
  `objective_study.py`, written before the first optimisation run. The χ run at full
  scale reproduces the campaign's χ for the same target (0.5803). **A design optimised
  with 43 + 77 zones must be re-scored with more zones before its gain is quoted**: the
  fuel-energy design's gain over the χ design at full scale was 12% as optimised and is
  −1.3% with eight times the zones. A pulse whose first knot is at high power also needs a
  cap on the time step below the default 1 ps.

**`scripts/gap_diagnosis.py`, `gap_adjoint_check.py`, `gap_campaign.py`**
- *What:* one-knob runs of the paper's best pulse (`gap_diagnosis.py <variant>`), an
  exact-adjoint check against finite differences, and a wrapper that runs
  `campaign_bounded.py` on the corrected model. They were written when the fix lived only
  in these scripts. Since `physics.py` carries it, they divide it back out (by `EV`)
  where a variant needs the uncorrected model, so every variant keeps its meaning;
  `gap_campaign.py` now runs the library defaults.
- *When:* to compare a model choice against the paper's Fig. 5, or to check whether a
  finding survives the conductivity correction. Not for producing figures.
- *Output:* `results/gap_diag/<variant>.json` (burn metrics and hot-spot state at bang
  time) and `<variant>_bang.npz` (profiles). The `done` column of the table reads `CUT`
  when the run exhausted `n_t` before `t_stop`; such a row is invalid.
- *Checks:* the `base` variant reproduces the uncorrected model, the default before
  the units fix (Y 4.08e14, χ 0.297; `results/gap_diag/base.json`), and the corrected
  `physics.kappa_e(1 g/cc, 1 keV)` is within 1% of Spitzer's 2.45e16. The current default
  gives Y 2.31e15, χ 0.548 for the same pulse and target (`kfix_paper_fli_off`).

**`scripts/make_figures.py`**
- *What:* regenerates Figs. 1–9 or any subset: runs the computations behind each requested
  figure as a dependency graph of jobs (pinned cores, at most `--max-procs` at once,
  and only while `--min-free-mb` of memory stays free), then the plots, then prints the
  results table (`summarize.py`).
- *When:* to rerun figures after a model change (`make_figures.py 4-9`), or to redraw them
  from existing results (`--plot-only`). For one-off diagnostics use the individual scripts.
- *Output:* `figures/figN.png`; results in their usual places; the outputs a rerun replaces
  in `results/_previous/<step>/` (one generation only: a second rerun overwrites it). It
  prints one line per job start and end; **a job killed by signal 9 is almost certainly the
  OOM killer**, and the jobs depending on it are skipped. Exit status 1 if anything failed.
- *Checks:* `--dry-run` shows the plan you expect; a `--plot-only` run reproduces the
  figures on disk; a recomputed Fig. 2–3 matches the result it replaced. Checked:
  `make_figures.py 2 3` (15.4 min) gave results bitwise identical, array by array, to the
  ones it moved to `results/_previous/`, and the same figures. The comparison flags a real
  difference (the σ = 1 and σ = 1, ε = 1e-14 Fig. 2 runs differ by up to 5.7e4× in an MSE).

**`diffimplode.noh` + `scripts/noh_check.py`**
- *What:* Noh's problem (cold gas converging at uniform speed, exact solution known) run
  through `implosion.make_step` with transport and drive off, in slab, cylindrical or
  spherical geometry (`Config.geom` = 1, 2, 3). `noh_check.py` runs both viscosity forms
  at three resolutions with a positive and two negative controls.
- *When:* after any change to the hydro step, the viscosity or the geometry factors, and
  before trusting a non-spherical run. For planar shocks with an exact solution use `sod`.
- *Output:* `results/noh/noh.json` (L1 density error, plateau density and shock position
  relative to exact, innermost-zone density, verdict) and `results/noh/noh.png`. `finished`
  false means the run did not reach its end time and the row is invalid.
- *Checks:* the slab control meets the 2% / 1% bar at N = 400, both negative controls
  fail it, and L1 halves when N doubles. `tests/test_noh.py` checks the slab control, the
  halving of L1 and the wrong-geometry negative control; the second negative control
  (C2q = 0) is only in `noh_check.py`. At implosion-like resolution
  the error is large: at N = 100 the spherical plateau is 23–24% low.

**`scripts/patch_retest.py`**
- *What:* runs the four combinations of viscosity form and bremsstrahlung cutoff (plus a
  cutoff-temperature scan, added after the first results) on four designs, scores the
  paper's pulse against the digitised Fig. 5, and checks the exact adjoint against finite
  differences.
- *When:* before changing `q_homologous` or `physics.BREMS_TCUT`, or after a model change
  that could alter what they do. For other model choices use `gap_diagnosis.py`.
- *Output:* `results/patch_retest/<combo>.json` and `adjoint_<combo>.json`;
  `patch_retest.py table` prints them. Q1 `FAIL` means a run did not finish or a recorded
  temperature was negative or non-finite.
- *Checks:* `hom_cut` on `paper_fit` gives Y 2.3134e15 (the library default) and the
  uncorrected-model control scores worse than every combination (0.98 against 0.11–0.81).

**`scripts/nn_optimize.py`**
- *What:* one Adam trajectory of the NN pulse. Per-iteration metrics and pulses go to an
  npz, and parameters are saved whenever χ is within 10% of the running best. Of these
  parameter snapshots only the four circled ones (Fig. 8) are in the git repository;
  `plot_nn.py fig7 --repick` needs all of them (see the top-level `.gitignore`).
- *When:* Figs. 6–9.
- *Checks:* the circled iterations' saved parameters reproduce the logged χ. All four
  circled pulses did, to 4 digits, at iteration 0 of fine-tuning.

**`scripts/fig2_probe.py`, `fig2_tie_check.py`, `plot_fig2_comparison.py`**
- *What:* `fig2_probe.py` takes a family of perturbed Sod initial conditions (centre, σ,
  random or uniform P, ε of the smooth viscosity) and, for each member, finds by bisection
  the largest Δt at which the forward run stays finite, then computes the AD–FD gradient
  MSE at fractions of that limit. `fig2_tie_check.py` compares, for uniform P, the AD
  gradients of the smooth and conditional viscosity with each other and with finite
  differences. `plot_fig2_comparison.py` draws the paper's digitised Fig. 2 curves
  (`results/fig2_probe/paper_fig2_digitised.npz`) over `results/fig2_measured_*.npz`.
- *When:* to see how the settings that the paper's Fig. 2 does not state change it
  ([item 14](deviations.md)). `figures/fig2.png` itself is made by `fig2_gradcheck.py`.
- *Output:* `results/fig2_probe/<name>.json` (one per setting),
  `results/fig2_probe/tie_check.txt` and `figures/fig2_comparison.png`.
- *Checks:* the forward run is finite below the limit the bisection finds and
  non-finite above it, which the bisection assumes. At σ = 3 this fails for some members.

**`scripts/fig2_integrator_scan.py`, `plot_fig2_integrators.py`**
- *What:* the Fig. 2 comparison for a chosen time integrator (the leapfrog of
  `diffimplode/sod.py`, or forward Euler, Heun, midpoint or RK4 applied to the same
  equations), viscosity coefficients and perturbation distribution. `--same_dt` also
  computes the finite-difference gradient at the AD run's own time step.
  `plot_fig2_integrators.py` draws the 10-member forward-Euler runs over the paper's curves.
- *When:* to see which unstated choices change the shape of Fig. 2 ([item 14](deviations.md)).
- *Output:* `results/fig2_probe/integrators/<name>.json` (the arguments of each run are
  stored in the file) and `figures/fig2_euler_comparison.png`.
- *Checks:* as for `fig2_probe.py`. The Runge-Kutta variants are written inside this
  script and are used nowhere else; their only check is that forward Euler reproduces the
  leapfrog's loss for the true initial conditions at a small time step (4.4e-5 against
  4.6e-5).
