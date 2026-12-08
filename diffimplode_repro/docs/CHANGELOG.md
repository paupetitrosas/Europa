# Change log

Part of [diffimplode_repro](../README.md). Newest first.

- Pulse design for objectives other than χ ([objective-study.md](objective-study.md)).
  - Added `diffimplode/objectives.py`, `tests/test_objectives.py` (5 tests),
    `scripts/objective_study.py` and `scripts/summarize_objective_study.py`, with outputs
    in `results/objective_study/`, `logs/objective_study/` and
    `figures/objective_study_pulses.png`.
  - `implosion.Config` gained `r_beam` and `p_floor`, and `physics.ablation_pressure` a
    `p_floor` argument, so that the drive can be scaled with the target. The defaults are
    the former constants, and χ of the campaign's design for the Fig. 5 target is the same
    to all 16 digits before and after.
  - No existing result, figure or default changed. The study measured two properties of
    the solver that apply to the existing results as well: χ of that design rises from
    0.580 to 0.640 between 120 and 960 zones, and a pulse that starts at high power is
    integrated inaccurately with the default 1 ps cap on the time step.
- Fig. 2 scan of viscosity coefficients, time integrators and perturbation
  distributions ([item 14](deviations.md), last bullet).
  - Added `scripts/fig2_integrator_scan.py` and `scripts/plot_fig2_integrators.py`, with
    outputs in `results/fig2_probe/integrators/` and `figures/fig2_euler_comparison.png`.
    No existing result, figure or default changed; the solver in `diffimplode/sod.py` is
    unchanged.
- Fig. 2 compared with the paper's curves ([item 14](deviations.md) rewritten).
  - Added `scripts/fig2_probe.py`, `scripts/fig2_tie_check.py` and
    `scripts/plot_fig2_comparison.py`, with outputs in `results/fig2_probe/` and
    `figures/fig2_comparison.png`. `figures/fig2.png` and its data are unchanged.
  - Item 14 no longer says that the AD derivatives of the smooth and conditional
    viscosity differ at zero velocity jump. They were measured and agree to about 1%;
    the two forms differ in how well finite differences agree with them.
- Retest of the two choices left over from the uncorrected model.
  No default changed.
  - `implosion.Config.geom` (3 sphere, the default; 2 cylinder; 1 slab) with
    `zone_volumes` and `surface_area`. Spherical results are bit-identical: Y, χ, ⟨ρR⟩ and
    burn time of three configurations agree to all printed digits before and after.
    `initial_grid`, the drive and the metrics are still spherical only.
  - Added `diffimplode/noh.py`, `scripts/noh_check.py`, `tests/test_noh.py` and
    `scripts/patch_retest.py` ([tool pages](tools.md); results in [items 2 and 3](deviations.md)).
  - `fig2_gradcheck.py` gained `--norm batch` ([item 14](deviations.md)); the default is unchanged.
    `plot_sod.fig2` gained `ylim` and `out` arguments; `figures/fig2.png` redraws
    byte-identically.

- One script for all figures.
  - Added `scripts/make_figures.py`, which regenerates any subset of Figs. 1–9 ([tool page](tools.md)).
    `plot_sod.py` now plots only Figs. 2–3 by default (`variants` adds the Fig. 2 variants);
    `plot_implosion.py --figs 4 5` selects the figures; `nn_pretrain.py fig7` pretrains only
    the three networks the Fig. 7 runs start from.
  - Tested: `--plot-only` for all nine figures redraws 8 of them byte-identically. The ninth,
    `fig2.png`, gains the x ticks (1e-3 … 1) added to `plot_sod.py` earlier but never
    drawn until now: without that line it is byte-identical too. A full `make_figures.py 2 3`
    recomputed both Sod results bitwise identically ([tool page](tools.md)).
  - Deleted every figure other than `figures/fig1.png`–`fig9.png`: the Fig. 2 variants, the
    v1 campaign's Figs. 4–5, the reference-start and paper-target Fig. 5 variants, and
    `figures/uncorrected_kappa/`. The results behind them are kept. The v1 Fig. 4 can be
    redrawn ([item 6](deviations.md)); the reference-start Fig. 5 summary is in
    `results/variant_fig5_reference_start_summary.npz`; the uncorrected Figs. 6–9 cannot be
    redrawn with the current scripts, because `plot_nn.py` reads only `results/`.
- The corrected model becomes the default.
  - `physics.kappa_e`, `kappa_i` multiplied by `EV` (the units fix). A user of the old
    version sees conductivities 6.24e11 times smaller, heat flux off the limiter in the
    hot spot, and different implosion numbers everywhere.
  - `Config` defaults: `M_ice` 7.76 → 9.02 µg, `rho_gas` 6e-4 → 5e-4, zones 43 + 77 matched
    → 42 + 78 equal-mass, `flux_lim_i` 0.06 → 1e6 (off), `freeze` `("flux_e_grad",)` → `()`.
    These are the settings of `scripts/gap_campaign.py`. The brems cutoff ([item 2](deviations.md)) and the
    homologous viscosity ([item 3](deviations.md)) are unchanged; they were not retested.
  - `campaign_bounded.py` writes to `results/campaign_v3` by default; `--paper_target`
    uses 9.02 µg. `launch_campaign.sh` logs to `logs/campaign_v3_XX.log`.
  - `test_spitzer_conductivity_value` now compares with Spitzer's formula, a different
    representation; the old version rebuilt the code's own expression and passed with the
    error. `test_default_adjoint_is_ascent_direction` now also requires the run to reach
    t_stop. `test_initial_grid_masses_and_radii` reads n_gas from the config.
  - The gap scripts divide the fix back out for their uncorrected variants ([tool page](tools.md)).
    Checked: `base` still gives Y 4.084e14, χ 0.297.
  - Uncorrected-model figures moved to `figures/uncorrected_kappa/`, NN results to
    `results/uncorrected_kappa/`; campaign v2 stays in `results/campaign_v2/`.
  - Figs. 4–9 regenerated with the corrected model. Campaign v3 targets 0–4 were run by
    `gap_campaign.py` (identical settings) and copied into `results/campaign_v3/`
    (`PROVENANCE.txt`). Targets 5, 11 and 15, and two width-256 sweep runs, were killed by the
    OOM killer (19 processes on 15 GB) and restarted from scratch; their fragments are in
    `results/campaign_v3_killed_oom/` and `results/nn_sweep_killed_oom/`. A restarted
    campaign must not append to an old `target_XX.jsonl`: move the old one aside first.
  - `reference.fit_gopalaswamy(..., P0=None)` fits the foot power too, and Fig. 5 uses it.
    With P0 fixed at 0.015 TW, the corrected designs (foot ≈ 1e-3 TW) put β1 on its bound;
    a user of the old Fig. 5 legend saw that bound, not the rise shape. New test
    `test_gopalaswamy_fit_with_free_foot_power` (with a negative control).
  - `plot_implosion.fig5` replays with up to 120k steps (was 40k, fewer than the corrected
    designs can need), stops if the replay does not reach t_stop, and prints the logged
    against the recomputed χ (0.6591 and 0.6591).
  - `summarize.py --campaign DIR` selects the campaign directory for Figs. 4–5.
- The gap diagnostic.
  - Added `scripts/gap_diagnosis.py`, `scripts/gap_adjoint_check.py` and
    `scripts/gap_campaign.py`, with outputs in `results/gap_diag/` and `logs/gap_diag/`
    (see ["Diagnostic: cause of the gap"](diagnostics.md#diagnostic-cause-of-the-gap)). No existing result or default changed.
  - `campaign_bounded.py` gained `--target R_UM M_UG`. The defaults are unchanged.
  - Not changed: `physics.kappa_e` and `kappa_i` still carry the units error, and
    `test_spitzer_conductivity_value` still passes with it.
- Earliest recorded changes:
  - Default adjoint freeze changed from `("flux_e",)` to `("flux_e_grad",)` ([item 6](deviations.md)).
    Gradients now include the dependence of q_FS on T_e. Campaign v1 (old default) is
    kept in `results/campaign/`, v2 in `results/campaign_v2/`.
  - Campaign restarts now run from the stage's best point, and stage budgets were
    rebalanced to 250/200/250/200.
  - `tests/pulse_ref.py` moved to `diffimplode/reference.py`, with a pointer left behind.
  - Added the `Config.picard_e` option (default 0; it does not stabilise the exact adjoint
    and is kept for the record).
  - Exploration lr for Fig. 7 set to 1e-4 ([item 12](deviations.md)). `nn_optimize.py` now stops when the
    pulse collapses to zero power, and reads the pretraining target next to `--init_params`.
  - `campaign_bounded.py` gained `--init reference`, `--first_stage` and `--paper_target`
    for the diagnostic above. The defaults are unchanged.
  - Fig. 6 now has two panels (χ = 0.2 and 0.15), and `fig6_table_<level>.txt` replaces
    `fig6_table.txt`.
