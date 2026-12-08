# diffimplode — a reproduction of Crilly et al., arXiv:2606.08827

A. J. Crilly, P. Travis, J. P. Brodrick, J. B. Coughlin and A. S. Joglekar, "High-dimensional
inverse design of inertial fusion implosions via differentiable simulation",
arXiv:2606.08827v1 (7 June 2026), https://arxiv.org/abs/2606.08827v1. All statements below
about "the paper" refer to v1, the only version when this was written.

The paper and its arXiv page link no code or data release at the time of writing. The paper
does not state:
- the FEOS tables it uses (FEOS is cited; the tables are not distributed with the paper);
- the random seeds;
- the values of the optimiser stage schedule, apart from T0 (1 eV, then 0.1 eV);
- the pulse-family generators (each family is described in one line);
- the times at which the NN pulse is sampled.

This repository rebuilds the method from the text. It re-runs every numerical figure and
records each place where the rebuild had to choose something the paper does not state.
**Figures 2–3 (Sod) reproduce the features the paper describes with one exception, and not
its numbers: the losses here are 2.5–3× lower, and in Fig. 2 the gradient error grows far
more slowly with the time step than in the paper ([results notes](docs/results-detail.md), [item 14](docs/deviations.md)).
Figures 4–9 (implosions) reproduce the method and the qualitative behaviour, but not the
paper's numbers.** The reasons are
measured and listed below.

**The conductivity units error and how it was found.** In the first version of this code,
`physics.kappa_e` and `kappa_i` returned the coefficient of ∇(kT) with kT in erg, while the
solver applies them to ∇T with T in eV, so both were 1/eV = 6.24e11 too large. The runs did
not fail: the flux limiter capped every heat flux, so wherever a temperature gradient
existed the flux sat on the limiter. The unit test of κ_e passed because it computed its
expected value from the same expression as the code. The error showed up in
`scripts/gap_diagnosis.py`, which runs the paper's fitted pulse on the paper's Fig. 5 target
with one model choice changed at a time: the baseline run's bang-time profile (shell
isothermal at 0.54 keV, gas ions at 130 keV) did not resemble the profiles in the vector
data of Fig. 5, and the units hypothesis was added after that run (["Diagnostic: cause of the
gap"](docs/diagnostics.md#diagnostic-cause-of-the-gap), point 1). The same diagnostic found that the target of the paper's Fig. 5 (9.02 µg of
ice in 42 + 78 equal-mass zones, 0.116 µg of gas, read from the figure's vector data)
differs from the one this code had taken from the text's stagnated mass of 7.76 µg
(point 2). Six workarounds had been added while the error was present. After the fix,
three were removed: the frozen limiter gradient in the adjoint ([item 6](docs/deviations.md)), geometric zoning
([item 4](docs/deviations.md)) and the 6e-4 g/cc gas fill ([item 10](docs/deviations.md)). The homologous viscosity is no longer
needed but is still the default ([item 3](docs/deviations.md)). The bremsstrahlung cutoff ([item 2](docs/deviations.md)) and the
lower NN learning rate ([item 12](docs/deviations.md)) were retested and are still needed. The ion flux limiter was also switched off ([item 15](docs/deviations.md)). Figs. 4–9 were regenerated
with the corrected model; the uncorrected results are kept in `results/uncorrected_kappa/`
and `results/campaign_v2/` (their figures were deleted). Figs. 2–3 (Sod) do not use
conduction and are unaffected.

Details: [notes per figure](docs/results-detail.md), [deviations, items 1–16](docs/deviations.md), [diagnostics](docs/diagnostics.md), [tools](docs/tools.md), [change log](docs/CHANGELOG.md).

## Model check

χ in this file is χ_noα, the no-alpha ignition parameter of the paper's Eq. 11,
(ρR)^0.61 (0.12 Y/10^16 / M[mg])^0.34 (`physics.chi_no_alpha`). For the implosion
campaign, "evaluations" are L-BFGS-B function evaluations, one line each in
`target_XX.jsonl`.

**Model check against the paper's best design.** The paper's fitted pulse (Eqs. 18–19) on
the target of its Fig. 5 (400 µm, 9.02 µg of ice), default settings
(`gap_diagnosis.py kfix_paper_fli_off`):

| | this model | paper | uncorrected model (400 µm, 7.76 µg) |
|---|---|---|---|
| yield | 2.31e15 | 1.93e15 | 4.1e14 |
| χ, divided by the simulated mass (9.14 µg with the gas) | 0.548 | — | 0.30 |
| χ, divided by the paper's stagnated mass, 7.76 µg | 0.579 | 0.527 | — |
| ⟨ρR⟩ | 201 mg/cm² | 190 | 178 |
| bang time | 1.82 ns | 1.83 | 1.77 |
| ρ_max over the whole run | 836 g/cc | — | 739 |
| peak ρ at bang time | 822 g/cc | 713 | 649 |
| T_i, T_e at 1 µm | 14.7, 8.1 keV | 13.1, 7.6 (at 1.16 µm) | 130, 6.0 |
| ρ at 1 µm | 48 g/cc | 43 (42.8 at 1.16 µm) | 5.1 |

The paper's values are from its text (yield, χ, ⟨ρR⟩) and from the vector data of its
Fig. 5 (the rest). χ is given under both mass conventions because the paper's χ divides by
the stagnated mass, while this code divides by the whole simulated mass
(`results/gap_diag/kfix_paper_fli_off.json`; ["Diagnostic: cause of the gap"](docs/diagnostics.md#diagnostic-cause-of-the-gap), point 2).
The yield is 20% above the paper's, against 4.7× below before. ρ_max is 17% high and the
shell is colder than the paper's (["Diagnostic: cause of the gap"](docs/diagnostics.md#diagnostic-cause-of-the-gap), "What this does not
settle").

ρ has two definitions in this file. `gap_diagnosis.py` and the diagnostic tables use the
maximum over the whole run (`rho_max` in `results/gap_diag/*.json`); the paper's Fig. 5
profile, the Fig. 5 values in [docs/results-detail.md](docs/results-detail.md) and `results/fig5_summary.npz` use the peak at bang
time (`rho_peak_bang` in the same JSON files).

**This configuration fails the pass rule declared for the diagnostic.** `gap_diagnosis.py`
states, in a header written before its first run, that a variant explains the gap only if
the yield is within 30% of the paper's and ⟨ρR⟩, bang time and ρ_max are within 10%. Yield
(+20%), ⟨ρR⟩ (+6%) and bang time (−0.7%) pass. ρ_max fails: 836 g/cc over the run, 17%
above the paper, and 822 g/cc at bang time, 15% above.

**The agreement is partly a calibration on Fig. 5.** The ion flux limiter was switched off
because, with it at 0.06, the gas ions stay near 145 keV and the hot spot does not match
Fig. 5 ([diagnostic point 3](docs/diagnostics.md#diagnostic-cause-of-the-gap), [item 15](docs/deviations.md)). The bremsstrahlung cutoff was not tuned to the same
figure, on the grounds that this would be a calibration ([item 2](docs/deviations.md)). The target mass, gas fill
and zoning were read from the figure's vector data, not tuned.

## Results against the paper

| Fig. | quantity | paper | this reproduction |
|---|---|---|---|
| 1 | schematic | — | redrawn (`figures/fig1.png`) |
| 2 | AD–FD gradient MSE against Δt/Δt_stable | dip at the FD time step; smooth Q below conditional Q for uniform P (read from the figure: median ratio ≈ 4e3 at Δt/Δt_stable = 1e-3, ≈ 2e2 at 0.064); growth towards Δt_stable, finite up to 1 | dip at 0.064 (FD Δt; min 3.1e-12); uniform P: conditional/smooth = 7e+04; diverges from Δt/Δt_stable = 0.36, where the forward run itself is unstable ([item 14](docs/deviations.md)) |
| 3 | Sod inverse design, 10,000 epochs | lowest loss falls below the true-IC loss (read from the figure: ≈ 8.7e-5 against ≈ 1.13e-4) | lowest MSE 2.88e-05 < true-IC MSE 4.58e-05 |
| 4 | campaign, top 10 of 16 targets | best χ 0.527; convergence in O(1000) epochs (x axis to 2000 epochs; the top-10 trajectories end between about 940 and 2000) | peak χ 0.42–0.66 after ≤ 919 evaluations |
| 5 | best design | R 400 µm, stagnated mass 7.76 µg (text); 9.02 µg of ice in the zoning of its Fig. 5; χ 0.527 (divides by the stagnated mass), Y 1.93e15, ⟨ρR⟩ 190 mg/cm²; Gopalaswamy fit β1 5.4, β2 2.9, t_rise 1.1 ns | R 328 µm, M 5.45 µg of ice; χ 0.659 (divides by the simulated mass, 5.51 µg with the gas), Y 2.06e+15, ⟨ρR⟩ 218 mg/cm², bang 2.22 ns; fit β1 4.2, β2 2.2, t_rise 1.68 ns, P0 1.5e-03 TW |
| 6 | iterations to cross χ against width (gauss start, lr 3e-3) | N = 315 w^−0.74 at χ = 0.2 | χ = 0.2: 9/12 runs cross within 60 iterations, N = 140 w^-0.57; χ = 0.15: 10/12 runs cross within 60 iterations, N = 112 w^-0.68 |
| 7 | NN exploration trajectories | χ ≈ 0.4 within 50 iterations in some cases; overshoot | gauss_s0 0.38, picket_s0 0.32, rect_s0 0.29 |
| 8 | circled pulses | similar χ; all exceed the energy budget by ≥ 2.6%, one by 59% | gauss_s0 iteration 249: χ 0.376, E/Emax 1.11; gauss_s0 iteration 224: χ 0.369, E/Emax 1.18; picket_s0: χ 0.323, E/Emax 1.17; rect_s0: χ 0.294, E/Emax 1.05 |
| 9 | after fine-tuning | energy violation reduced; χ not always kept (pulse 2) | 1: χ 0.376→0.405, E/Emax 1.11→1.00; 2: χ 0.369→0.405, E/Emax 1.18→1.00; 3: χ 0.323→0.340, E/Emax 1.17→1.00; 4: χ 0.294→0.396, E/Emax 1.05→1.00 |

Notes per figure: [docs/results-detail.md](docs/results-detail.md).

## Figures

All nine are in `figures/`; [docs/results-detail.md](docs/results-detail.md) describes each.

![Fig. 5](figures/fig5.png)

Fig. 5: best campaign design (target 14: 328 µm, 5.45 µg of ice, χ 0.659): zone radii, profiles at peak neutron production, pulse with its Gopalaswamy fit, pressure gradient per zone.

![Fig. 6](figures/fig6.png)

Fig. 6: iterations to cross χ = 0.2 (left) and 0.15 (right) against network width; open triangles did not cross within the 60-iteration cap; dotted, the paper's fit.

![Fig. 3](figures/fig3.png)

Fig. 3: Sod inverse design; the lowest loss (MSE 2.88e-5) falls below the loss of the true initial conditions (4.58e-5, dashed).

![Fig. 2 against the paper](figures/fig2_comparison.png)

Fig. 2: AD–FD gradient error against Δt, medians and interquartile bands over 10 members, over the paper's curves (faint, read from its figure's vector data; [item 14](docs/deviations.md)).

## How it was checked

- **Known answers** (`pytest tests/`, 34 tests). Sod's problem against the exact Riemann
  solution (Toro's star state to 2e-5, ExactPack to 1e-9). Noh's problem in slab, cylinder
  and sphere: the slab meets the 2% plateau / 1% shock-position bar at N = 400; both
  viscosity forms meet it in the cylinder and the sphere only at N = 800 and 1600
  ([item 3](docs/deviations.md)).
- **Adjoint against finite differences.** Sod: AD and central differences at the same Δt
  agree to 1e-4. Implosion: the 1% test passes the exact adjoint and fails the
  all-coefficients-frozen approximation (1.6–1.7%; [item 6](docs/deviations.md)); for the
  paper's fitted pulse in the corrected model, FD/|g| = 1.0004–1.0006
  ([diagnostics](docs/diagnostics.md), point 4).
- **One model choice at a time against Fig. 5** (`scripts/gap_diagnosis.py`; hypotheses and
  pass rule written in its header before the first run). It found the conductivity units
  error; the current model fails its ρ_max criterion ([model check](#model-check)).
- **Replays.** The best χ logged by the campaign equals the χ recomputed from the saved
  pulse: 0.6591 for target 14, 0.5803 on the paper's target ([tools](docs/tools.md)).

## Main deviations from the paper

All 16 are in [docs/deviations.md](docs/deviations.md).

- [Item 1](docs/deviations.md): an analytic EOS with degenerate electrons replaces the FEOS tables, which are not distributed.
- [Item 2](docs/deviations.md): bremsstrahlung is multiplied by T⁴/(T⁴ + (200 eV)⁴); the paper gives no formula.
- [Item 3](docs/deviations.md): the artificial viscosity acts only on the non-homologous part of the velocity jump; the paper's plain form gives χ 12% lower for its pulse.
- [Item 5](docs/deviations.md): a Courant-limited Δt instead of a fixed Δt.
- [Item 7](docs/deviations.md): the campaign's stage values, not given in the paper, are chosen here; 16 targets against the paper's ~50.
- [Item 12](docs/deviations.md): the NN exploration learning rate is 1e-4, not 3e-3.
- [Item 14](docs/deviations.md): Fig. 2 depends on four things the paper does not state; each was varied. The paper's fast growth of the gradient error with Δt is not reproduced by this repository's leapfrog solver; its structure is reproduced when the time step is forward Euler (`figures/fig2_euler_comparison.png`), its levels are not.
- [Item 15](docs/deviations.md): the ion heat flux is not flux-limited, a choice made to match the hot spot of Fig. 5.
- [Item 16](docs/deviations.md): the simulated ice mass is the 9.02 µg of Fig. 5's zoning, not the text's 7.76 µg stagnated mass.

## Beyond the paper: other objectives

The paper's optimiser was also run on the Fig. 5 target with two other objectives, the
energy of the gas fill and the peak areal density, at 25 kJ and at 2.5 kJ of laser energy
([docs/objective-study.md](docs/objective-study.md)). The areal-density pulse reaches
43–54% more peak ρR than the χ-optimal pulse at 25 kJ and loses 75% of χ. The fuel-energy
pulse gains about 6% in fuel energy and loses 58% of χ. With the campaign's 120 zones and
1 ps cap on the time step the optimiser first reported a fuel-energy gain of 12%; a
re-evaluation with a smaller time step and more zones removed it, and the 6% comes from an
optimisation continued with twice the zones.

![Pulses for the three objectives](figures/objective_study_pulses.png)

Laser power against time measured from the burn-weighted time, for pulses optimised for χ,
fuel energy and areal density (left 25 kJ, right 2.5 kJ; top linear, bottom logarithmic).

## Install

Linux only. `scripts/make_figures.py` pins each job to CPU cores with `taskset` and reads
free memory from `/proc/meminfo`; on another system it stops at the start with a message
(`--dry-run` still works). The other scripts are plain Python, but all results here were made
on Linux (WSL2) and nothing has been run elsewhere.

Python 3.13 (the results were made with 3.13.13). From `diffimplode_repro/`:

```
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install "git+https://github.com/lanl/ExactPack@9bacc477eb791e959c9621e771fc7a725db755fa"   # optional
.venv/bin/python -m pytest tests/
```

ExactPack is not on PyPI; without it the Sod test that compares with it is skipped. The tests
took 73 s on CPU (34 passed; fresh venv as above). `requirements.txt` installs
CPU-only JAX. The GPU packages listed there as optional are used only for NN pretraining;
with them installed JAX runs everything on the GPU by default, which is much slower for these
simulations, so set `JAX_PLATFORMS=cpu` (`make_figures.py`, `launch_campaign.sh` and
`nn_queue.sh` set it for their jobs).

Run every command from `diffimplode_repro/`, as `.venv/bin/python scripts/...` or, after
`source .venv/bin/activate`, as `python scripts/...` (the form used below). Paths in
commands, job files and logs are relative to this directory. `scripts/launch_campaign.sh`
and `scripts/nn_queue.sh` use `$PYTHON` if it is set, else `.venv/bin/python`, else `python`.

Not in git (see the top-level `.gitignore`): the NN parameter files (`*.eqx`, 3.7 GB in
1,497 files) apart from the four circled pulses of Figs. 8–9
(`results/nn/fig7_{gauss_s0_params_i0249,gauss_s0_params_i0224,picket_s0_params_i0249,rect_s0_params_i0249}.eqx`),
the pretrained networks in `results/nn_pretrained/`, the backups in `results/_previous/` and
the queue logs `logs/*_queue.log`. All other results, logs and figures are in git. From a
clone:
- `python scripts/make_figures.py --plot-only` redraws all nine figures. In a copy of
  exactly the files git would commit, it took 18–29 s (two runs) and all nine PNGs were byte-identical to
  `figures/`.
- Fig. 7 reads its circled pulses from `results/nn_circled.json`. Picking them again
  (`python scripts/plot_nn.py fig7 --repick`) needs all 736 parameter snapshots of the
  Fig. 7 runs, so it stops with a message in a clone.
- The Fig. 9 fine-tuning runs (`results/nn_fig9_jobs.txt`) start from the four snapshots in
  git.
- Recomputing Figs. 6–9 starts by pretraining the networks again (`scripts/nn_pretrain.py`),
  as `results/nn_pretrained/` is not in git. Whether that reproduces the published networks
  bit for bit has not been checked.

## Reproducing the figures

```
python scripts/make_figures.py                     # all nine figures, compute + plot (~4 h on 20 cores)
python scripts/make_figures.py 2 3                 # a subset: figure numbers or ranges
python scripts/make_figures.py 4-9 --plot-only     # replot from the results on disk (under a minute)
python scripts/make_figures.py 7 9 --dry-run       # print the jobs, their order and measured times
```

`make_figures.py` runs each figure's computation (Sod runs, the 16-target campaign, NN
pretraining and runs) as pinned CPU jobs under a memory gate (one core each; the Fig. 2–3 Sod
runs take four, as when their results were first made), then its plot. Figs. 4–5
share the campaign; Figs. 8–9 need the Fig. 7 runs, so they rerun them unless `--plot-only`.
A computation first moves its old outputs to `results/_previous/<step>/`. `--dry-run` lists the
individual commands, which can also be run by hand. Logs: `logs/make_figures/<job>.log`.

`make_figures.py` has not been run end to end. Through it, only the Fig. 2–3 computations
were rerun (`logs/make_figures/fig2_gradcheck.log`, `fig3_sod_inverse.log`) and all nine
figures were redrawn with `--plot-only`. The results behind Figs. 4–9 were computed before
`make_figures.py` existed, by `scripts/launch_campaign.sh`, `scripts/nn_queue.sh` and
`scripts/gap_campaign.py`. The "~4 h" above is built from per-job times measured in those
runs (`--dry-run` prints them), not from an end-to-end run.

All runs are single-core CPU processes (JAX, float64). Each process needs 0.6–0.85 GB of RAM:
**on a 15 GB machine run at most ~15 at once.** With 19 at once the OOM killer took three
campaign targets, without a traceback (check `journalctl -k`).

Run times, and why the simulations do not use the GPU: [docs/tools.md](docs/tools.md#run-times-and-the-gpu).

## Layout

| path | what |
|---|---|
| `diffimplode/sod.py` | Sod shock tube: VNR Lagrangian hydro, exact Riemann solution (JAX), loss (Eqs. 3–8) |
| `diffimplode/physics.py` | EOS (analytic FEOS substitute), transport, bremsstrahlung, Bosch–Hale, χ_noα (Eq. 11), ablation pressure (Eqs. 1, 16) |
| `diffimplode/implosion.py` | spherical implosion solver, metrics, history recorder, bounded pulse (Eqs. 12–15, 17) |
| `diffimplode/nn_pulse.py` | MLP pulse with Fourier features (Eqs. 20–25), pretraining families, pretraining |
| `diffimplode/reference.py` | Gopalaswamy / Nuckolls pulse shapes (Eqs. 18–19) and their fit |
| `diffimplode/noh.py` | Noh's converging-shock problem through the implosion hydro step (slab, cylinder, sphere), with its exact solution |
| `diffimplode/objectives.py`, `scripts/objective_study.py`, `scripts/summarize_objective_study.py`, `results/objective_study/` | pulse design for fuel energy and areal density instead of χ, at two scales ([docs/objective-study.md](docs/objective-study.md)) |
| `diffimplode/scan.py` | checkpointed `lax.scan` (the adjoint memory strategy of Fig. 1) |
| `scripts/` | `make_figures.py` (regenerates any subset of the figures), one driver per figure, plotting |
| `tests/` | known-answer tests (`pytest tests/`; 34 tests, 73 s on CPU, see [Install](#install)) |
| `results/`, `figures/`, `logs/` | outputs |
| `figures/fig2_comparison.png`, `figures/fig2_euler_comparison.png`, `scripts/plot_fig2_comparison.py`, `scripts/plot_fig2_integrators.py`, `scripts/fig2_probe.py`, `scripts/fig2_tie_check.py`, `scripts/fig2_integrator_scan.py`, `results/fig2_probe/` | Fig. 2 against the paper's curves, and the probes of the settings its Fig. 2 does not state ([item 14](docs/deviations.md)) |
| `docs/` | [results-detail.md](docs/results-detail.md) (notes per figure), [deviations.md](docs/deviations.md) (items 1–16), [diagnostics.md](docs/diagnostics.md) (the gap in Figs. 4–5), [tools.md](docs/tools.md) (what each module and script is for; run times), [CHANGELOG.md](docs/CHANGELOG.md) |

Result files that no figure uses: [docs/results-detail.md](docs/results-detail.md#result-files-that-no-figure-uses).
