# A reproduction and an audit of two published fusion design methods

This repository holds two small projects on published methods from inertial fusion research:
the inverse design of implosions by differentiable simulation, and the similarity-scaling rules
for MagLIF loads. I chose the topics and directed the work. A few AI coding
agents wrote the code, ran the computations and wrote the text, including this file
([How this was made](#how-this-was-made)).

## Contents

| folder | what it is | result | details |
|---|---|---|---|
| `diffimplode_repro/` | A JAX reproduction of Crilly et al., "High-dimensional inverse design of inertial fusion implosions via differentiable simulation" (arXiv:2606.08827), rebuilt from the paper's text. | Figs. 2–3 (Sod shock tube) show the features the paper describes, with one exception in Fig. 2; the numbers differ from the paper's. Figs. 4–9 (implosions) show the method and the qualitative behaviour; the numbers differ. With the paper's fitted pulse on the target of its Fig. 5, the yield is 2.31e15 against the paper's 1.93e15. The peak density is 17% above the paper's, outside the 10% set before the comparison was run. A further study optimises the pulse for fuel energy and for areal density instead of the paper's objective: areal density needs a different pulse (about 50% more of it, 75% less χ), and fuel energy changes by about 6% between pulses. | [diffimplode_repro/README.md](diffimplode_repro/README.md) |
| `scaling_audit/` | An implementation of the MagLIF similarity-scaling prescriptions of Ruiz et al. (arXiv:2209.14909, 2209.14911), evaluated below the 20 MA anchor load. | From 20 MA down to 1 MA the six parameters the rules conserve stay within 3%. Four assumptions of the reduced model fail between 5.3 and 8.5 MA, and the electron Hall parameter at 4 MA is 0.12 of its 20 MA value. Five of the nine checks of the implementation against the papers fail their tolerances; one discrepancy (Φ, 6% high) is unexplained. | [scaling_audit/README.md](scaling_audit/README.md) |

## How this was made

**Tools.** Claude Code 2.1.337 with the models Claude Opus 5.5 and Claude Fable 5.2. The agent
wrote the code, ran the computations, and wrote the READMEs and the files under `docs/`. Opus
5.5 wrote the first version of the reproduction. Fable 5.2 wrote the scaling audit, the
diagnostic that found the units error described below, the comparison of Fig. 2 with the
paper's curves, and the study of other objectives, which the owner proposed.

**Direction.** The owner chose the two topics in conversation with the agent and asked for the
paper to be reproduced figure by figure. When the implosion figures did not match the paper,
the owner asked for the cause; the same happened later for Fig. 2. The owner also asked for a
single script that regenerates any subset of the figures to keep things as deterministic as possible.

**Checks.** Each folder's README lists its checks:

- problems with known answers: Sod's shock tube against the exact Riemann solution, and Noh's
  problem;
- gradients from automatic differentiation against finite differences;
- hypotheses and pass criteria written in a script's header before its first run
  (`scaling_audit/gate.py`, and `scripts/gap_diagnosis.py`, `scripts/patch_retest.py` and
  `diffimplode/noh.py` in `diffimplode_repro/`). Results that fail these criteria are reported
  as failures, and the tolerances in `gate.py` have not been changed;
- negative controls: a deliberately wrong exponent and a wrong liner index, which `gate.py`
  must reject;
- replays: the best design logged by an optimisation run is recomputed from the saved pulse;
- a clean copy: the 34 tests of `diffimplode_repro/tests/` pass in a fresh Python environment,
  and the nine figures redraw identically from a copy that holds only the published files.

**Compute.** The implosion optimisation runs (the campaign of Figs. 4–5) recorded 66.9 hours of
single-core CPU time. The other runs whose logs record elapsed time add at least 16 hours,
and the study of other objectives 11.7 hours. Three groups of runs are not counted: the
diagnostic runs, the neural-network runs with the uncorrected model, and the Fig. 2 scans of
item 14. Everything ran on one workstation; its GPU was used only to pretrain the neural
networks.

**Errors found.**

- In the first version of `diffimplode_repro` the heat conductivities were 6.24e11 times too
  large, a units error. The runs did not fail, because the flux limiter capped every heat
  flux. The unit test passed, because it computed its expected value from the same expression
  as the code. `scripts/gap_diagnosis.py` exposed the error: its baseline run gave gas ions at
  130 keV. Figs. 4–9 were then recomputed (`diffimplode_repro/README.md`, second paragraph).
- With 19 processes on 15 GB of RAM, the operating system killed three campaign runs and two
  network-sweep runs without a traceback. They were restarted from scratch.
- In `scaling_audit`, one reference value in `gate.py` had been typed from memory and was
  wrong. It was corrected later; the first version and its output are in
  `scaling_audit/history/`.
- An earlier README of `diffimplode_repro` said that Figs. 2–3 were reproduced
  quantitatively. An overlay on the curves read from the paper's Fig. 2 showed that the
  gradient error grows with the time step far more slowly here than in the paper, and the
  statement was corrected (`diffimplode_repro/docs/deviations.md`, item 14).

- In the study of other objectives in `diffimplode_repro`, the optimiser reported a pulse
  with 12% more fuel energy than the reference, and a second run from a different start
  agreed. Re-evaluated with a smaller time step and more zones, the pulse had no more fuel
  energy than the reference: the gain was numerical error of the solver
  (`diffimplode_repro/docs/objective-study.md`).

## Running it

`diffimplode_repro/` needs Linux (its job scheduler uses `taskset` and `/proc/meminfo`) and
Python 3.13, with the package versions pinned in `diffimplode_repro/requirements.txt`.

`diffimplode_repro/`:

```
cd diffimplode_repro
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/make_figures.py --dry-run
```

The last command prints the job plan for all nine figures and runs nothing. Verified:
exit status 0 (Python 3.13.13, the repository's `.venv`).

`scaling_audit/` (needs `mpmath`):

```
cd scaling_audit
python3 gate.py
```

Verified in a copy of the folder with mpmath 1.3.0: it runs in about 10 s, prints
the same text as `scaling_audit/gate_output.txt`, writes `gate_results.json` in the current
directory, and exits with status 1 because some of its checks fail (verdict OPEN; see
`scaling_audit/README.md`).

## Licence

The code is under the licence in [LICENSE](LICENSE). Numbers digitised from third-party papers
(for example `diffimplode_repro/results/gap_diag/paper_fig5_digitised.npz`) remain the work of
those papers' authors.
