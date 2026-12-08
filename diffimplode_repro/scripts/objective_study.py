"""Pulse design for objectives other than chi, at two scales (docs/objective-study.md).

The optimiser, the pulse parameterisation and the stage schedule are those of
campaign_bounded.py (500 theta, L-BFGS-B, four stages); only the quantity that is maximised
changes. Target: the paper's Fig. 5 target (R = 400 um, 9.02 ug of ice).

Objectives (diffimplode/objectives.py):
  chi    the no-alpha ignition parameter (Eq. 11), as in the paper;
  egas   the largest internal energy the gas fill reaches (energy coupled into the fuel);
  rhor   the largest areal density, with convergence beyond the reference design's penalised.
Scales:
  full   25 kJ, 25 TW peak;
  tenth  one tenth of the laser energy with the target scaled hydro-equivalently:
         length factor s = 0.1^(1/3) = 0.464, so R = 186 um, 0.90 ug, 2.5 kJ, 5.4 TW peak.

Reference design: the chi-optimal pulse that campaign_bounded.py found for this target
(results/gap_diag/campaign_kfix_fig5/target_00_theta.npz, chi 0.5803). `reference` evaluates
it at both scales (at `tenth` with its times and power scaled) and writes the four reference
values per scale to results/objective_study/reference.json. Each objective is divided by its
reference value, so every run minimises
    -C0 * score + lambda * (smoothness of theta),   C0 = chi of the reference at full scale,
and the smoothness term has the same weight relative to the objective in every run. For
chi at full scale this is exactly the objective of campaign_bounded.py.

Questions, predictions and decision rules. Written before the first optimisation run; the
only runs made before this text were forward evaluations of the reference design and of the
campaign's initial ramp pulse.

  G1  Replication. The chi run at full scale is the same optimisation as the existing
      campaign run. Pass: its best chi is within 1% of 0.5803.
  G2  Optimiser spread. A second chi run at full scale starts from a flat pulse (--init
      flat) instead of the ramp. The difference between the two chi runs, in each metric,
      is the spread. A difference between objectives is reported as a difference only if it
      is at least twice the spread in that metric and at least 2%.
  G3  Validity. An evaluation counts only if it is finite and reached t_stop. The final
      designs are re-evaluated with t_stop extended by 0.3 ns * s; E_gas, rhoR_max and CR
      must change by less than 0.5%, otherwise the extreme was cut off and the design is
      rerun with the longer t_stop.

  Q1  Does the objective change the design? For objectives A and B, the loss is
      L(A|B) = 1 - score_A(design optimised for B) / score_A(design optimised for A),
      a 3 x 3 table per scale. No threshold beyond G2.
  H1  The rhor design delivers its energy later than the chi design (energy-weighted mean
      time of the pulse, as a fraction of its length) and has a lower shell speed.
  H2  The egas design has a higher shell speed and a higher convergence ratio than the chi
      design.
  Q2  Are the losses of Q1 different at one tenth of the energy? No prediction.
  Not tested: whether chi gives unusable gradients when the yield is negligible. Under
  hydro-equivalent scaling the implosion speed is kept, so the yield stays finite (the
  reference design gives chi 0.30 at `tenth`).

Usage (from diffimplode_repro/):
  python scripts/objective_study.py reference
  python scripts/objective_study.py run OBJECTIVE SCALE [--init ramp|flat] [--max_evals N]
  python scripts/objective_study.py run OBJECTIVE SCALE --refine 2     (added after the runs:
      one more stage from the stage-4 design with twice the zones; see docs/objective-study.md)
Outputs: results/objective_study/<objective>_<scale>[_flat].jsonl (one line per function
evaluation), ..._theta.npz (best design), ..._stageN.npz.
A restarted run appends to an existing .jsonl: move the old one aside first.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import diffimplode.implosion as I
import diffimplode.objectives as O

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results", "objective_study")
REF_THETA = os.path.join(ROOT, "results", "gap_diag", "campaign_kfix_fig5", "target_00_theta.npz")
REF_JSON = os.path.join(OUT, "reference.json")
R_OUT, M_ICE = 400e-4, 9.02e-6
SCALES = dict(full=1.0, tenth=0.1 ** (1.0 / 3.0))
STAGES = [dict(T0=1.0, lam=1e-2, n_gas=20, n_ice=40, maxfun=250),      # as campaign_bounded.py
          dict(T0=1.0, lam=1e-3, n_gas=43, n_ice=77, maxfun=200),
          dict(T0=0.1, lam=1e-3, n_gas=43, n_ice=77, maxfun=250),
          dict(T0=0.1, lam=1e-4, n_gas=43, n_ice=77, maxfun=200)]
N_THETA = 500
KEY = dict(chi="chi", egas="E_gas", rhor="rhoR_max")


def base_config(s, **kw):
    return O.scaled_config(I.Config(R_out=R_OUT, M_ice=M_ICE, **kw), s)


def evaluate(theta, s, t_stop, n_t=60000, **kw):
    cfg = base_config(s, **kw).with_(t_stop=t_stop, n_t=n_t)
    m = jax.jit(lambda t: O.metrics_ext(cfg, O.scaled_pulse(t, s)))(jnp.asarray(theta))
    return {k: float(v) for k, v in m.items()}


def reference():
    d = np.load(REF_THETA)
    ref = {}
    for name, s in SCALES.items():
        m = evaluate(d["best_theta"], s, float(d["t_stop"]) * s, n_t=43192, T0=float(d["T0"]),
                     n_gas=int(d["n_gas"]), n_ice=int(d["n_ice"]))
        assert m["t_end"] >= float(d["t_stop"]) * s * (1 - 1e-9)
        ref[name] = dict(s=s, **m)
        print(name, json.dumps(ref[name]), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(ref, open(REF_JSON, "w"), indent=1)


def run(objective, scale, init, max_evals, refine=0, refine_evals=200):
    """Four-stage optimisation from `init`. With refine = k > 0, one further stage instead:
    it starts from this run's stage-4 design and uses k times as many zones and the cap on
    the time step divided by k^2 (tag <objective>_<scale>_refined, saved as stage 5). The
    reference values are then those of the reference design at the same resolution."""
    s = SCALES[scale]
    allref = json.load(open(REF_JSON))
    ref, C0 = allref[scale], allref["full"]["chi"]
    factor = C0 / ref[KEY[objective]]            # exactly 1.0 for chi at full scale
    tag = f"{objective}_{scale}" + ("" if init == "ramp" else f"_{init}")
    stages, stage0 = STAGES, 0
    if refine:
        start = np.load(os.path.join(OUT, tag + "_stage4.npz"))["theta"]
        stages, stage0, tag = [dict(T0=0.1, lam=1e-4, n_gas=43 * refine, n_ice=77 * refine, maxfun=refine_evals,
                                    dt_max=1e-12 / refine**2, n_cap=60000 * refine**2)], 4, tag + "_refined"
        d = np.load(REF_THETA)
        ref = evaluate(d["best_theta"], s, float(d["t_stop"]) * s, n_t=stages[0]["n_cap"], T0=0.1,
                       n_gas=43 * refine, n_ice=77 * refine, dt_max=1e-12 / refine**2)
        assert ref["t_end"] >= float(d["t_stop"]) * s * (1 - 1e-9)
        factor = C0 / ref[KEY[objective]]
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, tag + ".jsonl")
    theta_path = os.path.join(OUT, tag + "_theta.npz")
    print(f"{tag}: s = {s:.4f}, R_out = {R_OUT*s*1e4:.1f} um, M_ice = {M_ICE*s**3*1e6:.3f} ug, "
          f"factor {factor:.6g}", flush=True)

    theta = -1.0 * np.abs(np.linspace(-1, 1, N_THETA)) if init == "ramp" else np.zeros(N_THETA)
    theta = start if refine else theta
    best = dict(score=-np.inf)
    n_eval = 0
    t_start = time.time()

    class Restart(Exception):
        pass

    def make_vg(cfg, lam):
        def obj(th):
            met = O.metrics_ext(cfg, O.scaled_pulse(th, s))
            o = -(factor * met[KEY[objective]])
            if objective == "rhor":
                o = o + C0 * O.W_CR * jnp.maximum(met["CR"] / ref["CR"] - 1.0, 0.0) ** 2
            return o + I.smoothness_reg(th, lam), met
        return jax.jit(jax.value_and_grad(obj, has_aux=True))

    def plan_stage(st, th):
        """Pick t_stop and n_t for the current design (as campaign_bounded.py, times * s)."""
        base = base_config(s, T0=st["T0"], n_gas=st["n_gas"], n_ice=st["n_ice"], dt_max=st.get("dt_max", 1e-12))
        n_cap = st.get("n_cap", 60000)
        pulse_end = float(O.scaled_pulse(jnp.asarray(th), s)[0][-1])
        probe = base.with_(t_stop=pulse_end + 1.5e-9 * s, n_t=n_cap)
        m = jax.jit(lambda t: O.metrics_ext(probe, O.scaled_pulse(t, s)))(jnp.asarray(th))
        t_stop = float(m["t_burn"]) + 0.45e-9 * s
        probe = base.with_(t_stop=t_stop, n_t=n_cap)
        m = jax.jit(lambda t: O.metrics_ext(probe, O.scaled_pulse(t, s)))(jnp.asarray(th))
        n_t = int(min(n_cap, max(8000, 2.5 * float(m["n_used"]))))
        return base.with_(t_stop=t_stop, n_t=n_t)

    for si, st in enumerate(stages, start=stage0):
        budget = st["maxfun"]
        while budget > 0:
            cfg = plan_stage(st, theta)
            vg = make_vg(cfg, st["lam"])
            print(f"[{time.time()-t_start:7.0f}s] stage {si+1}: t_stop {cfg.t_stop*1e9:.3f} ns, n_t {cfg.n_t}, "
                  f"budget {budget}", flush=True)
            state = dict(used=0)
            stage_best = dict(obj=np.inf, theta=None)

            def fun(th):
                nonlocal n_eval, best
                (o, met), g = vg(jnp.asarray(th))
                o, g = float(o), np.asarray(g, dtype=np.float64)
                met = {k: float(v) for k, v in met.items()}
                sc = float(O.score(met, objective, ref))
                n_eval += 1
                state["used"] += 1
                rec = dict(epoch=n_eval, stage=si + 1, obj=o, score=sc, grad_norm=float(np.linalg.norm(g)),
                           t_stop=cfg.t_stop, n_t=cfg.n_t, wall=time.time() - t_start, **met)
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                ok = np.isfinite(o) and np.all(np.isfinite(g)) and met["t_end"] >= cfg.t_stop * (1 - 1e-9)
                if ok and sc > best["score"]:
                    best = dict(score=sc, theta=np.array(th), epoch=n_eval, stage=si + 1)
                    np.savez(theta_path, best_theta=best["theta"], best_score=sc, best_epoch=n_eval,
                             objective=objective, scale=scale, s=s, t_stop=cfg.t_stop, T0=cfg.T0,
                             n_gas=cfg.n_gas, n_ice=cfg.n_ice, **{"m_" + k: v for k, v in met.items()})
                if ok and o < stage_best["obj"]:
                    stage_best.update(obj=o, theta=np.array(th))
                if not ok:          # diverged or ran out of steps: steer the line search away
                    return 1.0, np.zeros_like(g)
                if max_evals and n_eval >= max_evals:
                    raise StopIteration
                if met["t_burn"] > cfg.t_stop - 0.2e-9 * s and state["used"] > 5:
                    raise Restart
                return o, g

            try:
                stale = 0
                while state["used"] < budget - 2 and stale < 2:
                    used0, sc0 = state["used"], best["score"]
                    res = minimize(fun, theta, jac=True, method="L-BFGS-B", bounds=[(-5, 5)] * N_THETA,
                                   options=dict(maxfun=budget - used0, maxiter=budget - used0, maxcor=20))
                    theta = np.array(stage_best["theta"]) if stage_best.get("theta") is not None else np.array(res.x)
                    print(f"   L-BFGS-B: {res.message} after {state['used'] - used0} evals, "
                          f"best score {best['score']:.4f}", flush=True)
                    stale = stale + 1 if best["score"] < sc0 * 1.002 else 0
                budget = 0
            except Restart:
                theta = np.array(best["theta"]) if best.get("stage") == si + 1 else theta
                budget -= state["used"]
                print(f"   restart stage (burn approaching t_stop) after {state['used']} evals", flush=True)
            except StopIteration:
                print("evaluation cap reached", flush=True)
                return
        np.savez(theta_path.replace("_theta", f"_stage{si+1}"), theta=theta)
    print(f"done: {n_eval} evaluations, best score {best['score']:.4f} at epoch {best.get('epoch')}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reference")
    r = sub.add_parser("run")
    r.add_argument("objective", choices=O.OBJECTIVES)
    r.add_argument("scale", choices=list(SCALES))
    r.add_argument("--init", default="ramp", choices=["ramp", "flat"])
    r.add_argument("--max_evals", type=int, default=None)
    r.add_argument("--refine", type=int, default=0, help="continue from stage 4 with this many times the zones")
    r.add_argument("--refine_evals", type=int, default=200)
    a = ap.parse_args()
    reference() if a.cmd == "reference" else run(a.objective, a.scale, a.init, a.max_evals, a.refine, a.refine_evals)
