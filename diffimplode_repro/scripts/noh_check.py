"""Noh test of the implosion solver's artificial viscosity (gate in diffimplode/noh.py).

Runs both viscosity forms in cylindrical and spherical geometry at N = 100, 200, 400, the
slab positive control and the two negative controls, prints the gate table, and writes
results/noh/noh.json, results/noh/profiles.npz and results/noh/noh.png.

Usage: python scripts/noh_check.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

import diffimplode.noh as N

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "noh")
os.makedirs(OUT, exist_ok=True)
KEYS = ("L1", "plateau", "r_shock_rel", "wall", "Ti_min", "energy_drift", "n_used", "finished")
rows, prof = [], {}


def record(label, s, **extra):
    row = dict(label=label, geom=s["geom"], n_zones=s["n_zones"], q_homologous=s["q_homologous"],
               C2q=s["C2q"], **{k: (bool(s[k]) if k == "finished" else float(s[k])) for k in KEYS},
               meets_bar=N.meets_bar(s), **extra)
    rows.append(row)
    print(f"{label:34s} geom {row['geom']} N {row['n_zones']:4d}  L1 {row['L1']:.4f}  plateau {row['plateau']:.4f}  "
          f"r_shock {row['r_shock_rel']:+.4f}  wall {row['wall']:.3f}  Ti_min {row['Ti_min']:.2e} eV  "
          f"dE/E {row['energy_drift']:+.1e}  steps {row['n_used']:.0f}  bar {'PASS' if row['meets_bar'] else 'FAIL'}",
          flush=True)
    return row


for geom in (2, 3):
    for hom in (True, False):
        for n in (100, 200, 400):
            s = N.run(geom=geom, n_zones=n, q_homologous=hom)
            name = f"{'homologous' if hom else 'plain'}"
            record(name, s)
            prof[f"g{geom}_{name}_{n}_rc"], prof[f"g{geom}_{name}_{n}_rho"] = s["rc"], s["rho"]
            prof[f"g{geom}_{name}_{n}_Ti"] = s["Ti"]
            if geom == 3 and n == 400 and hom:
                sph = s

print("controls")
s = N.run(geom=1, n_zones=400, q_homologous=False)
record("positive: slab, plain", s, control="positive")
prof["g1_plain_400_rc"], prof["g1_plain_400_rho"] = s["rc"], s["rho"]
wrong = {**sph, **N.score(sph, 2)}
record("negative: sphere vs cyl. exact", wrong, control="negative")
s = N.run(geom=3, n_zones=400, q_homologous=False, C2q=0.0)
record("negative: sphere, C2q = 0", s, control="negative")

# verdict, by the rule in diffimplode/noh.py
verdict = {}
for hom, name in ((True, "homologous"), (False, "plain")):
    r = [x for x in rows if "control" not in x and x["q_homologous"] == hom]
    bar = all(x["meets_bar"] for x in r if x["n_zones"] == 400)
    conv = all(a["L1"] > b["L1"] > c["L1"] for a, b, c in
               [[x for x in r if x["geom"] == g] for g in (2, 3)])
    verdict[name] = dict(bar_at_400=bar, L1_converges=conv, acceptable=bar and conv)
wins = {g: sum(a["L1"] < b["L1"] for a, b in zip(
    [x for x in rows if "control" not in x and x["geom"] == g and x["q_homologous"]],
    [x for x in rows if "control" not in x and x["geom"] == g and not x["q_homologous"]])) for g in (2, 3)}
verdict["homologous_L1_wins_of_3"] = wins
verdict["preferred"] = ("homologous" if all(w >= 2 for w in wins.values()) else
                        "plain" if all(w <= 1 for w in wins.values()) else "mixed")
ctrl = {x["label"]: x["meets_bar"] for x in rows if "control" in x}
verdict["controls_ok"] = bool(ctrl["positive: slab, plain"] and not ctrl["negative: sphere vs cyl. exact"]
                              and not ctrl["negative: sphere, C2q = 0"])
print(json.dumps(verdict, indent=1))
json.dump(dict(rows=rows, verdict=verdict), open(os.path.join(OUT, "noh.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "profiles.npz"), **prof)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
t = 0.6 * N.R0 / N.U0
for ax, geom, title in zip(axes, (2, 3), ("Cylinder", "Sphere")):
    rr = np.linspace(1e-4, 0.4, 2000) * N.R0
    ax.plot(rr / N.R0, N.exact(rr, t, geom)[0] / N.RHO0, "k-", lw=1, label="exact")
    for name, col in (("homologous", "tab:blue"), ("plain", "tab:red")):
        for n, ls in ((100, ":"), (400, "-")):
            ax.plot(prof[f"g{geom}_{name}_{n}_rc"] / N.R0, prof[f"g{geom}_{name}_{n}_rho"] / N.RHO0,
                    ls=ls, color=col, lw=1, label=f"{name}, N = {n}")
    ax.set_xlim(0, 0.4); ax.set_xlabel("r / R0"); ax.set_ylabel("density / initial"); ax.set_title(title)
    ax.set_ylim(0, 1.4 * 4.0**geom)      # the homologous form's innermost zone is far off scale
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "noh.png"), dpi=180)
print("saved results/noh/noh.png")
