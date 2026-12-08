### full (25.0 kJ, 25.0 TW peak)

| design optimised for | χ | yield | peak ρR (mg/cm²) | fuel energy (J) | % of laser energy | CR | shell speed (km/s) |
|---|---|---|---|---|---|---|---|
| χ | 0.580 | 2.35e+15 | 271 | 147.6 | 0.59 | 49.4 | 648 |
| χ (flat start) | 0.580 | 2.42e+15 | 267 | 148.7 | 0.59 | 49.2 | 654 |
| fuel energy | 0.229 | 8.42e+14 | 107 | 165.8 | 0.66 | 33.7 | 649 |
| fuel energy (flat start) | 0.230 | 8.43e+14 | 107 | 165.8 | 0.66 | 33.7 | 648 |
| areal density | 0.148 | 2.81e+13 | 417 | 50.9 | 0.20 | 50.8 | 332 |
| areal density (flat start) | 0.151 | 3.06e+13 | 414 | 52.2 | 0.21 | 50.8 | 339 |

Pulse. Times are measured back from the burn-weighted time.

| design optimised for | 1% of the energy delivered (ns before) | 50% (ns before) | energy before the burn-weighted time (%) | energy before the end of the simulation (%) | power 2.00 ns before (TW) | pulse length (ns) | τ_E |
|---|---|---|---|---|---|---|---|
| χ | 0.78 | 0.25 | 74 | 98 | 0.0027 | 12.93 | 0.229 |
| χ (flat start) | 0.77 | 0.25 | 74 | 99 | 0.0024 | 10.09 | 0.280 |
| fuel energy | 0.75 | 0.38 | 66 | 73 | pulse not started | 3.69 | 0.325 |
| fuel energy (flat start) | 0.75 | 0.31 | 68 | 79 | pulse not started | 3.35 | 0.331 |
| areal density | 1.24 | 0.30 | 70 | 89 | 0.0649 | 15.67 | 0.315 |
| areal density (flat start) | 1.19 | 0.29 | 72 | 93 | 0.0557 | 14.38 | 0.317 |

Loss L(A|B), in %: rows A (the objective scored), columns B (the objective the design was optimised for).

| scored on \ optimised for | χ | fuel energy | areal density |
|---|---|---|---|
| χ | 0.0 | 60.5 | 74.6 |
| fuel energy | 10.9 | 0.0 | 69.3 |
| areal density | 33.2 | 73.7 | 0.0 |

### tenth (2.5 kJ, 5.4 TW peak)

| design optimised for | χ | yield | peak ρR (mg/cm²) | fuel energy (J) | % of laser energy | CR | shell speed (km/s) |
|---|---|---|---|---|---|---|---|
| χ | 0.294 | 1.31e+14 | 125 | 13.8 | 0.55 | 53.2 | 666 |
| fuel energy | 0.161 | 6.08e+13 | 71 | 14.6 | 0.58 | 40.6 | 650 |
| areal density | 0.049 | 3.78e+11 | 206 | 3.5 | 0.14 | 55.6 | 282 |

Pulse. Times are measured back from the burn-weighted time.

| design optimised for | 1% of the energy delivered (ns before) | 50% (ns before) | energy before the burn-weighted time (%) | energy before the end of the simulation (%) | power 0.93 ns before (TW) | pulse length (ns) | τ_E |
|---|---|---|---|---|---|---|---|
| χ | 0.35 | 0.12 | 75 | 99 | 0.0005 | 4.54 | 0.238 |
| fuel energy | 0.35 | 0.15 | 68 | 81 | pulse not started | 2.04 | 0.282 |
| areal density | 0.60 | 0.17 | 77 | 85 | 0.0149 | 9.56 | 0.342 |

Loss L(A|B), in %: rows A (the objective scored), columns B (the objective the design was optimised for).

| scored on \ optimised for | χ | fuel energy | areal density |
|---|---|---|---|
| χ | 0.0 | 45.4 | 83.2 |
| fuel energy | 5.7 | 0.0 | 75.7 |
| areal density | 37.8 | 64.8 | 0.0 |

### Checks

- G1: χ of the χ run at full scale 0.5803, existing campaign run 0.5803 (+0.00%).
- G2: spread between the two χ runs at full scale (ramp and flat start): chi 0.05%, Y 2.93%, E_gas 0.74%, rhoR_max 1.58%, CR 0.24%, v_imp 0.81%, length_ns 21.96%, tau_E 22.30%, E_burn_frac 0.26%, E_stop_frac 1.07%, lead_1 1.46%, lead_50 1.34%, score_chi 0.05%, score_egas 0.74%, score_rhor 1.58%.
- Spread between the two fuel energy runs at full scale (ramp and flat start): chi 0.17%, Y 0.20%, E_gas 0.02%, rhoR_max 0.22%, CR 0.07%, v_imp 0.03%, length_ns 9.22%, tau_E 1.86%, E_burn_frac 2.68%, E_stop_frac 8.75%, lead_1 0.43%, lead_50 17.81%, score_chi 0.17%, score_egas 0.02%, score_rhor 0.22%.
- Spread between the two areal density runs at full scale (ramp and flat start): chi 1.96%, Y 9.26%, E_gas 2.59%, rhoR_max 0.64%, CR 0.05%, v_imp 2.08%, length_ns 8.22%, tau_E 0.38%, E_burn_frac 2.30%, E_stop_frac 4.37%, lead_1 4.11%, lead_50 5.35%, score_chi 1.96%, score_egas 2.59%, score_rhor 0.56%.
- G3: largest change of E_gas, ρR_max or CR when t_stop is extended: 0.000%.
