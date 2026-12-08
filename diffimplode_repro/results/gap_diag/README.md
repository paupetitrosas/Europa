# paper_fig5_digitised.npz

Curves of Fig. 5 of the paper, read from the vector PDF of that figure in the paper's arXiv
source. `scripts/gap_diagnosis.py` and `scripts/patch_retest.py` read this file.

How it was made: no script in this repository writes this file, and the extraction script is
not included. Neither the paper's
files nor the extraction code are distributed here.

Arrays (units in the names; radii in µm, density in g/cc, temperatures in keV, times in ns):

| array | points | panel of Fig. 5 |
|---|---|---|
| `r0` | 120 | initial node radii (zonal radii panel at t = 0) |
| `r_rho`, `rho` | 120 | density at bang time |
| `r_Te`, `Te`, `r_Ti`, `Ti` | 120 each | electron and ion temperature at bang time |
| `pulse_t_ns`, `pulse_P_TW` | 92 | laser power |
| `dYdt_1e16_per_ns_t`, `dYdt_1e16_per_ns` | 23 | yield rate |
| `P_100Gbar_t`, `P_100Gbar` | 26 | pressure |
| `rhoR_100mg_t`, `rhoR_100mg` | 32 | areal density |

Independent check: a separate extraction from the same arXiv PDF, written
without this file, gives

- 119 of the 120 initial radii (it does not find the innermost one, 109.7 µm);
  they agree with `r0[1:]` to 0.015 µm;
- the 120 points of the bang-time density profile; they agree with `r_rho` to 0.0011 µm and
  with `rho` to 8.2e-5 g/cc.

The temperature, pulse, yield-rate, pressure and areal-density arrays have not been checked
against an independent extraction.
