"""Diagnostic wrapper around campaign_bounded.py: the same optimiser and schedule, run on
the model settings that reproduce the paper's Fig. 5 (scripts/gap_diagnosis.py):
  * conductivities with the factor EV (physics.py carries it since the units fix; before that
    this wrapper applied it at run time);
  * ion flux limiter off, electron flux limiter 0.06;
  * equal-mass zoning and a 5e-4 g/cc gas fill, as read from Fig. 5;
  * nothing frozen in the adjoint (the exact derivative of the discrete scheme).
Since the units fix these overrides equal the library defaults, so the wrapper now runs the same
model as campaign_bounded.py itself. All arguments are passed through to campaign_bounded.py
(INDEX is required there; with --target it only names the output file). --outdir is required
here, so these runs do not land in the campaign directory results/campaign_v3.

Usage (from the project directory):
  python scripts/gap_campaign.py INDEX --outdir results/gap_diag/campaign_kfix
  python scripts/gap_campaign.py 0 --target 400 9.02 --outdir results/gap_diag/campaign_kfix_fig5
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import diffimplode.implosion as I

_Config = I.Config
OVERRIDES = dict(flux_lim_i=1e6, zoning="equal", rho_gas=5e-4, freeze=())
I.Config = lambda **kw: _Config(**{**OVERRIDES, **kw})

if not any(h in sys.argv for h in ("-h", "--help")) and "--outdir" not in sys.argv:
    sys.exit("gap_campaign.py: give --outdir (e.g. --outdir results/gap_diag/campaign_kfix), so the run "
             "does not land in results/campaign_v3\n" + __doc__.split("Usage")[1])
sys.argv = [os.path.join(os.path.dirname(__file__), "campaign_bounded.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
