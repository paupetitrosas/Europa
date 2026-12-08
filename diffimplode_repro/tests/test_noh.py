"""Known-answer test of the hydro step in slab, cylindrical and spherical geometry: Noh's
converging-shock problem (diffimplode/noh.py; full gate and controls: scripts/noh_check.py).
Measured with the default viscosity: L1 0.170 -> 0.086 (cylinder), 0.377 -> 0.205 (sphere)
from N = 200 to 400, i.e. first-order convergence; the slab meets the 2% / 1% bar at N = 400."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest

import diffimplode.noh as N


def test_slab_meets_bar():
    s = N.run(geom=1, n_zones=400, q_homologous=False)
    assert N.meets_bar(s)
    assert s["plateau"] == pytest.approx(1.0, abs=0.005)


@pytest.mark.parametrize("geom, L1_400", [(2, 0.0862), (3, 0.2050)])
def test_converging_geometry_first_order(geom, L1_400):
    a, b = N.run(geom=geom, n_zones=200), N.run(geom=geom, n_zones=400)
    assert a["finished"] and b["finished"]
    assert b["L1"] == pytest.approx(L1_400, rel=0.05)
    assert 0.45 < b["L1"] / a["L1"] < 0.60                   # error halves when N doubles
    assert abs(b["r_shock_rel"]) < abs(a["r_shock_rel"]) < 0.06
    # negative control: the same run scored against the other geometry's exact solution fails
    wrong = {**b, **N.score(b, 5 - geom)}
    assert not N.meets_bar(wrong) and wrong["L1"] > 0.5
