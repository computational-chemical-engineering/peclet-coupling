"""Both drivers refuse a dem that carries gravity without a velocity solve.

`set_solver_iterations(pos, vel)` has `vel` = 0 by default. dem then holds a resting grain through its
position solve while the grain's velocity grows as g t, and that velocity is what the drag of CfdDem
and the wall motion of ResolvedCfdDem read.

Run:  python -m pytest -q tests/test_velocity_iterations.py
"""
import types
import warnings

import numpy as np
import peclet.dem
import peclet.flow
import pytest
from peclet.coupling import CfdDem, ResolvedCfdDem, _checks

N = 16
needs_property = pytest.mark.skipif(not hasattr(peclet.dem.Simulation, "solver_iterations"),
                                    reason="this peclet.dem does not tell its iteration counts")


def _build(driver, gravity=-0.01, iterations=None, **more):
    s = peclet.flow.Solver(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(0.1)
    d = peclet.dem.Simulation(1)
    d.initialize_shape("sphere", radius=2.0)
    d.set_domain(extent=(N, N, N), periodic=(True, True, True))
    d.set_gravity((0.0, 0.0, gravity))
    if iterations is not None:
        d.set_solver_iterations(*iterations)
    d.set_positions(np.array([[8, 8, 8]], dtype=np.float32))
    if driver is CfdDem:
        more["porous"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # CfdDem's coarse-cell volume-average warning
        return driver(s, d, radius=2.0, mu=1.0, rho=1.0, fluid_dt=0.1, **more), d


@needs_property
@pytest.mark.parametrize("driver", [CfdDem, ResolvedCfdDem])
def test_gravity_without_a_velocity_solve_raises(driver):
    c, d = _build(driver)
    with pytest.raises(RuntimeError, match=driver.__name__ + r".*set_solver_iterations"):
        c.step()
    assert np.array_equal(d.get_positions(), [[8, 8, 8]]), "refused before anything moves"
    d.set_solver_iterations(10, 8)  # set after the driver was built: fine from here on
    c.step()


@needs_property
@pytest.mark.parametrize("driver", [CfdDem, ResolvedCfdDem])
@pytest.mark.parametrize("case", [dict(gravity=0.0), dict(iterations=(10, 1)),
                                  dict(move_particles=False)],
                         ids=["no_gravity", "velocity_solve", "fixed_particles"])
def test_other_runs_go_on(driver, case):
    c, _ = _build(driver, **case)
    c.step()


def test_a_dem_that_does_not_tell_is_not_checked():
    _checks.velocity_solve("CfdDem", types.SimpleNamespace(gravity=(0.0, 0.0, -9.81)))
