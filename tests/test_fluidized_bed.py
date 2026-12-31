"""The bed of examples/fluidized_bed.py is a fluidized bed: a slow test, 2 to 3 minutes.

The drag is the pressure drop times the area of the open cells, within 0.3 %, in means over the run after its
start. This limit sees where the drag reads the gas velocity: the ratio is 0.999 with the mean of the two faces
of a cell, 1.008 with the lower face alone and 0.988 with the upper one. The area is that of whole cells, because
flow charges the drag to every cell whose center lies in the vessel: 16 cells here, where the circle has 19.6. In
a vessel 10 cells wide it is 80 against 78.5, a factor 1.0186, and with pi R^2 the drag there seems to exceed the
pressure drop by 0.012 of the weight.

Three more limits, wide on purpose:
- the drag is 0.6 to 1.02 of the weight: the gas carries the bed. With the numbers that the example had
  before (U = 1500 U_mf) it was 660 weights in the second step;
- floor and walls carry between -0.02 and 0.4 of it: the lid does not hold the bed down;
- drag and load together are the weight within 5 %. This holds by construction up to the change of the
  grains' momentum, from which the load is computed (dem does not hand out its wall forces): it only says
  that the run is long enough for a mean. The bed goes up and down as a whole, with 0.05 m/s r.m.s.: in
  two runs of 3 s, windows of 0.4 s miss the weight by 1.9 % r.m.s., 4.0 % at most.
The gas has no buoyancy worth counting (rho_g / rho_p = 5e-4).
"""
import importlib.util
import pathlib

import pytest


def load_example():
    path = pathlib.Path(__file__).resolve().parent.parent / "examples" / "fluidized_bed.py"
    spec = importlib.util.spec_from_file_location("fluidized_bed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_gas_carries_the_bed():
    example = load_example()
    # the example's bed over 0.4 s after the start, with twice its fluid and four times its dem time step
    P = type("Params", (example.Params,), {"fluid_dt": 1.0e-3, "dem_substeps": 5, "steps": 475, "skip": 75})
    assert 1.5 < P.U_in / example.minimum_fluidization_velocity(P) < 2.5
    r = example.run(P())
    assert abs(r["drag"] / r["pressure_drop"] - 1.0) < 0.003, r
    assert abs(r["drag"] + r["load"] - 1.0) < 0.05, r
    assert 0.6 < r["drag"] < 1.02, r
    assert -0.02 < r["load"] < 0.4, r
    assert 0.8 * P.n_bed < r["height"] < 2.0 * P.n_bed, r


def test_minimum_fluidization_velocity():
    """The Ergun pressure drop at that velocity is the weight of the bed per area and height."""
    example = load_example()
    P, eps = example.Params, 0.42
    U = example.minimum_fluidization_velocity(P, eps)
    s = 1.0 - eps
    drop = 150.0 * P.mu_g * s ** 2 * U / (eps ** 3 * P.dp ** 2) + 1.75 * P.rho_g * s * U ** 2 / (eps ** 3 * P.dp)
    assert drop == pytest.approx(s * (P.rho_p - P.rho_g) * P.g, rel=1e-9)


if __name__ == "__main__":
    test_minimum_fluidization_velocity()
    test_the_gas_carries_the_bed()
    print("FLUIDIZED BED: PASS")
