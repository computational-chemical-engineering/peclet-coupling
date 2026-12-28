"""How many ranks a coupling run has, and what each driver does with more than one.

  * ResolvedCfdDem is a one-rank driver: with a flow or dem distributed over ranks every rank would
    couple only the particles it holds, so the constructor raises RuntimeError and names CfdDem, the
    parallel driver. A simulation of its own on every rank is allowed.
  * A run started on several ranks whose mpi4py cannot be imported, or belongs to another MPI and
    reports one rank, is not a one-rank run: the drivers raise instead of coupling each rank for
    itself.

Run:  python -m pytest -q tests/test_mpi_rank_detection.py      (one rank)
      mpirun -np 2 python tests/test_mpi_rank_detection.py
"""
import os
import sys
import types
import warnings

import numpy as np
import peclet.dem
import peclet.flow
from peclet.coupling import CfdDem, ResolvedCfdDem, _checks

try:
    from mpi4py import MPI
except ImportError:  # one rank without mpi4py: the pytest entry still covers np = 1
    MPI = None

N = 16
LAUNCHER = "OMPI_COMM_WORLD_SIZE"  # one of the variables a launcher sets for every rank


def _size():
    return MPI.COMM_WORLD.Get_size() if MPI is not None else 1


def _bed(init_mpi):
    if init_mpi:
        _, cells = peclet.flow.mpi_block(N, N, N)
        s = peclet.flow.Solver(*(int(c) for c in cells))
        s.init_mpi(N, N, N)
    else:
        s = peclet.flow.Solver(N, N, N)
    s.set_rho(1.0)
    s.set_mu(1.0)
    s.set_dt(0.1)
    d = peclet.dem.Simulation(1)
    d.initialize_shape("sphere", radius=2.0)
    d.set_domain(extent=(N, N, N), periodic=(True, True, True))
    d.set_positions(np.array([[8, 8, 8]], dtype=np.float32))
    return s, d


def _build(driver, init_mpi):
    s, d = _bed(init_mpi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # CfdDem's coarse-cell volume-average warning
        more = {} if driver is ResolvedCfdDem else {"porous": False, "move_particles": False}
        return driver(s, d, radius=2.0, mu=1.0, rho=1.0, fluid_dt=0.1, **more)


def _refusal(driver, init_mpi):
    try:
        _build(driver, init_mpi)
    except RuntimeError as exc:
        return str(exc)
    return None


def test_resolved_refuses_a_distributed_solver():
    if _size() == 1:
        c = _build(ResolvedCfdDem, init_mpi=False)
        c.step()
        assert np.isfinite(c.last_force).all()
        return
    flow_block, dem_block = _bed(init_mpi=True), _bed(init_mpi=False)
    dem_block[1].init_mpi((0.0,) * 3, (float(N),) * 3, (N,) * 3, (True,) * 3)
    for name, (s, d) in (("flow", flow_block), ("dem", dem_block)):
        try:
            ResolvedCfdDem(s, d, radius=2.0, mu=1.0, rho=1.0, fluid_dt=0.1)
        except RuntimeError as exc:
            message = str(exc)
        else:
            raise AssertionError(f"ResolvedCfdDem was built with a distributed {name}")
        assert "ResolvedCfdDem" in message and "one rank" in message and " CfdDem" in message, message
        assert name in message, message


def _sedimentation(k):
    """Five resolved steps of a sphere that sinks with the weight number `k`."""
    s, d = _bed(init_mpi=False)
    d.set_solver_iterations(10, 8)
    d.set_inv_mass(np.array([1.0 / (2.0 * 4.0 / 3.0 * np.pi * 8.0)], np.float32))
    c = ResolvedCfdDem(s, d, radius=2.0, mu=1.0, rho=1.0, rho_p=2.0, fluid_dt=0.1,
                       gravity=(0.0, 0.0, -0.01 * (k + 1)))
    for _ in range(5):
        c.step()
    return np.concatenate([np.ravel(a) for a in (d.get_positions(), d.get_velocities(),
                                                 c.last_force, c.last_torque)])


def test_resolved_runs_of_its_own_on_every_rank():
    """One simulation per rank, a parameter study for example: nothing is distributed, and each gives
    what it gives while the other ranks wait."""
    rank = MPI.COMM_WORLD.Get_rank() if MPI is not None else 0
    together = _sedimentation(rank)
    assert together[5] < 0.0, "the sphere sinks"
    for turn in range(_size()):
        if turn == rank:
            alone = _sedimentation(rank)
        if MPI is not None:
            MPI.COMM_WORLD.Barrier()
    assert np.allclose(together, alone, rtol=1e-6, atol=1e-9), np.abs(together - alone).max()
    print(f"[rank {rank}] z velocity {together[5]:.9e}, force {together[8]:.9e}", flush=True)


def test_unusable_mpi4py_is_not_one_rank():
    if not getattr(peclet.flow, "has_mpi", False):
        return  # a flow without MPI cannot be distributed: one rank whatever the launcher
    one_rank = _size() == 1
    keep_module, keep_size = sys.modules.get("mpi4py"), os.environ.get(LAUNCHER)
    sys.modules["mpi4py"] = None  # import mpi4py -> ImportError
    try:
        os.environ[LAUNCHER] = "2"
        message = _refusal(CfdDem, init_mpi=False)
        assert message is not None, "CfdDem: 2 ranks without mpi4py taken for one"
        assert "CfdDem" in message and "mpi4py" in message, message
        assert _refusal(ResolvedCfdDem, init_mpi=False) is None, "it distributes nothing"
        if one_rank:  # which does not need mpi4py
            os.environ[LAUNCHER] = "1"
            for driver in (CfdDem, ResolvedCfdDem):
                assert _refusal(driver, init_mpi=False) is None
    finally:
        if keep_module is None:
            del sys.modules["mpi4py"]
        else:
            sys.modules["mpi4py"] = keep_module
        if keep_size is None:
            del os.environ[LAUNCHER]
        else:
            os.environ[LAUNCHER] = keep_size


def _with_mpi4py_of(size, launched, build):
    """`build()` where mpi4py reports `size` ranks and a launcher announced `launched`."""
    fake = types.ModuleType("mpi4py")
    fake.MPI = types.SimpleNamespace(COMM_WORLD=types.SimpleNamespace(Get_size=lambda: size))
    keep_module, keep_size = sys.modules.get("mpi4py"), os.environ.get(LAUNCHER)
    sys.modules["mpi4py"], os.environ[LAUNCHER] = fake, str(launched)
    try:
        return build()
    finally:
        if keep_module is None:
            del sys.modules["mpi4py"]
        else:
            sys.modules["mpi4py"] = keep_module
        if keep_size is None:
            del os.environ[LAUNCHER]
        else:
            os.environ[LAUNCHER] = keep_size


def test_mpi4py_of_another_mpi_is_not_one_rank():
    """An mpi4py built for another MPI than the launcher's reports one rank on each of four."""
    if not getattr(peclet.flow, "has_mpi", False):
        return

    def count(global_cells):
        flow = types.SimpleNamespace(cells=(8, 16, 16), global_cells=global_cells)
        try:
            return _checks.num_ranks("CfdDem", flow)
        except RuntimeError as exc:
            return str(exc)

    for launched, cells in ((4, (16, 16, 16)), (4, (8, 16, 16)), (1, (16, 16, 16))):
        message = _with_mpi4py_of(1, launched, lambda: count(cells))
        assert isinstance(message, str), f"{launched} ranks, a block of {cells}: counted {message}"
        assert "CfdDem" in message and "another MPI" in message, message
    assert _with_mpi4py_of(1, 1, lambda: count((8, 16, 16))) == 1
    assert _with_mpi4py_of(4, 4, lambda: count((16, 16, 16))) == 4


if __name__ == "__main__":
    if MPI is None or not getattr(peclet.flow, "has_mpi", False):
        print("SKIP: needs mpi4py and a peclet.flow built with MPI")
        sys.exit(77)
    test_resolved_refuses_a_distributed_solver()
    test_resolved_runs_of_its_own_on_every_rank()
    test_unusable_mpi4py_is_not_one_rank()
    test_mpi4py_of_another_mpi_is_not_one_rank()
    print(f"[rank {MPI.COMM_WORLD.Get_rank()} of {_size()}] rank detection OK", flush=True)
