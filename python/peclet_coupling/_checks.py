"""Input validation of the peclet.coupling drivers (driver.py, resolved.py).

The drivers converted their arguments with float()/int()/bool() and handed them on unchecked: a zero
or negative time step, viscosity or radius, a non-integer sub-step count, a NaN gravity or a string
flag (bool("no") is True) were accepted, and a particle array of the wrong shape reached the
compiled kernels. These checks refuse such input at the top of the public constructor or method,
before anything is converted or communicated, so a valid value takes exactly the path it took
before. The message names the class (or method), the parameter, the admissible range with its
dimension (in the caller's consistent unit system, the one `flow` uses) and the offending value:

    "<Class>: <param> must be <rule> (<dimension>), got <value>"

ValueError for an inadmissible value, TypeError for a value of the wrong kind.
"""
import functools
import inspect
import math
import numbers
import os

import numpy as np

# The drag laws CfdDem accepts: the lower-case names of the package's DRAG_* constants.
DRAG_LAWS = ("stokes", "schiller_naumann", "ergun", "di_felice", "wen_yu", "gidaspow", "beetstra",
             "tang")


def _real(who, name, value, dim):
    """A real number (numbers.Real, bool excluded) as float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{who}: {name} must be a real number ({dim}), got {value!r}")
    return float(value)


def positive(who, name, value, dim):
    """Finite and > 0 (a time step, a viscosity, a density, a radius)."""
    v = _real(who, name, value, dim)
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{who}: {name} must be finite and > 0 ({dim}), got {value!r}")


def nonneg(who, name, value, dim):
    """Finite and >= 0 (0 is documented as off, or as a degenerate but valid value)."""
    v = _real(who, name, value, dim)
    if not (math.isfinite(v) and v >= 0.0):
        raise ValueError(f"{who}: {name} must be finite and >= 0 ({dim}), got {value!r}")


def fraction(who, name, value):
    """Strictly between 0 and 1 (a void-fraction floor: 0 would void the division guard)."""
    v = _real(who, name, value, "dimensionless")
    if not (0.0 < v < 1.0):
        raise ValueError(f"{who}: {name} must be in (0, 1) (dimensionless), got {value!r}")


def count(who, name, value, lo):
    """An integer >= lo (int or numpy integer; not a float, not a bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{who}: {name} must be an integer >= {lo}, got {value!r}")
    if value < lo:
        raise ValueError(f"{who}: {name} must be an integer >= {lo}, got {value!r}")


def flag(who, name, value):
    """A bool (Python or numpy), or the integers 0 and 1: bool("no") is True, so a string is refused."""
    if isinstance(value, (bool, np.bool_)):
        return
    if isinstance(value, numbers.Integral) and value in (0, 1):
        return
    raise TypeError(f"{who}: {name} must be a bool, got {value!r}")


def finite3(who, name, value, dim):
    """Three finite reals (a vector such as gravity)."""
    try:
        n = len(value)
    except TypeError:
        n = None
    if n != 3 or isinstance(value, str):
        raise TypeError(f"{who}: {name} must be 3 real numbers ({dim}), got {value!r}")
    for i, c in enumerate(value):
        v = _real(who, f"{name}[{i}]", c, dim)
        if not math.isfinite(v):
            raise ValueError(f"{who}: {name}[{i}] must be finite ({dim}), got {c!r}")


def periodic3(who, value):
    """A 3-sequence of bools (bx, by, bz)."""
    if isinstance(value, (bool, str)) or not hasattr(value, "__len__") or len(value) != 3:
        raise TypeError(f"{who}: periodic must be a 3-sequence of bools (bx, by, bz), got {value!r}")
    for i, p in enumerate(value):
        flag(who, f"periodic[{i}]", p)


def choice(who, name, value, options):
    """One of `options`."""
    if value not in options:
        raise ValueError(f"{who}: {name} must be one of {', '.join(options)}, got {value!r}")


def solver(who, flow):
    """A peclet.flow solver (duck-typed on what the drivers call first)."""
    if not all(hasattr(flow, a) for a in ("set_dt", "spacing", "step")):
        raise TypeError(f"{who}: flow must be a peclet.flow.Solver, got {type(flow).__name__}")


def velocity_on_faces(who, flow):
    """Whether this solver keeps each velocity component on its own cell face (Solver) or all three in the
    cell center (SolverColocated). The solver's class says it; any other object raises TypeError."""
    import peclet.flow
    if isinstance(flow, peclet.flow.SolverColocated):
        return False
    if isinstance(flow, peclet.flow.Solver):
        return True
    raise TypeError(f"{who}: flow must be a peclet.flow.Solver or SolverColocated, which say where their "
                    f"velocities are, got {type(flow).__name__}")


def porous_geometry(who, flow, ranks):
    """The volume-averaged gas needs flow's cut-cell pressure operator. Whether flow lacks it: the caller then
    installs a geometry of fluid alone. That would erase a body of flow without cut cells, so such a body raises,
    on every rank (`ranks` of them), also where another one's block holds it."""
    if flow.has_cutcell_pressure():
        return False
    body = bool((np.asarray(flow.get_field("sdf")) < 0.0).any())
    if ranks > 1:
        from mpi4py import MPI
        body = MPI.COMM_WORLD.allreduce(body, op=MPI.LOR)
    if body:
        raise ValueError(
            f"{who}: porous=True needs flow's cut-cell pressure operator, and flow holds an immersed body "
            "without it (set_solid(phi) builds none unless asked). Set the body with set_solid(phi, True), "
            "or set_solid_from_scene(True), before the driver; or pass porous=False.")
    return True


def simulation(who, dem):
    """A peclet.dem.Simulation (duck-typed on what the drivers call first)."""
    if not all(hasattr(dem, a) for a in ("num_particles", "set_dt", "get_positions")):
        raise TypeError(f"{who}: dem must be a peclet.dem.Simulation, got {type(dem).__name__}")


# The number of ranks a launcher started, as it tells every rank: Open MPI, MPICH / Intel MPI, srun.
# The first one set counts: an mpirun inside an srun step is the one that started this process.
_LAUNCHER_SIZE = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_STEP_NUM_TASKS")


def _launched_ranks():
    sizes = (os.environ.get(name, "") for name in _LAUNCHER_SIZE)
    return next((int(v) for v in sizes if v.isdigit()), 1)


def is_decomposed(flow):
    """Whether this rank's flow solver holds a block of the grid and not the whole of it."""
    return tuple(flow.cells) != tuple(flow.global_cells)


def num_ranks(who, flow):
    """The number of ranks of this run, from mpi4py; 1 with a peclet.flow built without MPI.

    An mpi4py that cannot be imported, or that reports one rank, counts as one rank only when nothing
    contradicts it: a launcher that started several ranks, or a flow solver that is already
    decomposed, raises RuntimeError instead of letting every rank couple its own particles alone.
    """
    import peclet.flow
    if not getattr(peclet.flow, "has_mpi", False):
        return 1
    cause = None
    try:
        from mpi4py import MPI
        size = MPI.COMM_WORLD.Get_size()
        problem = "reports one rank: it was built for another MPI than the one that started this run"
    except Exception as exc:  # not installed, or its MPI library does not load
        size, cause, problem = 1, exc, f"cannot be imported ({exc})"
    if size == 1 and (_launched_ranks() > 1 or is_decomposed(flow)):
        raise RuntimeError(
            f"{who}: this run has more than one rank, but mpi4py, which the coupling needs to run on "
            f"them, {problem}. Install an mpi4py built for this MPI, or start one rank.") from cause
    return size


def undistributed(who, flow, dem):
    """Neither solver holds a part of a distributed simulation: for a driver without a parallel form."""
    part = "flow holds a block of the grid" if is_decomposed(flow) else None
    try:
        dem.relax(0)  # moves nothing; a dem distributed over several ranks refuses its one-rank calls
    except RuntimeError:
        part = "dem holds a part of the particles (init_mpi)"
    if part:
        raise RuntimeError(
            f"{who}: this driver runs on one rank only, and on this one {part}: it would couple the "
            "particles of this rank and none of the others. Give each rank a simulation of its own, "
            "or use the unresolved driver CfdDem, which is parallel.")


def velocity_solve(who, dem):
    """dem solves for velocities when gravity acts in it. Checked at every step, because both are
    settings of dem that may come after the driver; a dem that does not tell its iteration counts
    (before `solver_iterations`) is not checked."""
    counts = getattr(dem, "solver_iterations", None)
    if counts is not None and counts[1] == 0 and any(dem.gravity):
        raise RuntimeError(
            f"{who}: dem carries gravity but its velocity solve is off (0 velocity iterations, its "
            "default): the velocity of grains that rest on others then grows as g t, and the fluid "
            "sees grains that fall. Call dem.set_solver_iterations(pos, vel) with vel > 0, for "
            "example (10, 8).")


def radius(who, value, n):
    """A scalar finite and > 0, or an (n,) array of such values (one per particle)."""
    if np.isscalar(value):
        positive(who, "radius", value, "length units")
        return
    a = np.asarray(value)
    if a.ndim != 1 or a.shape[0] != n or not np.issubdtype(a.dtype, np.number):
        raise ValueError(f"{who}: radius must be a scalar or an ({n},) array of radii "
                         f"(dem.num_particles = {n}), got shape {a.shape}")
    bad = ~(np.isfinite(a) & (a > 0))
    if bad.any():
        i = int(np.argmax(bad))
        raise ValueError(f"{who}: radius[{i}] must be finite and > 0 (length units), got {float(a[i])!r}")


def rows3(who, name, a, n=None, empty_ok=False):
    """An (n, 3) particle array; `n` None accepts any row count, `empty_ok` also (0, 3) (a rank that
    owns no particles: documented as valid for update_void_fraction)."""
    shape = getattr(a, "shape", None)
    ok = shape is not None and len(shape) == 2 and shape[1] == 3
    if ok and n is not None:
        ok = shape[0] == n or (empty_ok and shape[0] == 0)
    if not ok:
        want = "(N, 3)" if n is None else f"({n}, 3)"
        raise ValueError(f"{who}: {name} must be an {want} array, got shape {shape}")


def finite_rows(who, name, a, xp):
    """Every entry of a particle array finite (xp: numpy, or cupy on a device build)."""
    ok = xp.isfinite(a)
    if not bool(ok.all()):
        host = ok.get() if hasattr(ok, "get") else ok  # cupy -> numpy, on failure only
        i, j = (int(k) for k in np.argwhere(~host)[0])
        raise ValueError(f"{who}: {name}[{i}, {j}] must be finite (internal units), got {float(a[i, j])!r}")


def arguments(check):
    """Decorator for a constructor: run `check` on its arguments by name (defaults applied, `self`
    included) before the body runs. The signature is the wrapped function's (functools.wraps), and a
    call that does not bind is passed through so Python raises its own TypeError for it."""
    def wrap(f):
        sig = inspect.signature(f)

        @functools.wraps(f)
        def checked(*args, **kwargs):
            try:
                bound = sig.bind(*args, **kwargs)
            except TypeError:
                return f(*args, **kwargs)
            bound.apply_defaults()
            check(bound.arguments)
            return f(*args, **kwargs)
        return checked
    return wrap


# --- the constructors' argument sets -------------------------------------------------------------

def cfd_dem(a):
    """CfdDem.__init__'s arguments, by name."""
    who = "CfdDem"
    solver(who, a["flow"])
    simulation(who, a["dem"])
    positive(who, "fluid_dt", a["fluid_dt"], "time units")
    positive(who, "mu", a["mu"], "dynamic viscosity units, mass/(length*time)")
    positive(who, "rho", a["rho"], "density units, mass/length^3")
    radius(who, a["radius"], a["dem"].num_particles)
    choice(who, "drag", a["drag"], DRAG_LAWS)
    count(who, "dem_substeps", a["dem_substeps"], 1)
    fraction(who, "eps_min", a["eps_min"])
    nonneg(who, "smooth_length", a["smooth_length"], "length units; 0 disables the filter")
    periodic3(who, a["periodic"])
    for name in ("move_particles", "implicit_drag", "porous", "advection"):
        flag(who, name, a[name])
    finite3(who, "gravity", a["gravity"], "length/time^2 units")


def resolved_cfd_dem(a):
    """ResolvedCfdDem.__init__'s arguments, by name. periodic and force_method keep the driver's own
    checks (a mixed triple is a ValueError there)."""
    who = "ResolvedCfdDem"
    solver(who, a["flow"])
    simulation(who, a["dem"])
    positive(who, "radius", a["radius"], "length units")
    nonneg(who, "mu", a["mu"], "dynamic viscosity units, mass/(length*time)")
    positive(who, "rho", a["rho"], "density units, mass/length^3")
    positive(who, "fluid_dt", a["fluid_dt"], "time units")
    count(who, "dem_substeps", a["dem_substeps"], 1)
    finite3(who, "gravity", a["gravity"], "length/time^2 units")
    if a["rho_p"] is not None:
        positive(who, "rho_p", a["rho_p"], "density units, mass/length^3")
    for name in ("move_particles", "buoyancy", "apply_torque"):
        flag(who, name, a[name])
