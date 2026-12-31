"""Gas and grains exchange the same momentum: the drag on the grains is what the gas loses.

flow keeps every velocity component on its own cell face and takes there the mean of the drag coefficient of
the two cells. So the drag must see the mean of the two faces of a cell, spread with the weights with which
the coefficient went to the grid. Until December 2026 it read the lower face alone, with the weights of the
cell centers: half a cell away from the grain, and up to 1.6 % between gas and grains in an uneven bed.

One rank under pytest; on several ranks as a script: mpirun -np 2 python tests/test_mpi_momentum_exchange.py
"""
import gc

import numpy as np
import peclet.dem
import peclet.flow
import pytest
from peclet.coupling import CfdDem

try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None
except Exception:
    COMM = None

MU, RHO = 1.0, 1.0


@pytest.fixture(autouse=True)
def solvers_end_together():
    """A flow solver gives its MPI memory back when it is deleted, which all ranks must do at the same time. A
    test that catches an exception, or fails, leaves its solvers to Python's cyclic collector, which runs at
    another moment on each rank: a run on several ranks then hangs. So it runs between the tests only."""
    if COMM is not None:
        gc.disable()
        gc.collect()


def total(a):
    s = np.asarray(a, dtype=np.float64).sum()
    return float(s if COMM is None else COMM.allreduce(s))


def largest(a):
    m = float(np.abs(a).max()) if np.size(a) else 0.0
    return m if COMM is None else COMM.allreduce(m, MPI.MAX)


def host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def gas(cells, dt, bcs=(), sdf=None, body=(0.0, 0.0, 0.0), cls=peclet.flow.Solver, cutcell=True, inlet=None):
    """This rank's part of a gas in cells of size 1; `bcs`: arguments of set_domain_bc; `sdf(x, y, z)`: a solid,
    with cut cells or as a staircase. Neither `sdf` nor `cutcell`: no geometry. `inlet(x, y)`: the velocity along
    z of the gas that comes in at +z."""
    if COMM is None:
        first, s = (0, 0, 0), cls(*cells)
    else:
        first, block = peclet.flow.mpi_block(*cells)
        s = cls(*block)
    s.set_rho(RHO)
    s.set_mu(MU)
    s.set_dt(dt)
    s.set_body_force(body)
    for face, kind, velocity in bcs:
        s.set_domain_bc(face, kind, velocity=velocity)
    if inlet is not None:
        x, y = np.meshgrid(*(first[a] + np.arange(s.cells[a]) + 0.5 for a in (0, 1)), indexing="ij")
        s.set_domain_bc_profile("+z", np.stack([0.0 * x, 0.0 * x, inlet(x, y)], axis=2))
    if COMM is not None:
        s.init_mpi(*cells)
    x = np.meshgrid(*s.cell_centers(), indexing="ij")
    phi = np.full(x[0].shape, 10.0) if sdf is None else sdf(*x)
    if sdf is None and cutcell:
        s.set_pressure_geometry(np.asfortranarray(phi))
    elif sdf is not None:
        s.set_solid(np.asfortranarray(phi), cutcell)
    return s


def grains(s, cells, pos, periodic, radius, vel=None, mass=None, gravity=(0.0, 0.0, 0.0)):
    """The grains whose cell lies in this rank's block; fixed ones without a `mass`."""
    pos = np.asarray(pos, dtype=np.float32)
    vel = np.zeros_like(pos) if vel is None else np.asarray(vel, dtype=np.float32)
    lo = np.array(s.block_origin() if COMM is not None else (0, 0, 0))
    cell = np.floor(pos).astype(int)
    mine = ((cell >= lo) & (cell < lo + np.array(s.cells))).all(axis=1)
    n = int(mine.sum())
    d = peclet.dem.Simulation(max(len(pos), 1))
    d.initialize_shape("sphere", radius=float(np.max(radius)))
    d.set_domain(extent=cells, periodic=periodic)
    d.set_gravity(gravity)
    d.set_solver_iterations(10, 8)
    w = np.full((n, 1), 0.0 if mass is None else 1.0 / mass, np.float32)
    d.set_positions(np.concatenate([pos[mine], w], axis=1))
    d.set_velocities(vel[mine])
    if COMM is not None and mass is not None:
        d.init_mpi((0.0, 0.0, 0.0), tuple(float(c) for c in cells), cells, periodic)
        d.enable_mpi_step(2.0 * float(np.max(radius)), rebalance_every=0)
    return d, mine


# ---- the drag on fixed beds is the pressure drop --------------------------------------------------

BEDS = {"uniform": [0.5] * 6, "dense_below": [0.5] * 3 + [0.2] * 3, "dense_above": [0.2] * 3 + [0.5] * 3,
        "alternating": [0.5, 0.2] * 3}


def drag_over_pressure_drop(solid, axis, first, n=4, length=24, speed=0.1):
    """Gas through a bed of layers with solid fractions `solid`, one grain in every cell center. On two ranks
    the blocks meet at cell 16: a bed from cell 13 lies in both; one from cell 10 ends there, and a rank
    without grains is its neighbor."""
    cells = tuple(length if a == axis else n for a in range(3))
    along = tuple(speed * (a == axis) for a in range(3))
    s = gas(cells, 0.5, [("-" + "xyz"[axis], "inflow", along), ("+" + "xyz"[axis], "outflow", (0.0, 0.0, 0.0))])
    layers = [np.arange(first, first + len(solid)) if a == axis else np.arange(n) for a in range(3)]
    pos = np.stack([c.ravel() for c in np.meshgrid(*layers, indexing="ij")], axis=1) + 0.5
    r = (3.0 * np.array(solid) / (4.0 * np.pi)) ** (1.0 / 3.0)
    radius = r[pos[:, axis].astype(int) - first]
    periodic = tuple(a != axis for a in range(3))
    d, mine = grains(s, cells, pos, periodic, radius)
    c = CfdDem(s, d, fluid_dt=0.5, mu=MU, rho=RHO, radius=radius[mine], drag="gidaspow", periodic=periodic,
               move_particles=False)
    for _ in range(80):
        c.step()
    p, x = np.moveaxis(s.get_p(), axis, 0), s.cell_centers()[axis]
    below, above = (total(p[np.isclose(x, at + 0.5)]) for at in (first - 2, first + len(solid) + 2))
    return total(c.last_drag[:, axis]) / (below - above)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.parametrize("axis", (0, 1, 2))
@pytest.mark.parametrize("bed", BEDS)
def test_the_drag_on_a_fixed_bed_is_the_pressure_drop(bed, axis):
    ratio = drag_over_pressure_drop(BEDS[bed], axis, first=10 if axis == 1 else 13)
    assert abs(ratio - 1.0) <= 2e-4, ratio


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.parametrize("porous", (True, False))
def test_a_neighbor_without_grains_adds_nothing(porous):
    """The coefficient on the grid is that of the grains in every step, and the target of the drag the
    coefficient times their velocity (they do not move, but dem has a velocity for them). Also where the bed ends
    at the block of a rank without grains (two ranks: cells 16 to 23). That rank used to keep the values of
    flow's exchange in its ghosts, and to add them to the bed again, more in every step."""
    cells, still, of_grains = (4, 4, 24), (0.0, 0.0, 0.0), (0.02, -0.03, 0.05)
    s = gas(cells, 0.5, [("-z", "inflow", (0.0, 0.0, 0.1)), ("+z", "outflow", still)])
    pos = np.stack([a.ravel() for a in np.meshgrid(range(4), range(4), range(10, 16), indexing="ij")], axis=1) + 0.5
    d, mine = grains(s, cells, pos, (True, True, False), 0.4, vel=np.tile(of_grains, (len(pos), 1)))
    c = CfdDem(s, d, fluid_dt=0.5, mu=MU, rho=RHO, radius=0.4, drag="stokes", periodic=(True, True, False),
               move_particles=False, porous=porous)
    inner = tuple(slice(c.g, c.g + n) for n in s.cells)
    of_the_grains = len(pos) * 6.0 * np.pi * MU * 0.4 / (1.0 if not porous else 1.0 - 4.0 / 3.0 * np.pi * 0.4 ** 3)
    for _ in range(5):
        c.step()
        assert total(host(c._fv("drag_beta"))[inner]) == pytest.approx(of_the_grains, rel=1e-6)
        for name, velocity in zip(("force_x", "force_y", "force_z"), of_grains):
            assert total(host(c._fv(name))[inner]) == pytest.approx(of_the_grains * velocity, rel=1e-6), name


# ---- the balance of one evaluation, grain by grain and in the sum ---------------------------------

CASES = {"periodic": {}, "incompressible": {"porous": False}, "explicit": {"implicit_drag": False},
         "walls": {"walls": True}, "solid": {"solid": True}, "solid_incompressible": {"solid": True, "porous": False},
         "solid_explicit": {"solid": True, "implicit_drag": False}, "solid_walls": {"solid": True, "walls": True},
         "solid_staircase": {"solid": True, "porous": False, "cutcell": False},
         "colocated": {"colocated": True, "porous": False},
         "colocated_walls": {"colocated": True, "porous": False, "walls": True}}   # porous is staggered only


def cloud(walls=False, solid=False, colocated=False, cutcell=True, **options):
    """A random cloud of fixed grains in a moving gas, after a few steps; the coupling and its grains."""
    n = 16
    rng = np.random.default_rng(3)
    pos = rng.uniform(0.02, n - 0.02, size=(3000, 3))
    if solid:
        pos = pos[np.linalg.norm(pos - n / 2, axis=1) > 4.3]
    sphere = (lambda x, y, z: np.sqrt((x - n / 2) ** 2 + (y - n / 2) ** 2 + (z - n / 2) ** 2) - 4.0) if solid else None
    still = (0.0, 0.0, 0.0)
    bcs = [(f, "wall", still) for f in ("-x", "+x", "-z")] + [("+z", "wall", (1.0, 0.5, 0.0))] if walls else []
    cls = peclet.flow.SolverColocated if colocated else peclet.flow.Solver
    s = gas((n, n, n), 0.05, bcs, sphere, (0.7, 0.4, 1.0), cls, cutcell)
    periodic = (not walls, True, not walls)
    d, mine = grains(s, (n, n, n), pos, periodic, 0.3)
    c = CfdDem(s, d, fluid_dt=0.05, mu=MU, rho=RHO, radius=0.3, drag="stokes", periodic=periodic,
               move_particles=False, **options)
    for _ in range(5):
        c.step()
    return s, d, c, periodic


def loss_of_the_gas(s, c, axis, periodic):
    """What flow takes from the gas along `axis` with the fields of the last drag evaluation, over all faces:
    the coefficient times the velocity of the face, minus the target; both are means of the two cells."""
    inner = tuple(slice(c.g, c.g + n) for n in s.cells)
    source = total(host(c._fv(("force_x", "force_y", "force_z")[axis]))[inner])
    if not c.implicit_drag:
        return -source
    u = np.array(host(c._fv("uvw"[axis])))
    if isinstance(s, peclet.flow.SolverColocated):
        mean = u[inner]
    else:
        upper = np.roll(u, -1, axis)
        if not periodic[axis] and s.cell_centers()[axis][-1] > 15.0:   # the face on the wall: gas at rest
            last = tuple(c.g + s.cells[a] - 1 if a == axis else slice(None) for a in range(3))
            upper[last] = 0.0
        mean = 0.5 * (u + upper)[inner]
    return total(host(c._fv("drag_beta"))[inner] * mean) - source


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.parametrize("case", CASES)
def test_one_evaluation_takes_from_the_gas_what_the_grains_get(case):
    """And `last_slip` is the velocity of that drag: Stokes' drag is 6 pi mu r times it (porous: over eps)."""
    s, d, c, periodic = cloud(**CASES[case])
    inner = tuple(slice(c.g, c.g + n) for n in s.cells)
    assert total(host(c._fv("sdf"))[inner] < 0.0) == (280 if "solid" in case else 0)   # cells inside the sphere
    pos, vel = c._particles()
    c._update_void_fraction(pos)
    c._compute_forces(pos, vel)
    drag = np.asarray(c.last_drag, dtype=np.float64)
    scale = max(total(np.abs(drag[:, a])) for a in range(3))
    for a in range(3):
        assert abs(loss_of_the_gas(s, c, a, periodic) - total(drag[:, a])) <= 1e-6 * scale, a
    slip = np.asarray(c.last_slip, dtype=np.float64)
    stokes = np.full(len(drag), 6.0 * np.pi * MU * 0.3)
    if c.porous:
        stokes = np.linalg.norm(drag, axis=1) / np.linalg.norm(slip, axis=1)
    assert largest(drag - stokes[:, None] * slip) <= 1e-6 * largest(drag)


def ball(x, y, z):
    """In a corner of the box of 16 cells: on several ranks the block of one of them holds it."""
    return np.sqrt((x - 3.0) ** 2 + (y - 3.0) ** 2 + (z - 3.0) ** 2) - 2.0


def coupled(s, **options):
    """The gas of 16 cells with one grain."""
    d, _ = grains(s, (16, 16, 16), [(12.5, 12.5, 12.5)], (True, True, True), 0.3)
    return CfdDem(s, d, fluid_dt=0.1, mu=MU, rho=RHO, radius=0.3, move_particles=False, **options)


def solid_cells(s):
    return total(s.get_field("sdf") < 0.0)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_a_body_without_cut_cells_is_refused_in_a_porous_gas():
    """porous=True needs the cut-cell pressure operator. The driver installs it with a geometry of fluid alone
    where flow has none, and so it erased a body set with set_solid(phi): the gas went through it. It raises on
    every rank, and leaves flow as it was."""
    s = gas((16, 16, 16), 0.1, sdf=ball, cutcell=False)
    before = solid_cells(s), s.field_names(), s.has_cutcell_pressure()
    assert before[0] > 0
    with pytest.raises(ValueError, match=r"set_solid\(phi, True\)"):
        coupled(s)
    assert (solid_cells(s), s.field_names(), s.has_cutcell_pressure()) == before
    coupled(s, porous=False)
    assert solid_cells(s) == before[0]


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_a_body_with_cut_cells_stays_and_a_box_without_a_body_gets_its_operator():
    s = gas((16, 16, 16), 0.1, sdf=ball)
    n = solid_cells(s)
    coupled(s).step()
    assert solid_cells(s) == n > 0
    for sdf in (None, lambda x, y, z: 0.0 * x + 10.0):   # no geometry at all, and one of fluid alone
        s = gas((16, 16, 16), 0.1, sdf=sdf, cutcell=False)
        assert not s.has_cutcell_pressure()
        coupled(s).step()
        assert s.has_cutcell_pressure() and solid_cells(s) == 0


# ---- the velocity that the drag sees --------------------------------------------------------------

def duct(cls, cells=(8, 4, 24)):
    """Developing flow in a duct between walls at -x and +x, from the inflow at -z to the outflow at +z, with
    grains too small to matter in the first, a middle and the last cell. The slip, and the cells of the grains."""
    still, periodic = (0.0, 0.0, 0.0), (False, True, False)
    s = gas(cells, 0.5, [("-x", "wall", still), ("+x", "wall", still), ("-z", "inflow", (0.0, 0.0, 1.0)),
                         ("+z", "outflow", still)], cls=cls)
    pos = np.array([(x + 0.5, y + 0.5, z) for z in (0.1, 0.5, 11.5, 23.5, 23.9) for x in range(8) for y in range(4)])
    d, mine = grains(s, cells, pos, periodic, 1e-3)
    c = CfdDem(s, d, fluid_dt=0.5, mu=MU, rho=RHO, radius=1e-3, drag="stokes", periodic=periodic,
               move_particles=False, porous=False)
    for _ in range(60):
        c.step()
    at, vel = c._particles()
    c._compute_forces(at, vel)
    return s, c, np.floor(pos[mine]).astype(int)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.skipif(COMM is not None, reason="one rank: reads the whole velocity field")
@pytest.mark.parametrize("cls", (peclet.flow.Solver, peclet.flow.SolverColocated))
def test_a_grain_in_a_cell_center_sees_the_mean_of_the_two_faces(cls):
    """Also in the first and the last cell, and below or above their centers: the velocity of that cell. The
    flow is developed at the outlet: what leaves there is what enters the last cell."""
    s, c, cell = duct(cls)
    u, w = s.get_u(), s.get_w()
    if cls is peclet.flow.Solver:
        u = 0.5 * (u + np.concatenate([u[1:], np.zeros_like(u[:1])]))
        w = 0.5 * (w + np.concatenate([w[:, :, 1:], w[:, :, -1:]], axis=2))
    assert np.ptp(w[:, 0, 23]) > 0.5   # a profile, unlike the inflow
    for a, field in ((0, u), (2, w)):
        assert np.abs(c.last_slip[:, a] - field[tuple(cell.T)]).max() <= 1e-4


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.parametrize("steps", (0, 2))
@pytest.mark.parametrize("inflow", (False, True))
def test_a_uniform_gas_is_seen_as_such_everywhere(inflow, steps):
    """Also before the first step, when the gas is an initial field and flow has not set its outlet face."""
    cells, w = (8, 8, 12), 0.37
    s = gas(cells, 0.1, [("-z", "inflow", (0.0, 0.0, w)), ("+z", "outflow", (0.0, 0.0, 0.0))] if inflow else [])
    s.set_velocity(2, np.asfortranarray(np.full(s.cells, w)))
    periodic = (True, True, not inflow)
    pos = np.random.default_rng(1).uniform(0.0, 1.0, (400, 3)) * cells
    c = CfdDem(s, grains(s, cells, pos, periodic, 1e-6)[0], fluid_dt=0.1, mu=MU, rho=RHO, radius=1e-6,
               drag="stokes", periodic=periodic, move_particles=False)
    for _ in range(steps):
        c.step()
    at, vel = c._particles()
    c._update_void_fraction(at)
    c._compute_forces(at, vel)
    assert largest(c.last_slip - np.float32([0.0, 0.0, w])) <= (1e-7 if steps == 0 else 1e-5)


STILL = (0.0, 0.0, 0.0)
OUT_AT_THE_TOP = [("-x", "inflow", (1.0, 0.0, 0.0)), ("+x", "wall", STILL), ("-z", "wall", STILL),
                  ("+z", "outflow", STILL)]
LAST_CELL, INNER_FACE = 2.9375, 2.875   # gas in at 1.0 through 24 layers and out over 8 cells: 3.0 at the outlet


def outlet(cells=(8, 4, 24), steps=0, mass=None, **options):
    """Gas that comes in at -x and leaves at +z, with a grain in the center of each cell at the outlet, too
    small to matter; after `steps` steps of flow alone. The gas and the coupling."""
    s = gas(cells, 0.5, OUT_AT_THE_TOP)
    for _ in range(steps):
        s.step()
    pos = np.array([(x + 0.5, y + 0.5, cells[2] - 0.5) for x in range(cells[0]) for y in range(cells[1])])
    d, _ = grains(s, cells, pos, (False, True, False), 1e-3, mass=mass)
    return s, CfdDem(s, d, fluid_dt=0.5, mu=MU, rho=RHO, radius=1e-3, drag="stokes", dem_substeps=1,
                     periodic=(False, True, False), **{"move_particles": False, "porous": False, **options})


def evaluate(c):
    """One evaluation of the drag with the public calls, and the mean velocity along z that it saw."""
    pos, vel = c._particles()
    c.update_void_fraction(pos)
    c.compute_forces(pos, vel)
    return seen(c)


def seen(c):
    return total(c.last_slip[:, 2]) / total(len(c.last_slip))


def leaving(s, c):
    """The flow through the outlet of outlet(), read from flow's own field."""
    nx, ny, nz = s.cells
    if COMM is not None and s.block_origin()[2] + nz < 24:
        return total(0.0)
    return total(host(c._fv("w"))[c.g:c.g + nx, c.g:c.g + ny, c.g + nz])


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_a_second_evaluation_sees_the_outlet_too():
    """Between two steps, and in the next step: the exchange of flow's velocity wraps the opposite side of the
    box, here a wall, into the outlet face, and whoever comes later must still find flow's value there."""
    s, c = outlet()
    for _ in range(5):
        c.step()
    velocity = [evaluate(c) for _ in range(3)]
    assert leaving(s, c) == pytest.approx(4 * 24, rel=1e-5)   # what comes in at -x
    for _ in range(2):
        c.step()
        velocity.append(seen(c))
    assert velocity == pytest.approx([LAST_CELL] * 5, abs=1e-5)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.parametrize("porous", (True, False))
def test_an_evaluation_between_two_steps_does_not_touch_the_gas(porous):
    """Bit for bit: flow's next steps are those without it."""
    fields = []
    for extra in (0, 2):
        s, c = outlet(porous=porous)
        for _ in range(4):
            c.step()
            for _ in range(extra):
                evaluate(c)
        fields.append([s.get_u(), s.get_v(), s.get_w(), s.get_p()])
    assert largest([largest(a - b) for a, b in zip(*fields)]) == 0.0


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_until_the_driver_has_made_a_step_the_lower_face_stands_in_at_the_outlet():
    """flow does not say whether its outer faces are of its last step. So a gas that flow has developed alone,
    or in a loop of the public calls, is seen in the last cell at its lower face, never at the wall below."""
    s, c = outlet(steps=5)
    velocity = []
    for _ in range(3):
        velocity.append(evaluate(c))
        s.step()
    assert velocity == pytest.approx([INNER_FACE] * 3, abs=1e-5)
    c.step()
    c.step()
    assert seen(c) == pytest.approx(LAST_CELL, abs=1e-5)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
@pytest.mark.skipif(COMM is None, reason="a repartition needs several ranks")
def test_the_lower_face_stands_in_after_a_repartition():
    """For one evaluation: flow moves the cells of its blocks, not their outer faces."""
    s, c = outlet(mass=1e9, move_particles=True)
    velocity = []
    for _ in range(5):
        c.step()
    c.rebalance()
    for _ in range(3):
        c.step()
        velocity.append(seen(c))
    assert velocity == pytest.approx([INNER_FACE, LAST_CELL, LAST_CELL], abs=1e-5)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_a_grain_between_two_blocks_at_an_inlet_with_a_profile():
    """Gas comes in from above, faster along x. A grain between two cells of the last layer sees the mean of both,
    also where the second one lies in another rank's block: flow knows the inlet velocity over its own block only,
    so the driver takes that cell from the neighbor."""
    def inlet(x, y):
        return -1.0 - x / 24.0

    cells, periodic = (24, 4, 8), (False, True, False)
    s = gas(cells, 0.5, [("-x", "wall", STILL), ("+x", "wall", STILL), ("-z", "outflow", STILL)], inlet=inlet)
    pos = np.array([(x, y + 0.5, 7.5) for x in range(1, 24) for y in range(4)])
    d, mine = grains(s, cells, pos, periodic, 1e-3)
    c = CfdDem(s, d, fluid_dt=0.5, mu=MU, rho=RHO, radius=1e-3, drag="stokes", periodic=periodic,
               move_particles=False, porous=False)
    for _ in range(3):
        c.step()
    lower = np.zeros((24, 4))   # the lower faces of the last cells
    at = s.block_origin() if COMM is not None else (0, 0, 0)
    if at[2] + s.cells[2] == 8:
        lower[at[0]:at[0] + s.cells[0], at[1]:at[1] + s.cells[1]] = s.get_w()[:, :, -1]
    if COMM is not None:
        lower = COMM.allreduce(lower)
    cell = 0.5 * (lower + inlet(np.arange(24) + 0.5, None)[:, None])
    evaluate(c)
    assert largest(c.last_slip[:, 2] - (0.5 * (cell[1:] + cell[:-1])).ravel()[mine]) <= 1e-6


# ---- a closed box ---------------------------------------------------------------------------------

def closed_box(dt=0.1, steps=200, porous=False, implicit_drag=True, gravity=0.01, mu=0.01):
    """Grains fall through gas in a periodic box, denser in its lower half. Momentum along z, over the drag times
    the time: what the grains gained beyond weight and drag, what the gas gained beyond the opposite drag, and
    the part of the latter that is the lag of the implicit drag (the gas pays with its velocity at the end of the
    step, the grains get that of its start)."""
    cells, r, rho_p = (8, 8, 16), 0.25, 20.0
    mass = rho_p * 4.0 / 3.0 * np.pi * r ** 3
    rng = np.random.default_rng(5)
    lattice = [np.arange(2 * n) / 2.0 + 0.25 for n in cells]
    x = np.stack([a.ravel() for a in np.meshgrid(*lattice, indexing="ij")], axis=1)
    x = x[rng.random(len(x)) < np.where(x[:, 2] < cells[2] / 2, 0.6, 0.15)]
    s = gas(cells, dt)
    s.set_mu(mu)
    periodic, down = (True, True, True), (0.0, 0.0, -gravity)
    d, mine = grains(s, cells, x, periodic, 0.99 * r, mass=mass, gravity=down)
    c = CfdDem(s, d, fluid_dt=dt, mu=mu, rho=RHO, radius=r, drag="gidaspow", periodic=periodic, porous=porous,
               implicit_drag=implicit_drag, gravity=down, dem_substeps=4)
    drag, lag = 0.0, 0.0

    def faces(cell):
        return 0.5 * (cell + np.roll(cell, 1, 2))[tuple(slice(c.g, c.g + n) for n in s.cells)]

    for _ in range(steps):
        before = s.get_w()
        c.step()
        drag += total(c.last_drag[:, 2]) * dt
        if implicit_drag:
            lag -= dt * total(faces(host(c._fv("drag_beta"))) * (s.get_w() - before))
    of_gas = RHO * total(s.get_w() * (faces(host(c.last_eps)) if porous else 1.0))
    of_grains = mass * total(np.asarray(d.get_velocities())[:, 2].astype(np.float64))
    weight = mass * len(x) * gravity * dt * steps
    return (of_grains + weight - drag) / drag, (of_gas + drag) / drag, lag / drag


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_the_momentum_of_a_closed_box_changes_by_the_weight_alone():
    """The grains to the accuracy of dem's single precision, the gas to round-off with the explicit reaction."""
    grain, of_gas, lag = closed_box(implicit_drag=False)
    assert abs(grain) <= 1e-4 and abs(of_gas) <= 1e-9, (grain, of_gas)


@pytest.mark.filterwarnings("ignore:CfdDem. the coarsest cell")
def test_the_lag_is_what_the_implicit_drag_adds_in_a_closed_box():
    """The implicit drag does not close the balance of a box that starts from rest: the lag is 4.5 % here and of
    first order in the time step. The rest is the change of the gas velocity in the projection."""
    grain, of_gas, lag = closed_box()
    assert abs(grain) <= 1e-4 and abs(of_gas - lag) <= 3e-4, (grain, of_gas, lag)


if __name__ == "__main__":
    import sys
    code = pytest.main([__file__, "-q", "-p", "no:cacheprovider", "--tb=short"])
    if COMM is not None:
        code = COMM.allreduce(int(code), MPI.MAX)
        if COMM.Get_rank() == 0:
            print(f"MOMENTUM EXCHANGE (np={COMM.Get_size()}): {'PASS' if code == 0 else 'FAIL'}")
    sys.exit(int(code))
