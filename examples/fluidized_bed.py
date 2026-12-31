"""Gas-solid fluidized bed in a cylindrical vessel — a full CFD-DEM coupling example.

Demonstrates every requested ingredient of an unresolved point-particle fluidized bed:

  * a CYLINDRICAL vessel used for BOTH phases: an immersed no-slip wall for the gas (cut-cell IBM over
    the radial SDF) and a restitution+friction wall for the grains (dem SDF wall).
  * gas boundaries: INFLOW at the bottom face (superficial velocity U up), OUTFLOW at the top.
  * particle boundaries: a bouncy distributor at the bottom (restitution < 1) and a containment wall at
    the top so grains cannot leave -- while the gas passes straight through it (the dem wall is invisible
    to the flow, whose top face is an outflow).
  * SPHERICAL grains, cell size ~5x the particle diameter (the unresolved-CFD-DEM requirement).
  * the GIDASPOW drag correlation (Ergun in the dense regime eps<0.8, Wen & Yu in the dilute, switched
    at 0.8), with VOLUME-WEIGHTED porosity (trilinear solid-volume deposition -> void fraction).

Runs on device (Kokkos: OpenMP / CUDA / HIP) and is MPI-parallel: pass the same flow/dem decomposition
and CfdDem runs the distributed deposit-fold + gather + distributed DEM step (see build).

    python fluidized_bed.py                 # single process (OpenMP or CUDA build)
    mpirun -np 4 python fluidized_bed.py    # 4 ranks (needs the PECLET_*_MPI modules)
    python fluidized_bed.py --sweep         # the fluidization curve (six runs)

Output: the height of the bed, the drag on the grains over their weight, and the part of the weight that
floor and walls carry. Well below the minimum fluidization velocity (U_mf, about 0.25 m/s here) the bed is
packed and keeps its height; above it the bed expands and slugs, and its height goes up and down. --sweep,
one run each, means over 0.3 s (December 2026: flow e55310d and dem 27b7e48, both later than release 1.5.0):

    U/U_mf            0     0.5   1.0   1.5   2.0   2.5
    bed height [mm]   5.9   5.9   5.9   6.6   8.8   12.2
    drag/weight       0.00  0.40  0.84  0.83  0.85  0.80

Above U_mf the bed goes up and down as a whole: a mean over 0.3 s is good to about 0.03 of the weight.

What to expect of the drag: the vessel is narrow, 5 cells or 25 grains wide, and the bed only 3 cells high.
In the mean the gas carries 80 % of the weight at 1.8 U_mf, floor and walls the rest. The part on the floor
belongs to the lowest grains and does not grow with the bed: in a bed of 10 cells of 3 grain diameters, in a
vessel 10 cells wide, floor and walls carry 10 %. A cylinder this narrow also takes in less gas than the
inflow velocity times its cross-section: 79 % here, 99 % at a radius of 8 cells.

The drag is the pressure drop times an area, and that area is the one of whole cells: flow takes the drag from
every cell whose center lies in the vessel. Here these are 16 cells, where the circle has 19.6 (0.81), in the
vessel 10 cells wide 80 against 78.5 (1.019): with pi R^2 the drag there seems to exceed the pressure drop, by
0.012 of the weight. Over the open cells the two agree here within 0.1 % (`pressure_drop` in the output).

The numbers of this example before December 2026 (dp 0.2, mu 0.05, g 2e-3, rho_p 40, U 0.08 to 0.30 in
units of their own) did not describe a fluidized bed: the minimum fluidization velocity is 5.3e-5 and a
single grain falls at 3.5e-3, so the gas was 1500 times too fast and threw the grains against the lid.
"""
import numpy as np
import peclet.flow
import peclet.dem
try:
    from peclet.dem import build_wall_sdf
except ImportError:  # older builds don't re-export it from the package root
    from peclet.dem.particle_builder import build_wall_sdf
from peclet.coupling import CfdDem


# ----------------------------------------------------------------------------------------------------
# Parameters, in SI units: flow and dem share one consistent unit system, the fluid solver is built on
# a physical box (Solver(cells, extent=...)) and CfdDem takes the cell size from `flow.spacing`.
# The bed sits in a box, cylinder axis along z. Glass beads of 0.5 mm in air.
# ----------------------------------------------------------------------------------------------------
class Params:
    cells = (8, 8, 20)    # the mesh: 8x8 lateral, a tall column (plenum + bed + freeboard)
    extent = (0.020, 0.020, 0.050)   # the box: cells of 2.5 mm
    R = 6.25e-3           # vessel radius
    z_floor = 5.0e-3      # the distributor: a floor for the grains, invisible to the gas. It lies two
    #                       cells above the inflow face, where the void fraction must be 1 (see build)
    z_lid = 0.045         # the lid that keeps grains in (below the outflow, so the gas has a freeboard)
    dp = 5.0e-4           # particle diameter -> cell size / dp = 5 (unresolved CFD-DEM)
    n_bed = 7.5e-3        # height of the initial loose packing
    solid_frac = 0.45     # its solid fraction (it settles into a packed bed)

    rho_g = 1.2           # gas density
    mu_g = 1.8e-5         # gas viscosity
    rho_p = 2500.0        # particle density
    g = 9.81              # gravity
    U_in = 0.45           # superficial inflow velocity, 1.8 U_mf (minimum_fluidization_velocity)

    e_wall = 0.7          # particle-wall restitution (bouncy distributor != 1)
    mu_wall = 0.3         # particle-wall friction
    e_pp = 0.8            # particle-particle restitution
    mu_pp = 0.2           # particle-particle friction

    fluid_dt = 5.0e-4     # short against the drag's response time of the grains (about 0.02 s in the bed)
    dem_substeps = 10
    steps = 750
    skip = 150            # the start, left out of the means: the packing settles and the gas lifts it
    porous = True   # volume-averaged continuity d(eps)/dt+div(eps u)=0 (proper unresolved CFD-DEM)


def minimum_fluidization_velocity(P, eps=0.42):
    """The superficial velocity at which the Ergun pressure drop of a packed bed with void fraction
    `eps` carries the weight of the grains. Choose U_in against it: far above it, and above the
    terminal velocity of one grain, the gas blows the bed away instead of fluidizing it."""
    a = 1.75 * P.rho_g / (P.dp * eps ** 3)
    b = 150.0 * P.mu_g * (1.0 - eps) / (P.dp ** 2 * eps ** 3)
    c = (P.rho_p - P.rho_g) * P.g
    return (-b + np.sqrt(b * b + 4.0 * a * c)) / (2.0 * a)


def cylinder_flow_sdf(P, s):
    """Flow IBM SDF sampled on the solver's own cell centres (this rank's block, global physical
    coordinates): >0 in the fluid inside the vessel, <0 in the wall outside radius R. The bottom/top
    are OPEN (domain inflow/outflow faces), only the side confines."""
    cx, cy = P.extent[0] / 2.0, P.extent[1] / 2.0
    X, Y, Z = np.meshgrid(*s.cell_centers(), indexing="ij")
    rad = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    return (P.R - rad).astype(np.float64)


def capped_cylinder_wall_sdf(P):
    """Particle wall f(points)->distance, >0 in the void where grains live: inside radius R, above the
    distributor, below the containment lid."""
    cx, cy = P.extent[0] / 2.0, P.extent[1] / 2.0

    def f(pts):
        rad = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        return np.minimum.reduce([P.R - rad, pts[:, 2] - P.z_floor, P.z_lid - pts[:, 2]])

    return f


def initial_packing(P, rp):
    """Loose sphere positions inside the vessel, up to n_bed above the distributor; they settle into a
    packed bed."""
    cx, cy = P.extent[0] / 2.0, P.extent[1] / 2.0
    vol_bed = np.pi * P.R ** 2 * P.n_bed
    vp = (4.0 / 3.0) * np.pi * rp ** 3
    npart = int(P.solid_frac * vol_bed / vp)
    rng = np.random.default_rng(7)
    pos = np.empty((npart, 3), np.float32)
    n = 0
    while n < npart:                                   # rejection-sample inside the cylinder
        c = rng.uniform([cx - P.R, cy - P.R, P.z_floor + rp],
                        [cx + P.R, cy + P.R, P.z_floor + P.n_bed], size=(npart, 3))
        ok = (c[:, 0] - cx) ** 2 + (c[:, 1] - cy) ** 2 < (P.R - rp) ** 2
        c = c[ok]
        take = min(len(c), npart - n)
        pos[n:n + take] = c[:take]
        n += take
    return pos, npart


def build(P, comm=None):
    rp = P.dp / 2.0
    m_p = P.rho_p * (4.0 / 3.0) * np.pi * rp ** 3
    mpi = comm is not None and comm.Get_size() > 1

    # --- flow: cylindrical no-slip vessel + gas inflow(bottom)/outflow(top) --------------------------
    if mpi:
        (ox, oy, oz), (lnx, lny, lnz) = peclet.flow.mpi_block(*P.cells)
        s = peclet.flow.Solver((lnx, lny, lnz), extent=P.extent, global_cells=P.cells)
    else:
        s = peclet.flow.Solver(P.cells, extent=P.extent)
    s.set_rho(P.rho_g); s.set_mu(P.mu_g); s.set_dt(P.fluid_dt)
    s.set_domain_bc('-z', 'inflow', velocity=(0.0, 0.0, P.U_in))   # -z face: inflow, gas velocity U up
    s.set_domain_bc('+z', 'outflow')                     # +z face: outflow
    for face in ('-x', '+x', '-y', '+y'):
        s.set_domain_bc(face, 'wall')          # x/y faces: no-slip (fluid never reaches them)
    # The geometric MG-PCG stalls at ~6e-3 divergence on this cut-cell cylinder + inflow/outflow, so
    # the default 500-iteration cap just burns iterations with no further progress. Cap it: same bed,
    # ~10x faster flow step. (A tighter algebraic pressure solve for this geometry is a follow-up.)
    s.set_pressure_pcg(True, 50, 1e-6)
    # gas convection (implicit FOU + deferred TVD) is enabled by CfdDem by default (advection=True)
    if mpi:
        s.init_mpi(*P.cells)
    s.set_solid(np.asfortranarray(cylinder_flow_sdf(P, s)).flatten(order="F"), True)

    # --- dem: spheres + capped-cylinder wall (restitution+friction) + gravity ------------------------
    pos, npart = initial_packing(P, rp)
    cap = int(2.2 * npart) + 256
    d = peclet.dem.Simulation(cap)
    d.initialize_shape('sphere', radius=rp)      # radius rp directly (SI-style: the DEM
    d.set_domain(extent=P.extent, periodic=(False, False, False))  # sizes its halo band from the actual grain radius)
    d.set_gravity((0.0, 0.0, -P.g))
    d.set_solver_iterations(10, 8)  # with 0 velocity iterations, the default, resting grains gain g t
    d.set_material_params(P.e_pp, 0.0, P.mu_pp)
    d.set_dt(P.fluid_dt / P.dem_substeps)
    wall = build_wall_sdf(capped_cylinder_wall_sdf(P), ((0, 0, 0), P.extent), resolution=64)
    wall.add_to(d, restitution=P.e_wall, friction=P.mu_wall)

    posw = np.concatenate([pos, np.full((npart, 1), 1.0 / m_p, np.float32)], axis=1)
    if mpi:
        # this rank's ORB block in cell indices -> keep the grains whose cell lies in it
        cell = np.floor(pos / np.asarray(s.spacing, dtype=np.float32)).astype(int)
        keep = ((cell[:, 0] >= ox) & (cell[:, 0] < ox + lnx) &
                (cell[:, 1] >= oy) & (cell[:, 1] < oy + lny) &
                (cell[:, 2] >= oz) & (cell[:, 2] < oz + lnz))
        posw = posw[keep]
        d.set_positions(posw)
        d.set_velocities(np.zeros((posw.shape[0], 3), np.float32))
        d.init_mpi((0.0, 0.0, 0.0), tuple(float(v) for v in P.extent), P.cells,
                   (False, False, False))
        d.enable_mpi_step(2.0 * rp, rebalance_every=0)
    else:
        d.set_positions(posw)
        d.set_velocities(np.zeros((npart, 3), np.float32))

    cpl = CfdDem(s, d, fluid_dt=P.fluid_dt, mu=P.mu_g, rho=P.rho_g, radius=rp, drag="gidaspow",
                 dem_substeps=P.dem_substeps, periodic=(False, False, False),
                 move_particles=True, porous=P.porous, gravity=(0.0, 0.0, -P.g))
    return s, d, cpl, npart


def _np(a):
    """A NumPy view of a host or device (CuPy) array."""
    return a.get() if hasattr(a, "get") and type(a).__module__.startswith("cupy") else np.asarray(a)


def bed_height(d, P, comm=None):
    """95th-percentile height of the grains above the distributor (the top of the bed)."""
    z = np.asarray(d.get_positions())[:, 2]
    if comm is not None:
        z = np.concatenate(comm.allgather(z))
    return float(np.percentile(z, 95)) - P.z_floor


def drag_over_weight(cpl, P, npart, comm=None):
    """The vertical drag on all grains over their weight, in the last step. The gas carries this part."""
    f = float(_np(cpl.last_drag)[:, 2].sum())
    if comm is not None:
        f = comm.allreduce(f)
    return f / (npart * P.rho_p * np.pi / 6.0 * P.dp ** 3 * P.g)


def pressure_drop_over_weight(s, P, npart, comm=None):
    """The pressure drop between the lowest and the highest layer of cells, times the area of the open cells of the
    vessel (center inside the radius P.R), over the weight of the grains."""
    x, y, z = (np.asarray(c) for c in s.cell_centers())
    open_cell = np.hypot(*np.meshgrid(x - P.extent[0] / 2.0, y - P.extent[1] / 2.0, indexing="ij")) < P.R
    h, p = s.spacing[2], s.get_p()
    low, high = (p[open_cell][:, np.isclose(z, at)].sum() for at in (0.5 * h, P.extent[2] - 0.5 * h))
    drop = low - high
    if comm is not None:
        drop = comm.allreduce(drop)
    return drop * h * h / (npart * P.rho_p * np.pi / 6.0 * P.dp ** 3 * P.g)


def mean_velocity(d, npart, comm=None):
    """The mean vertical velocity of all grains."""
    v = float(np.asarray(d.get_velocities())[:, 2].astype(np.float64).sum())
    return (comm.allreduce(v) if comm is not None else v) / npart


def run(P=Params(), comm=None):
    """Run the bed and return its means after the first `P.skip` steps, a dict: `height` above the
    distributor, `drag`, `load` and `pressure_drop` (times the open cells) over the weight of the grains. The load
    of floor and walls follows from the momentum of the grains: load = weight - drag + d(momentum)/dt."""
    rank = comm.Get_rank() if comm is not None else 0
    s, d, cpl, npart = build(P, comm)
    if rank == 0:
        print(f"fluidized bed: {npart} grains, dp={P.dp:g} m (cell/dp={s.spacing[0] / P.dp:.0f}), R={P.R:g} m, "
              f"U={P.U_in:g} m/s = {P.U_in / minimum_fluidization_velocity(P):.2f} U_mf, Gidaspow drag", flush=True)
    height, drag, load, drop, v0 = [], [], [], [], 0.0
    for i in range(P.steps):
        cpl.step()
        v = mean_velocity(d, npart, comm)
        height.append(bed_height(d, P, comm))
        drag.append(drag_over_weight(cpl, P, npart, comm))
        load.append(1.0 - drag[-1] + (v - v0) / (P.fluid_dt * P.g))
        drop.append(pressure_drop_over_weight(s, P, npart, comm))
        v0 = v
        if rank == 0 and (i % 50 == 0 or i == P.steps - 1):
            print(f"  t={(i + 1) * P.fluid_dt:.3f} s: bed height={height[-1] * 1e3:6.2f} mm  "
                  f"drag/weight={drag[-1]:.2f}  floor and walls={load[-1]:.2f}", flush=True)
    out = {"height": np.mean(height[P.skip:]), "drag": np.mean(drag[P.skip:]), "load": np.mean(load[P.skip:]),
           "pressure_drop": np.mean(drop[P.skip:])}
    if rank == 0:
        print(f"MEAN after {P.skip * P.fluid_dt:.3f} s: bed height {out['height'] * 1e3:.2f} mm, drag/weight {out['drag']:.3f}, "
              f"floor and walls {out['load']:.3f}, sum {out['drag'] + out['load']:.3f}; pressure drop x area / weight "
              f"{out['pressure_drop']:.3f}", flush=True)
    return out


def sweep(comm=None):
    """Fluidization curve: raise the gas velocity from 0 to 2.5 U_mf. In the packed bed the drag grows with
    U and the height hardly changes; above U_mf the bed expands and the drag changes little."""
    ratios = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    rows = []
    for ratio in ratios:
        P = Params()
        P.U_in = ratio * minimum_fluidization_velocity(P)
        rows.append((ratio, P.U_in, run(P, comm)))
    if comm is None or comm.Get_rank() == 0:
        print("U/U_mf  U [m/s]  bed height [mm]  drag/weight  floor and walls", flush=True)
        for ratio, U, r in rows:
            print(f"{ratio:6.2f} {U:8.3f} {r['height'] * 1e3:16.2f} {r['drag']:12.3f} {r['load']:16.3f}", flush=True)


if __name__ == "__main__":
    import sys
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None
    except Exception:
        comm = None
    if "--sweep" in sys.argv:
        sweep(comm)
    else:
        run(Params(), comm)
