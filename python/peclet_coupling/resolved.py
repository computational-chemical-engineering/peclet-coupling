"""ResolvedCfdDem -- resolved (geometry-resolving) CFD-DEM.

Layer 4 of suite/docs/archive/ANALYTIC_SDF_GEOMETRY.md. Where `CfdDem` treats a grain as a point with a
drag closure, this driver makes each grain an ANALYTIC SDF INSTANCE in the flow solver's scene: the
fluid resolves the actual surface, no-slip is enforced on the moving wall by the cut-cell IBM
(Layer 3 rung 2), the projection carries the wall's own volume flux (rung 3), and the coupling is a hydrodynamic-load exchange (rung L4-R2) with no drag correlation anywhere in it:
by default the DISCRETE REACTION (route (b) of the design note's OPEN FOR REVIEW 1) -- the momentum
the fluid actually lost to each grain, exactly conservative -- with the reconstructed traction
integral available as force_method="traction" for diagnostics.

UNITS. The bridge is a PURE IDENTITY: dem's positions, quaternions, velocities and angular
velocities go straight into flow's scene, and the hydrodynamic force and torque come straight back,
because a flow solver built with `Solver(cells, extent=...)` holds its scene in the caller's own
physical coordinates and reports force and torque in the caller's units. There is no scale factor
anywhere in this file, and on a cell-unit solver (no extent) the same identity holds with lengths
in cells — which is what the pre-2026-09 driver silently assumed.

Python-composed, like `CfdDem` and for the same reason: dem and flow stay separate method codes and
nothing links them in C++. Per coupling step:

  1. pull dem state (positions / quaternions / velocities / angular velocities) and push it into
     flow's scene -- instance transforms plus rung-2 rigid-body motion;
  2. flow.rebuild_geometry() -- re-derive SDF, cut-cell overlay, apertures and pressure operator;
     the velocity and pressure fields survive it;
  3. flow.step();
  4. flow.hydro_force_torque_reaction() -> per-grain force (force_method="reaction", the
     default); add gravity/buoyancy; hand to dem;
  5. dem sub-steps at the DEM timestep, holding the fluid force constant.

ONE RANK. This driver is not parallel: it installs the grains its own rank holds, so with a
distributed flow or dem each rank would resolve different grains. The constructor raises RuntimeError
then; `CfdDem`, the unresolved driver, is the one that runs on many ranks. A simulation of its own on
every rank (a parameter study) is fine.

WEAK, EXPLICIT COUPLING (spec: L4-R3). The fluid force is lagged by one fluid step. That is the
documented v1; a strongly-coupled variant would iterate 3-5 inside the step.

FLOAT/DOUBLE BOUNDARY. dem carries float32 state, flow's scene is float64. The per-step instance
rebuild converts; "zero-copy" is not literal across that divide, and does not need to be -- the
instance array is a few hundred bytes per grain against a geometry rebuild measured in tens of ms.

HYDRODYNAMIC TORQUE (validated 2026-08-31). flow's reaction torque now carries the
transposed-stress wall term (flow `16e91ec`) and is GATED: a spinning sphere reproduces the exact
Stokes torque 8*pi*mu*a^3*Omega to +3.5/+2.4/+2.2% (converging with the aperture first moment),
and THIS loop with apply_torque=True decays a freely spinning sphere at 1.039x the same box's
calibrated rotational drag (rotation_gate.py part B). Before that term the torque was a structural
-31% -- the missing traction mu*(n x Omega) integrates to zero in the FORCE, which is why no
force-based gate ever saw it.

apply_torque stays **off by default** for one remaining reason: dem assigns a DEFAULT inverse
inertia unrelated to the grain's size, so handing a torque to a grain whose inertia was never set
spins it up at an arbitrary rate (the settling gate diverged to 1e+09 that way). Set the physical
principal inertia FIRST -- (2/5) m R^2 for a sphere, or `scene_particle`'s `inv_inertia_unit` --
then enable. The torque is computed and reported through `last_torque` either way.

The keyword arguments are CfdDem's words for the same concepts: `rho` (the fluid density),
`periodic=(bx, by, bz)` (per-axis, like every peclet `periodic=`), `move_particles`; the per-grain
results are the `last_force` / `last_torque` arrays (N,3), like CfdDem's `last_drag` / `last_slip`.
"""
import numpy as np

from . import _checks


class ResolvedCfdDem:
    """Resolved (geometry-resolving) CFD-DEM coupling of a `peclet.flow.Solver` scene and a
    `peclet.dem.Simulation` (see the module docstring for the physics: cut-cell IBM, the
    hydrodynamic-load exchange, the reaction-vs-traction force choice, and the torque
    validation/caveat). One rank only; `CfdDem` (unresolved) is the parallel driver.

    This docstring documents the constructor.

    Parameters
    ----------
    flow : peclet.flow.Solver
        The Eulerian fluid solver; each grain becomes an analytic sphere instance in its scene
        (`set_scene` / `set_solid_from_scene`). Units are a pure identity with `dem`: a solver built
        with `Solver(cells, extent=...)` couples in the caller's own physical coordinates, one built
        without `extent` couples in cells.
    dem : peclet.dem.Simulation
        The Lagrangian particle simulation. `dem.num_particles` fixes the grain count `self.n` for
        the life of this driver.
    radius : float
        The single sphere radius (> 0) shared by every grain (one `kSphere` node is installed for
        all instances), in the same length units as `flow`'s scene.
    mu : float
        Fluid dynamic viscosity (>= 0), in the caller's unit system (passed straight through to
        `flow`, with no conversion).
    rho : float
        Fluid density (> 0), in the same unit system as `mu`.
    fluid_dt : float
        The fluid time step (> 0), passed straight to `flow.set_dt`. DEM advances `dem_substeps`
        sub-steps of `fluid_dt / dem_substeps` per fluid step, holding the fluid force (and torque)
        constant over them.
    dem_substeps : int, default 20
        Number of DEM sub-steps per fluid step, >= 1.
    periodic : tuple of bool, default (True, True, True)
        Per-axis periodicity `(bx, by, bz)`. The flow scene supports only an all-periodic or an
        all-non-periodic box; a mixed triple raises `ValueError`.
    gravity : tuple of float, default (0.0, 0.0, 0.0)
        Physical acceleration (length/time^2 units, three finite values) used, together with
        `rho_p` and `buoyancy`, to add each grain's net gravitational/buoyant force to the
        hydrodynamic force before handing it to DEM.
    rho_p : float, optional
        Particle density (> 0, the units of `rho`). If `None` (the default), no gravity/buoyancy
        force is added by this driver -- only the hydrodynamic force/torque is passed to DEM.
    move_particles : bool, default True
        If `False`, the scene is installed once at construction and never rebuilt or moved, and DEM
        is never stepped or given forces/torques; only the (static) hydrodynamic load is computed
        each `step()`.
    buoyancy : bool, default True
        Whether this driver supplies the buoyancy. If `True` and `rho_p` is given, the net weight
        `(rho_p - rho) * V * gravity` is added: right for a fluid WITHOUT gravity in its equations
        (the usual periodic box), whose pressure has no hydrostatic part. If `False` and `rho_p` is
        given, the full weight `rho_p * V * gravity` is added: right when the fluid carries gravity
        (e.g. as a body force `rho * gravity` in a closed tank), because the hydrodynamic force then
        already contains the buoyancy and `True` would count it twice.
    apply_torque : bool, default False
        If `True`, the reaction torque is also handed to DEM (`set_external_torques`). Off by
        default because DEM assigns a default inverse inertia unrelated to a grain's physical size,
        and handing it a torque before its physical principal inertia is set can spin it up without
        bound. `last_torque` is computed and stored either way.
    force_method : {"reaction", "traction"}, default "reaction"
        `"reaction"` uses the discrete momentum-reaction force (`flow.hydro_force_torque_reaction()`),
        exactly conservative. `"traction"` uses the reconstructed surface-traction integral
        (`flow.diagnostics.hydro_force_torque_traction()`), kept as a diagnostic; it under-reads
        the drag by a measured, resolution-independent ~30 % (traction / reaction 0.685-0.730),
        and its torque by 28-41 %.

    Raises
    ------
    ValueError
        If `periodic` is a mixed triple, `force_method` is not `"reaction"` or `"traction"`, or an
        argument is outside the range stated above.
    TypeError
        If `periodic` is not a 3-sequence of bool, `flow`/`dem` is not a solver/simulation, or a
        number or flag has the wrong kind (a string flag is refused).
    RuntimeError
        If `flow` or `dem` is distributed over MPI ranks: this driver has no parallel form, `CfdDem`
        has.
    """

    @_checks.arguments(_checks.resolved_cfd_dem)  # every argument as passed, before any conversion
    def __init__(self, flow, dem, *, radius, mu, rho, fluid_dt, dem_substeps=20,
                 periodic=(True, True, True), gravity=(0.0, 0.0, 0.0), rho_p=None,
                 move_particles=True, buoyancy=True, apply_torque=False,
                 force_method="reaction"):
        _checks.undistributed("ResolvedCfdDem", flow, dem)
        self.flow = flow
        self.dem = dem
        self.mu = float(mu)
        self.rho = float(rho)
        self.fluid_dt = float(fluid_dt)
        self.dem_substeps = int(dem_substeps)
        self.dt_dem = self.fluid_dt / self.dem_substeps
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.move_particles = bool(move_particles)
        self.buoyancy = bool(buoyancy)
        self.radius = float(radius)
        self.rho_p = float(rho_p) if rho_p is not None else None
        # Per-axis flags, the suite's `periodic=` spelling. The flow scene's periodic images are
        # all-or-nothing today (set_scene(periodic=bool) takes the min-image over the whole box),
        # so a mixed triple has no faithful realisation and is refused rather than approximated.
        if isinstance(periodic, bool) or len(periodic) != 3:
            raise TypeError("periodic must be a 3-sequence of bools (bx, by, bz), like CfdDem's")
        self.periodic = tuple(bool(p) for p in periodic)
        if any(self.periodic) and not all(self.periodic):
            raise ValueError(
                f"ResolvedCfdDem: periodic={self.periodic} is mixed; the flow scene supports only "
                "an all-periodic or a non-periodic box (set_scene periodic images are per box).")
        # Hand the reaction TORQUE to dem as well as the force (dem R2, set_external_torques).
        # The torque is VALIDATED (rotating-sphere + spin-decay gates, see the class docstring);
        # off by default only because dem's default inverse inertia is not the grain's -- set a
        # physical principal inertia first, then enable.
        self.apply_torque = bool(apply_torque)
        # "reaction" (default): the discrete-reaction force -- exactly conservative (the momentum
        # the fluid lost IS the momentum the grain gains) and as accurate as the flow solution it
        # sustains. "traction": the reconstructed surface integral, kept as a diagnostic; it
        # under-reads the drag by a resolution-independent ~29% (measured), which in this loop
        # shows up as a total-momentum leak. See suite/docs/archive/ANALYTIC_SDF_GEOMETRY.md OPEN FOR
        # REVIEW 1.
        if force_method not in ("reaction", "traction"):
            raise ValueError("force_method must be 'reaction' or 'traction'")
        self.force_method = force_method
        self.n = int(dem.num_particles)
        self.last_force = np.zeros((self.n, 3))
        """The hydrodynamic force on each grain from the most recent `step()`: a NumPy array of
        shape `(n, 3)`, in the caller's physical force units (a pure identity with `flow`'s own
        units). `force_method="reaction"` (default): the exactly momentum-conservative discrete
        reaction. `force_method="traction"`: the reconstructed surface-traction integral, which
        under-reads the drag by a measured ~29%. Contains the buoyancy only when the fluid carries
        gravity; what `rho_p` / `buoyancy` add goes to a local copy handed to DEM and is not
        reflected back here. Zero before the first `step()`; reflects only the most recent step."""
        self.last_torque = np.zeros((self.n, 3))
        """The hydrodynamic reaction torque on each grain from the most recent `step()`: a NumPy
        array of shape `(n, 3)`, world-frame, in the caller's physical torque units. Always computed
        and stored regardless of `apply_torque`; only actually handed to DEM
        (`set_external_torques`) when `apply_torque=True`, and only physically meaningful once each
        grain's true principal inertia has been set in DEM (see `apply_torque`). Zero before the
        first `step()`; reflects only the most recent step."""
        flow.set_dt(self.fluid_dt)
        dem.set_dt(self.dt_dem)   # the sub-steps below run on this stored dt (dem 1.0.0: no stepper takes dt)
        self._install_scene()

    # --- L4-R1: the dem -> scene bridge --------------------------------------------------------
    _KN_R, _KI_I, _KI_R = 16, 2, 17

    def _install_scene(self):
        """One kSphere node, one instance per grain. Spheres first, per the spec; a shaped grain is
        the same bridge with the grain's own node tree in place of the sphere leaf."""
        node_ints = np.array([1, -1, -1], dtype=np.int32)          # kSphere
        node_reals = np.zeros(self._KN_R)
        node_reals[0] = self.radius
        node_reals[14] = 1.0                                       # quaternion w
        node_reals[15] = 1.0                                       # scale
        ii, ir = self._instance_arrays()
        self.flow.set_scene(node_ints, node_reals, ii.ravel(), ir.ravel(),
                            periodic=all(self.periodic))
        self._push_motion()
        self.flow.set_solid_from_scene(True)

    def _instance_arrays(self):
        pos = np.asarray(self.dem.get_positions(), dtype=np.float64)
        quat = np.asarray(self.dem.get_quaternions(), dtype=np.float64)
        ii = np.zeros((self.n, self._KI_I), dtype=np.int32)
        ir = np.zeros((self.n, self._KI_R))
        ii[:, 0] = 0        # shapeRoot
        ii[:, 1] = -1       # materialId
        ir[:, 0:3] = pos[:, 0:3]
        ir[:, 3:7] = quat[:, 0:4]   # (x,y,z,w)
        ir[:, 7] = 1.0              # scale
        return ii, ir

    def _push_motion(self):
        """Instance transforms + rigid-body velocities, straight from dem state."""
        pos = np.asarray(self.dem.get_positions(), dtype=np.float64)
        quat = np.asarray(self.dem.get_quaternions(), dtype=np.float64)
        vel = np.asarray(self.dem.get_velocities(), dtype=np.float64)
        omg = np.asarray(self.dem.get_angular_velocities(), dtype=np.float64)
        for i in range(self.n):
            self.flow.set_instance_transform(i, pos[i, 0:3].tolist(), quat[i, 0:4].tolist())
            self.flow.set_instance_motion(i, lin_vel=vel[i, 0:3].tolist(),
                                          ang_vel=omg[i, 0:3].tolist())

    # --- L4-R3: the motion loop ----------------------------------------------------------------
    def step(self):
        """Advance the coupled system by one fluid time step `fluid_dt`.

        If `move_particles`, first pushes DEM's current positions/quaternions/velocities/angular
        velocities into the flow scene and rebuilds the cut-cell geometry (`flow.rebuild_geometry()`
        -- the velocity and pressure fields survive it). Then advances the fluid one step and reads
        back the per-grain hydrodynamic load according to `force_method`, lagged by this one fluid
        step (weak, explicit coupling): `last_force` and `last_torque` are always set;
        `last_force_pressure` / `last_force_viscous` are set only when `force_method="traction"`
        (`None` otherwise).

        If `move_particles` is `False`, returns after computing the load -- DEM is never stepped and
        receives no forces. Otherwise, the particles' net gravity/buoyancy is added to a copy of the
        hydrodynamic force (see `buoyancy` / `rho_p`), the result is written to DEM's external force
        buffer, the reaction torque is written to DEM's external torque buffer if `apply_torque`,
        and DEM advances `dem_substeps` sub-steps at the sub-step `dt` set in `__init__`, holding
        the applied force/torque constant over them.

        Takes no arguments and returns nothing; results are read back from `last_force`,
        `last_torque`, and, in traction mode, `last_force_pressure` / `last_force_viscous`. Raises
        RuntimeError if DEM is to move under its gravity with 0 velocity iterations
        (`dem.set_solver_iterations`).
        """
        if self.move_particles:
            _checks.velocity_solve("ResolvedCfdDem", self.dem)
            self._push_motion()
            self.flow.rebuild_geometry()
        self.flow.step()
        if self.force_method == "reaction":
            ft = np.asarray(self.flow.hydro_force_torque_reaction())   # (2, n, 3): F, tau
            self.last_force = np.array(ft[0][: self.n], dtype=np.float64)
            self.last_torque = np.array(ft[1][: self.n], dtype=np.float64)
            self.last_force_pressure = None   # the reaction has no pressure/viscous split
            self.last_force_viscous = None
        else:
            # (4, n, 3): F, tau, F_p, F_visc. flow's diagnostic name since 2026-09-30; the old
            # public `hydro_force_torque()` returns the same array but is deprecated (it warns).
            # flow <= 1.2.0 has no `diagnostics` namespace; its hydro_force_torque() is the same
            # traction array, so fall back to it rather than break against the released wheel.
            diag = getattr(self.flow, "diagnostics", None)
            ft = np.asarray(diag.hydro_force_torque_traction() if diag is not None
                            else self.flow.hydro_force_torque())
            self.last_force = np.array(ft[0][: self.n], dtype=np.float64)
            self.last_torque = np.array(ft[1][: self.n], dtype=np.float64)
            self.last_force_pressure = np.array(ft[2][: self.n], dtype=np.float64)
            self.last_force_viscous = np.array(ft[3][: self.n], dtype=np.float64)
        if not self.move_particles:
            return
        F = self.last_force.copy()
        if self.buoyancy and self.rho_p is not None:
            # For a fluid WITHOUT gravity in its equations (the usual periodic set-up): its pressure
            # has no hydrostatic part, so the hydrodynamic force lacks the buoyancy and the net
            # weight (rho_p - rho) V g is added here. When the fluid carries gravity, the
            # hydrodynamic force already contains the buoyancy -rho V g, and only the weight
            # rho_p V g is due: buoyancy=False selects that.
            V = 4.0 / 3.0 * np.pi * self.radius**3
            F += (self.rho_p - self.rho) * V * self.gravity
        elif self.rho_p is not None:
            V = 4.0 / 3.0 * np.pi * self.radius**3
            F += self.rho_p * V * self.gravity
        self.dem.set_external_forces(np.ascontiguousarray(F, dtype=np.float32))
        if self.apply_torque:
            # World-frame torque; dem rotates it into the body frame in the predictor. Held
            # constant over the sub-steps, exactly like the force.
            self.dem.set_external_torques(
                np.ascontiguousarray(self.last_torque, dtype=np.float32))
        # dem 1.0.0: the sub-step count is the argument and the time step comes from set_dt (called
        # in __init__). The dynamics-free relaxation move is a separate method, `relax(n)`, so a
        # step() here can no longer silently degrade into overlap removal with frozen particles.
        self.dem.step(self.dem_substeps)
