"""CfdDem — unresolved point-particle CFD-DEM driver.

Composes a peclet.flow.Solver (the Eulerian fluid) and a peclet.dem.Simulation (Lagrangian
particles). BOTH LIVE IN THE SAME PHYSICAL COORDINATES: the driver takes the cell size and the lower
corner from the flow solver itself (`flow.spacing` / `flow.origin`), so a solver built with
`Solver(cells, extent=...)` couples to a DEM stated in metres with no conversion anywhere, and a
solver built the old way (no extent) keeps the historical cell units — spacing 1, origin 0, cell i
centred at i + 1/2 — bit for bit. Each fluid step:

  1. deposit particle volumes -> void fraction eps (trilinear, periodic-folded);
  2. gather the fluid velocity + eps at each particle, evaluate the drag law -> per-particle drag
     force F, and scatter the reaction -F/Vcell onto the fluid body-force fields (momentum feedback);
  3. apply F to the particles and advance dem `dem_substeps` sub-steps (drag held constant);
  4. advance the fluid one step (its momentum RHS now carries the feedback).

The grid fields are touched zero-copy through flow.diagnostics.field_view(...); the particle drag is
round-tripped through the dem host API (set_external_forces). Periodic ghost handling (fold for
deposits, fill for reads) is done here in NumPy on the padded (ex,ey,ez) buffers.
"""
import numpy as np

from . import _checks

# The particle weight of the combined CFD + DEM cost field, 1 + gamma x (particles in the cell): the
# default of rebalance(gamma) and the value the construction-time co-rebalance uses. Calibrating it
# against measured per-cell costs is deferred (user decision, 2026-09-25).
_GAMMA = 1.0


_FACE_VELOCITY = ("u", "v", "w")                  # flow's fields
_CELL_VELOCITY = ("u_cell", "v_cell", "w_cell")   # the driver's, registered in flow under MPI


def _sl(axis, idx):
    s = [slice(None), slice(None), slice(None)]
    s[axis] = idx
    return tuple(s)


class CfdDem:
    """Unresolved point-particle CFD-DEM coupling of a `peclet.flow.Solver` and a
    `peclet.dem.Simulation` (see the module docstring for the physics and the per-step algorithm).

    This docstring documents the constructor.

    Parameters
    ----------
    flow : peclet.flow.Solver
        The Eulerian fluid solver. Its cell size and lower corner (`flow.spacing` / `flow.origin`)
        fix the physical units of the whole coupling: a solver built with `Solver(cells,
        extent=...)` couples in physical units, one built without `extent` couples in the
        historical cell units (spacing 1, origin 0). `flow.spacing` must be isotropic (equal on all
        three axes) -- an anisotropic solver raises `ValueError` at construction, because an
        unresolved particle's drag law needs one length scale.
    dem : peclet.dem.Simulation
        The Lagrangian particle simulation; `dem.num_particles` is this rank's OWNED particle count
        under MPI.
    fluid_dt : float
        The fluid time step, > 0, in the flow solver's own units (physical time if `flow` was built
        with `extent=`, otherwise cell time). DEM advances `dem_substeps` sub-steps of
        `fluid_dt / dem_substeps` each, holding the drag constant over them.
    mu : float
        Fluid dynamic viscosity, > 0 (the drag laws divide by it), in the caller's consistent unit
        system (the same system `flow` itself uses).
    rho : float
        Fluid density, > 0, in the same unit system as `mu`.
    radius : float or array_like
        Particle radius, > 0: a scalar (every particle shares it) or a per-particle array of shape
        `(N,)`, `N = dem.num_particles`, in the same physical length units as `flow.spacing`.
        Multi-rank, a per-particle radius must be dem's own (proportional to `dem.get_scales()`,
        the per-particle size dem carries through a migration): after every migration the driver
        takes the radii of the particles this rank now owns from dem, and a co-rebalance with
        radii that are not dem's raises `ValueError`.
    drag : str, default "schiller_naumann"
        The drag law: one of `"stokes"`, `"schiller_naumann"`, `"ergun"`, `"di_felice"`,
        `"wen_yu"`, `"gidaspow"`, `"beetstra"`, `"tang"`.
    dem_substeps : int, default 20
        Number of DEM sub-steps per fluid step, >= 1.
    eps_min : float, default 0.05
        Void-fraction floor, in (0, 1) (dimensionless): a division guard for the 1/eps factors
        (drag closures, the porous projection), not a physical packing limit -- the minimum
        voidage depends on particle shape and size distribution, so the floor must not clamp real
        voidage. A trilinear deposit on cells of about one particle diameter is noisy and can drive
        a cell's eps towards 0; use `smooth_length` (~1.5 d_p) to make eps a proper volume average.
    smooth_length : float, default 0.0
        Physical width of the void-fraction (porosity) diffusion filter; `0.0` disables smoothing.
        A warning is raised if it is left too small relative to the particle diameter and the
        fluid cell (see the source for the threshold).
    periodic : tuple of bool, default (True, True, True)
        Per-axis periodicity, used when folding/filling the deposit and reaction-force ghost
        layers.
    move_particles : bool, default True
        If `False`, the bed is fixed: DEM dynamics are skipped and only the fluid is
        stepped/coupled.
    implicit_drag : bool, default True
        If `True`, drag enters the fluid momentum equation's diagonal (`flow.enable_drag()`) --
        stable for stiff (dense) beds. If `False`, drag is applied as an explicit fluid reaction
        force (`flow.enable_cell_force()`).
    porous : bool, default True
        If `True` (the suite default), the void fraction enters the volume-averaged fluid
        continuity and momentum equations, `d(eps)/dt + div(eps u) = 0`, not only the drag closure.
        `porous=False` solves plain incompressible Navier-Stokes with `eps` only in the drag term --
        a cheaper approximation for dilute/steady beds, not a faithful CFD-DEM and never for a
        published comparison.
    advection : bool, default True
        If `True`, gas convection is on (implicit first-order-upwind plus explicit
        deferred-correction TVD). If `False`, the gas is Stokes-like: drag, viscous and pressure
        terms only, with no inertia.
    gravity : tuple of float, default (0.0, 0.0, 0.0)
        Constant physical acceleration (length/time^2 units, three finite values) applied to the
        particles every DEM sub-step, and used by the stiff-safe drag cap's gravity-exact
        correction.

    Raises
    ------
    ValueError
        If `flow.spacing` is anisotropic, or an argument is outside the range stated above; or if
        `porous` is `True` and `flow` holds an immersed body set without the cut-cell pressure operator
        (`set_solid(phi)`): set it with `set_solid(phi, True)`.
    TypeError
        If `flow`/`dem` is not a solver/simulation, a number or flag has the wrong kind (a string
        flag is refused: `bool("no")` is True), or `periodic`/`gravity` is not a 3-sequence.
    """

    @_checks.arguments(_checks.cfd_dem)  # every argument as passed, before any conversion
    def __init__(self, flow, dem, *, fluid_dt, mu, rho, radius, drag="schiller_naumann",
                 dem_substeps=20, eps_min=0.05, smooth_length=0.0,
                 periodic=(True, True, True),
                 move_particles=True, implicit_drag=True, porous=True, advection=True,
                 gravity=(0.0, 0.0, 0.0)):
        from . import (_coupling, DRAG_STOKES, DRAG_SCHILLER_NAUMANN, DRAG_ERGUN, DRAG_DI_FELICE,
                       DRAG_WEN_YU, DRAG_GIDASPOW, DRAG_BEETSTRA, DRAG_TANG)
        self._c = _coupling
        self.flow = flow
        self.dem = dem
        # peclet.flow 1.0.0 (QUALITY_PLAN F): field_view/exchange_field(_add)/rebalance_by_weights
        # moved to the developer tier, `Solver.diagnostics` -- a property holding a reference to
        # this solver, so caching it once here is equivalent to calling flow.diagnostics each time.
        self._diag = flow.diagnostics
        # THE UNIT LAYER (suite/docs/PHYSICAL_UNITS_PLAN.md §3.2). The flow solver computes on the
        # UNIT LATTICE and folds the metric into constants at its own API boundary — but the arrays
        # this driver reaches through the RAW field registry (diagnostics.field_view: u/v/w, force_*,
        # drag_beta) are the internal ones, not the converted get_u/get_p. So the driver poses the
        # WHOLE coupling in the solver's internal units: particle positions become index
        # coordinates, velocities index velocities, mu/rho/gravity/dt the solver's own, and the
        # per-particle drag force comes back to the caller's units before it reaches dem. On a
        # cell-unit solver every factor below is exactly 1.0, `_u_id` is True, and the zero-copy
        # views are handed through untouched — bit for bit the pre-refactor driver.
        us = flow.unit_scales
        self._us = us
        self._u_id = bool(us["identity"])
        self._k_len = float(us["length_to_internal"])          # physical length -> cells
        self._k_vel = float(us["velocity_to_internal"][0])     # isotropic in Phase 1
        self._k_time = float(us["time_to_internal"])
        self._k_mass = float(us["rho_ref"]) * float(us["h_ref"]) ** 3   # physical mass -> internal
        self._k_acc = float(us["t_ref"]) ** 2 / float(us["h_ref"])      # acceleration -> internal
        self._k_force_out = float(us["force_to_physical"])     # internal total force -> physical
        # The cell size comes from the fluid solver, never from the caller: `flow.spacing` is 1 on a
        # cell-unit solver and extent/cells on a physical one. (The pre-1.0 `h=` override is gone.)
        h = [float(v) for v in flow.spacing]
        if max(abs(v - h[0]) for v in h) > 1e-12 * abs(h[0]):
            raise ValueError(
                "CfdDem: the flow solver's spacing is {} — anisotropic cells. The SOLVER "
                "admits them (physical-domains Phases 2-3); this driver does not, and the "
                "reason is the particle model, not the map: an unresolved CFD-DEM particle "
                "has ONE radius and the drag law needs ONE Reynolds number, so posing the "
                "coupling on a box cell has no single length scale to reduce them to. Use a "
                "cubic mesh for the fluid the particles see.".format(h))
        # The three spacings, in the caller's units. They are equal today (the guard above
        # enforces it) and the code below is nevertheless written per axis, so that everything
        # that does NOT depend on the particle model — the porosity filter, the cell volume — is
        # already right on the day the guard lifts, and its isotropic branch is what runs now.
        self.hvec = (h[0], h[1], h[2])
        self.h = h[0]
        self.inv_vcell = 1.0 / (h[0] * h[1] * h[2])   # PHYSICAL 1/cell-volume (diagnostics)
        # The kernels run in the solver's internal units (see THE UNIT LAYER above): a cell's index
        # volume is 1, mu and rho are the solver's own, gravity is an index acceleration and the
        # exchange interval an index time. All five are today's numbers on the cell-unit path.
        self._inv_vcell_i = 1.0
        # Backend: the coupling kernels run on flow's Kokkos execution space. On a GPU build the
        # arrays they touch must be device-resident, so we array-program through CuPy (device) or
        # NumPy (host); grid fields + particle state are taken zero-copy via DLPack.
        import peclet.flow as _flowmod
        _es = str(_flowmod.execution_space).lower()
        self.device = "cuda" in _es or "hip" in _es
        if self.device:
            import cupy as _xp
        else:
            import numpy as _xp
        self.xp = _xp
        self.mu = float(mu)
        self.rho = float(rho)
        self.fluid_dt = float(fluid_dt)
        self._mu_i = self.mu * float(self._us["viscosity_to_internal"])
        self._rho_i = self.rho * float(self._us["density_to_internal"])
        self.dem_substeps = int(dem_substeps)
        self.dt_dem = self.fluid_dt / self.dem_substeps
        # Void-fraction floor (default 0.05): a division guard for the 1/eps factors, NOT a packing
        # limit (user decision 2026-10-08). The minimum physical voidage depends on particle shape
        # and size distribution, so a floor at a "random close packing" value would cap the drag of
        # dense non-spherical or polydisperse beds. Deposit noise at h ~ d_p is handled by
        # smooth_length, not by the floor. (History: 0.4 under-predicted dense-bed drag ~3x; 0.25,
        # 2026-07-16 .. 10-08, assumed a sphere-mixture packing limit.)
        self.eps_min = float(eps_min)
        # ---- POROSITY SMOOTHING: the filter width is a PHYSICAL LENGTH ------------------------
        #
        # MFIX's DES_DIFFUSE_WIDTH and Capecelatro & Desjardins' (2013) two-stage diffusion both
        # define the volume filter by ONE physical width `delta_f`, set from the particle diameter
        # (`delta_f >> d_p` is what justifies the point-particle approximation at all); the
        # published generalisation of the method to unstructured/anisotropic meshes keeps exactly
        # that invariant — the result converges to a Gaussian of the PRESCRIBED `delta_f` under
        # mesh refinement. So `smooth_length` is a length in the caller's units (0 = no filter);
        # the pre-1.0 `smooth_width` (cells of the finest axis) is gone. Internally the width in
        # cells of the finest axis, `smooth_length / min_a h_a`, is what the cubic-mesh formula
        # below takes — on a cubic grid that is the old `smooth_width` exactly.
        hv = self.hvec
        hmin, hmax = min(hv), max(hv)
        self.smooth_length = float(smooth_length)
        self._smooth_cells = self.smooth_length / hmin
        # `n` sweeps of the explicit Laplacian with coefficient `alpha_a` give a Gaussian of
        # variance `sigma_a^2 = 2 alpha_a n h_a^2` along axis `a`. Equal PHYSICAL sigma on every
        # axis therefore needs `alpha_a = C/h_a^2`, and explicit-diffusion stability
        # (`sum_a 2 alpha_a <= 1`) caps `C = 1/(2 sum_a 1/h_a^2)`. Taking that cap:
        #
        #     sigma^2 = 2 C n     =>     n = sigma^2 * sum_a 1/h_a^2
        #
        # On a CUBIC grid `sum_a 1/h_a^2 = 3/h^2`, so `C = h^2/6`, every `alpha_a` is 1/6 and
        # `n = 3 (sigma/h)^2` — the previous formula, term for term. The isotropic branch below
        # is therefore taken verbatim (a literal 1/6, not a division that merely evaluates to it),
        # which is what keeps a cubic run bit-identical.
        if hv[0] == hv[1] == hv[2]:
            self._smooth_alpha = (1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0)
            self._smooth_ayz = (-1.0, -1.0)   # the kernel's "same as alpha" sentinel: no division
            nsig = self._smooth_cells ** 2 / (2.0 * self._smooth_alpha[0])   # today's expression
        else:
            inv2 = sum(1.0 / (x * x) for x in hv)
            C = 1.0 / (2.0 * inv2)
            self._smooth_alpha = tuple(C / (x * x) for x in hv)
            self._smooth_ayz = self._smooth_alpha[1:]
            nsig = self.smooth_length ** 2 * inv2
        self._smooth_sweeps = max(1, int(round(nsig))) if self.smooth_length > 0.0 else 0
        # Volume-averaging validity: eps must be smooth over >~ the particle scale. With cells not
        # much larger than d_p the raw trilinear deposit is not a proper volume filter — smooth it.
        # Both comparisons are between PHYSICAL lengths: the coarsest cell against d_p (the
        # coarsest axis is where the volume average is worst) and the realised filter width
        # against d_p, which is the condition the literature actually states.
        if np.isscalar(radius):
            dp = 2.0 * float(radius)
            if hmax < 3.0 * dp and self.smooth_length < 1.5 * dp:
                import warnings
                warnings.warn(
                    f"CfdDem: the coarsest cell h={hmax:g} is < 3 particle diameters and the "
                    f"filter width smooth_length={self.smooth_length:g} is below ~1.5 d_p "
                    f"({1.5 * dp:g}) — the deposited void fraction is not a proper volume average "
                    f"at this resolution. Set smooth_length >~ {1.5 * dp:g} (a physical length).")
        self.move_particles = bool(move_particles)  # False: fixed bed — skip DEM dynamics entirely
        self.implicit_drag = bool(implicit_drag)    # beta on the fluid diagonal (stable for stiff beds)
        # Volume-averaged continuity d(eps)/dt+div(eps u)=0 (proper unresolved CFD-DEM) — the DEFAULT:
        # porosity must enter the volume-averaged Navier-Stokes equations, not just the drag closure.
        # (MFIX-Exa likewise advects with the superficial velocity and projects div(eps u)=0; its
        # d(eps)/dt constraint term is optional/"under development" — ours keeps it.) porous=False
        # solves plain incompressible NS (eps only in the drag): a cheaper approximation for
        # dilute/steady beds, not a faithful CFD-DEM.
        self.porous = bool(porous)
        # Constant external acceleration dem applies per substep (its set_gravity vector; dem has
        # no getter, so pass it here too). Feeds the stiff-safe drag cap's gravity-exact correction
        # F -= m g (1 - beta_eff/beta), which restores the physical steady-state slip m g / beta.
        self.gravity = tuple(float(c) for c in gravity)
        self.periodic = tuple(bool(p) for p in periodic)
        self.drag_kind = {"stokes": DRAG_STOKES, "schiller_naumann": DRAG_SCHILLER_NAUMANN,
                          "ergun": DRAG_ERGUN, "di_felice": DRAG_DI_FELICE,
                          "wen_yu": DRAG_WEN_YU, "gidaspow": DRAG_GIDASPOW,
                          "beetstra": DRAG_BEETSTRA, "tang": DRAG_TANG}[drag]

        self.g = flow.ghost_width()

        # Multi-rank co-decomposition. When flow runs distributed each rank couples its LOCAL block:
        # the deposit origin is shifted by the block origin (so particles in GLOBAL coordinates land
        # in the local block) and cross-rank + periodic ghost deposits are folded with the reverse
        # (add-reduce) halo instead of the NumPy periodic fold. Detected from the flow MPI module +
        # world size (an unusable mpi4py on more than one rank raises); single-rank keeps the
        # validated NumPy fold/fill path byte-for-byte.
        ranks = _checks.num_ranks("CfdDem", flow)
        self.mpi = ranks > 1
        # Before anything changes in flow: porous=True on a flow without the operator that it needs (below).
        all_fluid = self.porous and _checks.porous_geometry("CfdDem", flow, ranks)
        self._org = [float(v) for v in getattr(flow, "origin", (0.0, 0.0, 0.0))]
        gnx, gny, gnz = flow.global_cells if self.mpi else tuple(flow.cells)
        self.gnx, self.gny, self.gnz = gnx, gny, gnz
        self._adopt_flow_block()
        # The CURRENT shared decomposition, as an x-fastest per-cell weight field. Uniform until the
        # co-rebalance at the end of construction (moving runs) replaces it by the combined cost
        # field; rebalance() overwrites it again. dem is migrated onto this each moving step so its
        # ownership tracks flow's grid partition (the deposit stays in-block). None single-rank.
        self._weights = np.ones(gnx * gny * gnz, dtype=np.float64) if self.mpi else None
        # ... and its ALIGNMENT: every block boundary on a multiple of this many cells. flow picks it
        # in rebalance_by_weights (for its pressure multigrid) and returns it; dem must build its
        # partition from the same weights AND this alignment, or the two own different blocks. 1
        # until the first rebalance (the plain weighted ORB of uniform weights).
        self._align = 1
        # The co-location assertion runs after every co-rebalance (construction included) and once
        # more after the first moving step's migration, a safety net: that step migrates dem onto
        # self._weights/self._align, which must still be flow's partition.
        self._first_step_checked = False

        xp = self.xp
        self._allocate_fields()
        if self.porous:
            # The porous projection lives on the cut-cell pressure operator (eps-weighted
            # coefficients ride the openness rails). A domain-BC-only box (no set_solid /
            # set_pressure_geometry) has no such operator, and flow would silently solve plain
            # div(u)=0 — the gas never accelerates to the interstitial velocity in the bed and the
            # drag is far too weak to fluidize. Auto-install an all-fluid geometry in that case
            # (flow's project() now also throws rather than silently degrade). An immersed body
            # without that operator was refused above: this geometry would erase it.
            if all_fluid:
                allfluid = np.full((self.nx, self.ny, self.nz), 1e6, dtype=np.float64)
                flow.set_pressure_geometry(allfluid.flatten(order="F"))
            flow.set_porous_continuity(True)  # projection enforces d(eps)/dt + div(eps u) = 0
        # Gas convection ON by default: fully-implicit FOU operator + explicit deferred-correction
        # TVD (unconditionally stable at the large coupled dt on both the periodic and domain-BC
        # paths). Without it the gas momentum has no inertia and freeboard velocities overshoot.
        # advection=False restores a Stokes-like (drag+viscous+pressure only) gas -- set
        # explicitly: flow's own default is ON since its 2026-10-23 behaviour change.
        flow.set_advection(bool(advection))
        if advection:
            flow.set_implicit_advection(True)

        if self.implicit_drag:
            flow.enable_drag()  # drag_beta on the momentum diagonal + force_* (beta*u_p) in the RHS
        else:
            flow.enable_cell_force()  # explicit reaction force in force_x/y/z
        self.dem.set_dt(self.dt_dem)
        N = dem.num_particles  # this rank's OWNED count under MPI
        self._N = N
        # Radii, like every other length here, are handed to the kernels in CELLS.
        kl = self._k_len
        self._radius0 = float(radius) * kl if np.isscalar(radius) else None
        self._rad = (xp.full(N, float(radius) * kl, dtype=xp.float32) if np.isscalar(radius)
                     else xp.asarray(np.ascontiguousarray(np.asarray(radius) * kl,
                                                          dtype=np.float32)))
        # A per-particle radius must follow its particle through every migration. dem carries
        # each particle's size as its scale (world radius = scale x global_scale x base radius,
        # migrated with the particle), so multi-rank the driver keeps only the one constant
        # radius/scale, in cells, and re-derives the owned radii from dem after each migration
        # (_follow_radii) -- never a parallel array that a migration would leave behind.
        self._rad_per_scale = (self._radius_per_scale(radius)
                               if self.mpi and self._radius0 is None else None)
        self._fdrag = xp.zeros((N, 3), dtype=xp.float32)
        self._ufluid = xp.zeros((N, 3), dtype=xp.float32)
        self._last_slip = None
        self.last_eps = None
        # ONE PARTITION FROM CONSTRUCTION ON (user decision, 2026-09-25): a moving multi-rank run
        # moves both codes onto the weighted ORB of the combined CFD + DEM cost now, through the
        # same path as rebalance(). Before this, flow owned its init_mpi partition (splits snapped
        # to powers of two) and dem the equal-cell ORB -- different blocks on a non-power-of-two
        # grid (48^3 at np = 4: 32|16 vs 24|24), so particles were deposited into cells their rank
        # does not own. A fixed bed (move_particles=False) never migrates dem, so its particles stay
        # where the caller put them -- in flow's init_mpi block -- and flow must stay there too;
        # rebalance() remains available when its dem is distributed.
        if self.mpi and self.move_particles:
            self._corebalance(_GAMMA, "construction")

    def _allocate_fields(self):
        """The driver's grid fields: registered in flow where flow or its halo exchange reads them, padded
        scratch of its own otherwise."""
        # deposit / void-fraction buffers. Under MPI they are REGISTERED flow fields (so the halo can
        # fold ghost deposits + fill ghosts); single-rank they are standalone padded scratch.
        flow, xp = self.flow, self.xp
        # eps must live in a REGISTERED flow field when the halo needs it (MPI) or the flow reads it
        # for the porous continuity; otherwise a standalone padded scratch is enough.
        self._eps_is_field = self.mpi or self.porous
        if self._eps_is_field:
            flow.add_field("solidvol")
            flow.add_field("eps")
        else:
            self._solidvol = xp.zeros((self.ex, self.ey, self.ez), dtype=xp.float64, order="F")
            self._eps = xp.ones((self.ex, self.ey, self.ez), dtype=xp.float64, order="F")
        # The gas velocity at the cell centers, which the drag gathers (_update_cell_velocity).
        self._staggered = _checks.velocity_on_faces("CfdDem", flow)
        if self.mpi:
            for name in _CELL_VELOCITY:
                flow.add_field(name)
        else:
            self._ucell = [xp.zeros((self.ex, self.ey, self.ez), dtype=xp.float64, order="F")
                           for _ in range(3)]

    def _adopt_flow_block(self):
        """Take this rank's block -- origin, local extents and the smoothing's open faces -- from
        flow's CURRENT partition. Run at construction and after every co-rebalance, so nothing
        derived from the block can outlive the partition it was computed on."""
        flow = self.flow
        bo = flow.block_origin() if self.mpi else (0, 0, 0)
        self._setBlockOrigin(bo)
        nx, ny, nz = flow.cells  # LOCAL block dims under MPI
        self.nx, self.ny, self.nz = nx, ny, nz
        self._outer_faces = False  # flow may not have written the outer faces of this block yet
        self.ex, self.ey, self.ez = nx + 2 * self.g, ny + 2 * self.g, nz + 2 * self.g
        # Smoothing under MPI: a local block face that is an INTERIOR rank boundary is not a wall —
        # the diffusion sweep must read the halo ghost there (bit set), while faces on the GLOBAL
        # domain boundary keep the validated single-rank zero-flux closed-box behaviour (bit clear,
        # also on periodic axes, matching the single-rank path byte-for-byte). The sweep loop in
        # update_void_fraction halo-refreshes solidvol before every sweep, so multi-rank smoothing
        # reproduces the single-rank arithmetic exactly.
        self._smooth_open = 0
        if self.mpi:
            lo = (bo[0], bo[1], bo[2])
            dims = (nx, ny, nz)
            gdims = (self.gnx, self.gny, self.gnz)
            for a in range(3):
                if lo[a] > 0:
                    self._smooth_open |= 1 << (2 * a)
                if lo[a] + dims[a] < gdims[a]:
                    self._smooth_open |= 1 << (2 * a + 1)

    def _setBlockOrigin(self, bo):
        """This block's physical lower corner, and the same offset in CELLS (which the domain-ghost
        fold/fill index with). Kept together so the two can never disagree."""
        self._blo = (int(bo[0]), int(bo[1]), int(bo[2]))
        self._ox = self._org[0] + bo[0] * self.h
        self._oy = self._org[1] + bo[1] * self.h
        self._oz = self._org[2] + bo[2] * self.h

    # The grid map the coupling kernels take, in the solver's INDEX coordinates: the block's cell
    # offset and a unit spacing. On the cell-unit path those are exactly today's numbers
    # (self._blo == flow.block_origin(), spacing 1), so nothing moves.
    def _gm(self):
        return (float(self._blo[0]), float(self._blo[1]), float(self._blo[2]), 1.0,
                self.ex, self.ey, self.ez, self.g)

    def _radius_per_scale(self, radius):
        """The one constant `radius / dem scale` (in cells) of a per-particle radius array, or None
        when the array is not proportional to dem's scales (then the radii cannot follow a
        migration). Collective: min and max of the ratio over every rank's particles."""
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        r = np.asarray(radius, dtype=np.float64).ravel()
        sc = np.asarray(self.dem.get_scales(), dtype=np.float64).ravel()
        if r.shape != sc.shape:
            raise ValueError(
                "CfdDem: radius has {} entries, this rank's dem owns {} particles".format(
                    r.size, sc.size))
        if comm.allreduce(int(np.any(sc <= 0.0)), op=MPI.MAX):
            return None
        q = r / sc
        lo = comm.allreduce(float(q.min()) if q.size else np.inf, op=MPI.MIN)
        hi = comm.allreduce(float(q.max()) if q.size else -np.inf, op=MPI.MAX)
        if lo > hi:                # no particles on any rank: nothing to follow
            return self._k_len
        if hi - lo > 1e-6 * hi:
            return None
        return 0.5 * (lo + hi) * self._k_len

    def _follow_radii(self):
        """After a migration: the radii of the particles this rank now owns, from dem's scales
        (a per-particle radius only; a scalar one is re-broadcast by _resize_particles)."""
        if self._radius0 is not None:
            return
        sc = np.asarray(self.dem.get_scales(), dtype=np.float64)
        self._rad = self.xp.asarray((sc * self._rad_per_scale).astype(np.float32))

    # Size the per-particle scratch to the current owned count (constant single-rank / fixed bed;
    # changes across a migration, where a per-particle radius is re-derived by _follow_radii).
    def _resize_particles(self, n):
        if self._fdrag.shape[0] == n:
            return
        xp = self.xp
        self._fdrag = xp.zeros((n, 3), dtype=xp.float32)
        self._ufluid = xp.zeros((n, 3), dtype=xp.float32)
        if self._radius0 is not None:
            self._rad = xp.full(n, self._radius0, dtype=xp.float32)

    # Grid field as a device/host array over the SAME buffer (zero-copy): CuPy on a GPU build
    # (diagnostics.field_view returns a DLPack capsule), NumPy on a host build.
    def _fv(self, name):
        v = self._diag.field_view(name)
        return self.xp.from_dlpack(v) if self.device else v

    # Particle positions + velocities as C-contiguous device/host (N,3) arrays (device views are
    # zero-copy DLPack; ascontiguousarray normalises the LayoutLeft device stride to C order).
    def _particles(self):
        if self.device:
            pos = self.xp.ascontiguousarray(self.xp.from_dlpack(self.dem.get_positions_view()))
            vel = self.xp.ascontiguousarray(self.xp.from_dlpack(self.dem.get_velocities_view()))
        else:
            pos = np.ascontiguousarray(self.dem.get_positions(), dtype=np.float32)
            vel = np.ascontiguousarray(self.dem.get_velocities(), dtype=np.float32)
        if not self._u_id:
            xp = self.xp
            o = xp.asarray(self._org, dtype=pos.dtype)
            pos = (pos[:, 0:3] - o) * pos.dtype.type(self._k_len)
            vel = vel[:, 0:3] * vel.dtype.type(self._k_vel)
        return pos, vel

    # --- ghost handling on a padded (ex,ey,ez) buffer ----------------------------------------
    def _fold(self, f):
        """Fold ghost-layer deposits back onto owned cells. Periodic axis: wrap to the opposite
        inner edge. Non-periodic axis: fold into the SAME-side boundary cell — a grain resting on
        the distributor scatters part of its volume (and drag beta / feedback) one layer below
        z=0; dropping it would lose hold-up exactly where the bed is densest and leave the
        deposit's leakage in ghosts the fluid reads."""
        g = self.g
        for a, (n, per) in enumerate(zip((self.nx, self.ny, self.nz), self.periodic)):
            if per:
                f[_sl(a, n + g - 1)] += f[_sl(a, g - 1)]
                f[_sl(a, g)] += f[_sl(a, n + g)]
            else:
                f[_sl(a, g)] += f[_sl(a, g - 1)]
                f[_sl(a, n + g - 1)] += f[_sl(a, n + g)]
            f[_sl(a, g - 1)] = 0.0
            f[_sl(a, n + g)] = 0.0

    def _fold_domain(self, f):
        """MPI: same-side fold of the non-periodic GLOBAL-domain-boundary ghosts of the local
        block (the reverse halo never touches them). Call BEFORE diagnostics.exchange_field_add."""
        g = self.g
        lo = self._blo
        dims = (self.nx, self.ny, self.nz)
        gdims = (self.gnx, self.gny, self.gnz)
        for a in range(3):
            if self.periodic[a]:
                continue
            if lo[a] == 0:
                f[_sl(a, g)] += f[_sl(a, g - 1)]
                f[_sl(a, g - 1)] = 0.0
            if lo[a] + dims[a] == gdims[a]:
                f[_sl(a, dims[a] + g - 1)] += f[_sl(a, dims[a] + g)]
                f[_sl(a, dims[a] + g)] = 0.0

    def _fill(self, f):
        """Fill the one ghost layer the gather stencil reads: periodic wrap, or zero-gradient at a
        non-periodic domain face (a grain near the floor must see the LOCAL bed eps/velocity, not
        the deposit's stale ghost values)."""
        g = self.g
        for a, (n, per) in enumerate(zip((self.nx, self.ny, self.nz), self.periodic)):
            if per:
                f[_sl(a, g - 1)] = f[_sl(a, n + g - 1)]
                f[_sl(a, n + g)] = f[_sl(a, g)]
            else:
                f[_sl(a, g - 1)] = f[_sl(a, g)]
                f[_sl(a, n + g)] = f[_sl(a, n + g - 1)]

    def _fill_domain(self, f):
        """MPI: zero-gradient fill of the non-periodic global-domain-boundary ghosts (the halo
        fill never touches them). Call AFTER diagnostics.exchange_field."""
        g = self.g
        lo = self._blo
        dims = (self.nx, self.ny, self.nz)
        gdims = (self.gnx, self.gny, self.gnz)
        for a in range(3):
            if self.periodic[a]:
                continue
            if lo[a] == 0:
                f[_sl(a, g - 1)] = f[_sl(a, g)]
            if lo[a] + dims[a] == gdims[a]:
                f[_sl(a, dims[a] + g)] = f[_sl(a, dims[a] + g - 1)]

    def _outer_faces_at(self):
        """The upper faces of the last cells, `{axis: index}`, where this block ends at a non-periodic side."""
        blocks = zip(self._blo, (self.nx, self.ny, self.nz), (self.gnx, self.gny, self.gnz))
        return {a: _sl(a, n + self.g) for a, (lo, n, gn) in enumerate(blocks)
                if self._staggered and not self.periodic[a] and lo + n == gn}

    def _exchange_velocity(self):
        """flow's velocity `[u, v, w]` with its ghosts filled. The exchange wraps the opposite side of the box
        into the outer faces of a non-periodic side, where flow keeps a value of its own (wall, inflow or
        outflow): it is put back, for the drag and for whoever reads flow's field next."""
        faces = [self._fv(name) for name in _FACE_VELOCITY]
        outer = {a: (at, faces[a][at].copy()) for a, at in self._outer_faces_at().items()}
        for name in _FACE_VELOCITY:
            self._diag.exchange_field(name)
        for a, (at, face) in outer.items():
            faces[a][at] = face
        return faces

    def _update_cell_velocity(self):
        """The gas velocity at the cell centers, from flow's fields of now: `[u, v, w]` with one ghost
        layer. On the staggered grid it is the mean of the two faces of the cell: flow takes the drag on
        a face with the mean coefficient of its two cells, so this velocity, gathered with the weights
        that deposit the coefficient, gives the grains what the gas loses. The upper face of the last cell
        is a ghost of flow (_exchange_velocity). On a non-periodic side flow may have none until the driver
        has made a step on this block, and flow does not say: the lower face of the cell stands in."""
        faces = self._exchange_velocity()
        cells = [self._fv(name) for name in _CELL_VELOCITY] if self.mpi else self._ucell
        self._c.cell_velocity(*faces, *cells, self.ex, self.ey, self.ez, self.g, self._staggered)
        if not self._outer_faces:
            for a in self._outer_faces_at():
                last = _sl(a, (self.nx, self.ny, self.nz)[a] + self.g - 1)
                cells[a][last] = faces[a][last]
        self._fill_cell_velocity(cells)
        return cells

    def _fill_cell_velocity(self, cells):
        """The ghosts, like those of eps, because the deposit in them is folded the same way: the wrapped or
        the neighbor's cell, the cell at the boundary itself on a non-periodic side."""
        if not self.mpi:
            for cell in cells:
                self._fill(cell)
            return
        for a, cell in enumerate(cells):
            # The neighbors' cells at the outer face: flow knows an inlet profile over its own block only.
            if self._staggered and not self.periodic[a]:
                self._diag.exchange_field(_CELL_VELOCITY[a])
            self._fill_domain(cell)

    def update_void_fraction(self, pos):
        """Deposit particle volumes onto the fluid grid and derive the void fraction `eps`.

        Each particle's volume (from `self._rad`, radii already scaled to cells) is spread onto the
        grid's fluid corners with a wall-aware (SDF-masked), trilinear deposit into the padded
        `solidvol` buffer -- a registered flow field when `porous=True` or under MPI, otherwise
        standalone scratch. Ghost-layer deposits are then folded back onto owned cells (periodic
        wrap, or the MPI reverse halo plus a same-side fold at non-periodic domain faces); if
        `smooth_length > 0` the folded deposit is diffused to that physical filter width. The void
        fraction is `eps = 1 - solidvol / Vcell`, floored at `eps_min`; its ghost layer is filled
        (periodic wrap / MPI halo, with zero-gradient at non-periodic domain faces) and the whole
        padded buffer is clipped to `[eps_min, 1]` (ghost extrapolation can otherwise overshoot it).

        Calling this with `pos.shape[0] == 0` is valid under MPI -- a rank may own no particles --
        and still runs the halo collectives so every rank stays in lockstep.

        Parameters
        ----------
        pos : array_like, shape (N, 3)
            Particle positions in the flow solver's INTERNAL (index/cell) coordinates, as returned
            by `self._particles()` -- not the caller's physical coordinates.

        Returns nothing. Sets `self._eps` (read by `compute_forces`, and copied to `self.last_eps`
        by `step()`) to the updated void-fraction field.
        """
        _checks.rows3("CfdDem.update_void_fraction", "pos", pos, self._rad.shape[0], True)
        _checks.finite_rows("CfdDem.update_void_fraction", "pos", pos, self.xp)
        self._update_void_fraction(pos)

    def _update_void_fraction(self, pos):
        # The body of update_void_fraction, which step() calls directly: its pos comes from dem, so
        # the step path pays no shape check and no finiteness reduction (a device sync on a GPU).
        # deposit target: a registered flow field under MPI (so the halo folds ghost deposits + fills
        # ghosts), standalone scratch single-rank.
        sv = self._fv("solidvol") if self._eps_is_field else self._solidvol
        ep = self._fv("eps") if self._eps_is_field else self._eps
        sv[...] = 0.0
        if pos.shape[0] > 0:  # a rank may own no particles under MPI; still run the halo collectives
            # sdf (flow's cell-centred signed distance, <0 in solid) makes the deposit wall-aware:
            # the hold-up goes only to fluid corners (partition of unity), never leaking into walls.
            # With no geometry set sdf is all-zero -> every corner fluid -> plain trilinear deposit.
            self._c.deposit_solid_volume(pos, self._rad, sv, self._fv("sdf"), *self._gm())
        if self.mpi:
            self._fold_domain(sv)  # non-periodic domain-boundary ghosts (halo never folds them)
            self._diag.exchange_field_add("solidvol")  # fold cross-rank + periodic ghost deposits
        else:
            self._fold(sv)
        if self._smooth_sweeps:
            # Diffusive smoothing of the deposited solid volume (MFIX DES_DIFFUSE_WIDTH): decouple the
            # porosity smoothing length from the CFD cell so a coarse cell/dp bed sees a smooth,
            # grid-independent void fraction. Volume-conserving (zero-flux at the global walls).
            if self.mpi:
                # Interior rank faces diffuse across the block boundary: refresh the halo before
                # every Jacobi sweep so open faces read the neighbour's pre-sweep values — this
                # reproduces the single-rank closed-box arithmetic exactly (global faces stay
                # zero-flux, flux across rank faces is antisymmetric => volume conserved).
                for _ in range(self._smooth_sweeps):
                    self._diag.exchange_field("solidvol")
                    self._c.smooth_solid_volume(sv, *self._gm(), 1, self._smooth_alpha[0],
                                                self._smooth_open, *self._smooth_ayz)
            else:
                self._c.smooth_solid_volume(sv, *self._gm(), self._smooth_sweeps,
                                            self._smooth_alpha[0], 0, *self._smooth_ayz)
        self._c.compute_void_fraction(sv, ep, self._inv_vcell_i, self.eps_min)
        if self.mpi:
            self._diag.exchange_field("eps")  # fill the ghosts the gather stencil reads
            self._fill_domain(ep)
        else:
            self._fill(ep)
        # Non-periodic ghost fills extrapolate and can leave eps outside [eps_min, 1] (observed
        # 1.95 at a freeboard boundary); the porous coefficients and the gather stencil read those
        # ghosts, so clamp the whole padded block to the physical range.
        self.xp.clip(ep, self.eps_min, 1.0, out=ep)
        self._eps = ep  # compute_forces reads this at the particles

    def compute_forces(self, pos, vel):
        """Evaluate the drag law at each particle and scatter its momentum reaction onto the fluid.

        Must be called after `update_void_fraction(pos)` for the same `pos` -- it reads the void
        fraction that call deposits (`self._eps`). Takes the fluid velocity to the cell centers,
        gathers it and the void fraction at each particle (wall-masked by the SDF), evaluates
        the selected drag law (`drag`, with the stiff-safe exponential-integrator cap when
        `move_particles` is `True`), and:

          - writes the per-particle drag force (readable via `last_drag`);
          - if `implicit_drag`, adds the linearised drag coefficient into the fluid's `drag_beta`
            field (the momentum-diagonal term); otherwise adds the explicit reaction force directly
            into the fluid's `force_x`/`force_y`/`force_z` fields;
          - always folds the `force_x`/`force_y`/`force_z` momentum-feedback fields (`-F / Vcell`)
            onto the owning fluid cells, across periodic images or MPI ranks;
          - sets `last_slip` to the fluid velocity that the drag law saw, minus `vel`.

        In the last cell at a non-periodic side the velocity is that of the cell's lower face until
        `step()` has been called once, and again after `rebalance()` until the next `step()`; in a loop of
        your own with `flow.step()` it stays so. flow does not say whether its outer face is up to date.

        Parameters
        ----------
        pos : array_like, shape (N, 3)
            Particle positions in the flow solver's INTERNAL (index/cell) coordinates, as returned
            by `self._particles()`. `N` is the number of particles this rank currently owns (`0` is
            valid under MPI).
        vel : array_like, shape (N, 3)
            Particle velocities, in the same internal (index) units as `pos`.

        Returns nothing; results are read back from `last_drag` and `last_slip`, and the fluid's
        momentum fields now carry the feedback for the next `flow.step()`.
        """
        n = self._fdrag.shape[0]
        _checks.rows3("CfdDem.compute_forces", "pos", pos, n)
        _checks.rows3("CfdDem.compute_forces", "vel", vel, n)
        _checks.finite_rows("CfdDem.compute_forces", "pos", pos, self.xp)
        _checks.finite_rows("CfdDem.compute_forces", "vel", vel, self.xp)
        self._compute_forces(pos, vel)

    def _compute_forces(self, pos, vel):
        # The body of compute_forces, which step() calls directly (see _update_void_fraction).
        gas = self._update_cell_velocity()
        fx, fy, fz = (self._fv(n) for n in ("force_x", "force_y", "force_z"))
        sd = self._fv("sdf")  # wall mask: gather from / scatter to fluid corners only (partition of unity)
        gm = self._gm()
        has_p = pos.shape[0] > 0  # a rank may own no particles under MPI (skip the per-particle
        db = self._fv("drag_beta") if self.implicit_drag else None  # kernels, keep the collectives)
        # per-particle inverse mass (zero-copy dem view) for the stiff-safe exponential-integrator
        # drag cap: beta_eff = (m/dt)(1 - exp(-beta dt/m)) — exact for linear drag over the coupling
        # interval, unconditionally stable for any drag stiffness (the explicit per-substep force
        # application otherwise blows up once beta*dt/m ~ 1).
        im = self.xp.from_dlpack(self.dem.get_inv_mass_view()) if self.device \
            else np.asarray(self.dem.get_inv_mass_view())
        # The cap models the PARTICLE momentum update over the coupling interval; a fixed bed
        # (move_particles=False) integrates no particles, so the cap must be off — dt_exch=0 makes
        # effectiveBeta return the raw beta on both sides of the exchange. (This also guards against
        # dem's set_positions (N,4) convention, which remaps w==0 to inv_mass=1: "fixed" bed
        # particles otherwise look like unit-mass movers and the cap floors the dense-bed drag.)
        dt_exch = (self.fluid_dt * self._k_time) if self.move_particles else 0.0
        grav_i = tuple(g * self._k_acc for g in self.gravity)
        if not self._u_id:  # inverse mass: internal mass is m/(rho_ref*h_ref^3)
            im = im * im.dtype.type(self._k_mass)
        # porous (volume-averaged, Model B: the fluid carries the full -grad p) converts the drag
        # closures beta_B = beta_A/eps inside the kernel (model_b flag); the incompressible mode
        # keeps the literature Model-A forms unchanged.
        if has_p and self.implicit_drag:
            self._c.compute_drag_implicit(pos, vel, self._rad, im, *gas, self._eps, sd,
                                          self._fdrag, self._ufluid, db, fx, fy, fz, *gm, self._mu_i, self._rho_i,
                                          self._inv_vcell_i, self.drag_kind, self.porous,
                                          dt_exch, *grav_i)
        elif has_p:
            self._c.compute_drag_feedback(pos, vel, self._rad, im, *gas, self._eps, sd,
                                          self._fdrag, self._ufluid, fx, fy, fz, *gm, self._mu_i, self._rho_i,
                                          self._inv_vcell_i, self.drag_kind, self.porous,
                                          dt_exch, *grav_i)
        else:
            # The kernels clear these fields first. Without them the ghosts still hold the neighbors' values
            # of the last step, which the exchange below would add to theirs, again in every step.
            for f in (fx, fy, fz) + ((db,) if self.implicit_drag else ()):
                f[...] = 0.0
        if self.implicit_drag:
            if self.mpi:
                self._fold_domain(db)
                self._diag.exchange_field_add("drag_beta")
            else:
                self._fold(db)
        # Back to the caller's units: the per-particle drag is an internal TOTAL force and
        # _ufluid an index velocity. (Both scalings are exactly 1.0 on the cell-unit path.)
        if not self._u_id:
            self._fdrag *= self._fdrag.dtype.type(self._k_force_out)
            self._ufluid *= self._ufluid.dtype.type(1.0 / self._k_vel)
            vel = vel * vel.dtype.type(1.0 / self._k_vel)
        self._last_slip = self._ufluid - vel  # slip the drag saw; kept DEVICE-side (lazy .get on access)
        # fold the reaction feedback (force_*) onto owners: reverse halo under MPI, periodic wrap else.
        for nm, f in (("force_x", fx), ("force_y", fy), ("force_z", fz)):
            if self.mpi:
                self._fold_domain(f)
                self._diag.exchange_field_add(nm)
            else:
                self._fold(f)

    def slip(self, pos, vel):
        """Interpolated fluid velocity minus particle velocity (N,3) — what the drag law sees.
        `vel` may be host or device; returns a host NumPy array for convenient inspection."""
        _checks.rows3("CfdDem.slip", "pos", pos, self._ufluid.shape[0])
        _checks.rows3("CfdDem.slip", "vel", vel, self._ufluid.shape[0])
        s = self._ufluid - self.xp.asarray(vel)
        return s.get() if self.device else s

    # Diagnostics as HOST arrays, converted lazily on access (no per-step device->host copy in the hot
    # loop). Reflect the most recent step; copy them if you keep them across steps.
    @property
    def last_slip(self):
        """Interpolated fluid velocity minus particle velocity from the most recent
        `compute_forces` call -- the relative (slip) velocity the drag law evaluated.

        A host NumPy array of shape `(N, 3)`, `N` the number of particles this rank owns, in the
        caller's physical velocity units (identical to the internal value on a cell-unit solver).
        `None` if `compute_forces` has never been called (e.g. before the first `step()`). Reflects
        only the most recent step; copy it if you need to keep values across steps.
        """
        s = getattr(self, "_last_slip", None)
        return None if s is None else (s.get() if self.device else np.asarray(s))

    @property
    def last_drag(self):
        """The drag force on each particle from the most recent `compute_forces` call.

        A host NumPy array of shape `(N, 3)`, `N` the number of particles this rank owns, in the
        caller's physical force units (identical to the internal value on a cell-unit solver).
        Reflects only the most recent step; copy it if you need to keep values across steps.
        """
        return self._fdrag.get() if self.device else np.asarray(self._fdrag)

    def step(self):
        """Advance the coupled fluid + particles by one fluid time step `fluid_dt`.

        In order: under MPI with `move_particles`, migrate DEM ownership onto the fluid's current
        block decomposition; gather particle positions/velocities; deposit particle volumes and
        update the void fraction (`update_void_fraction`); on the very first call with
        `porous=True`, seed the previous-step porosity so the first step sees no spurious
        `d(eps)/dt` (`flow.sync_porous_prev()`); evaluate drag and scatter the momentum feedback
        onto the fluid (`compute_forces`); if `move_particles`, write the drag into DEM's external
        force buffer and advance DEM `dem_substeps` sub-steps (drag held constant over them);
        finally advance the fluid one step.

        Takes no arguments and returns nothing; results are read back afterwards from `last_drag`,
        `last_slip` and `last_eps`. Raises RuntimeError if DEM is to move under its gravity with 0
        velocity iterations (`dem.set_solver_iterations`).
        """
        if self.move_particles:
            _checks.velocity_solve("CfdDem", self.dem)
        # Multi-rank moving particles: migrate ownership onto flow's grid partition BEFORE depositing,
        # so every owned particle sits in this rank's block (the substeps only drift it by < a ghost
        # band, corrected at the next step's migrate). Static bed / single-rank: no migration.
        if self.mpi and self.move_particles:
            self.dem.migrate_to_weights(self._weights, align=self._align)
            self._follow_radii()
        pos, vel = self._particles()
        if self.mpi and self.move_particles and not self._first_step_checked:
            self._assert_colocated(pos, "the first step")
            self._first_step_checked = True
        self._resize_particles(pos.shape[0])
        self._update_void_fraction(pos)
        if self.porous and not getattr(self, "_porous_primed", False):
            self.flow.sync_porous_prev()  # first deposit: eps^n=eps^{n+1} so no spurious d(eps)/dt
            self._porous_primed = True
        self._compute_forces(pos, vel)
        self.last_eps = self._eps
        if self.move_particles:
            # Write the drag straight into dem's external-force buffer ON DEVICE (zero-copy view) — no
            # host round-trip, so the coupled step stays device-resident and the DEM remains the cost.
            efv = self.dem.get_external_forces_view()
            ext = self.xp.from_dlpack(efv) if self.device else np.asarray(efv)
            ext[...] = self._fdrag
            if self.mpi:
                self.dem.step_mpi(self.dem_substeps)  # distributed substeps (halo exchange)
            else:
                self.dem.step(self.dem_substeps)  # dt comes from set_dt (dem 1.0.0)
        self.flow.step()
        self._outer_faces = self._staggered

    def rebalance(self, gamma=_GAMMA):
        """Dynamic co-rebalancing (multi-rank only). Build ONE weight field over the global grid --
        fluid work (1 per cell) + gamma * particle count -- and redistribute BOTH codes onto the same
        weighted ORB from it: the flow state via diagnostics.rebalance_by_weights (bit-exact
        migration + rebuild), which also chooses the ORB's alignment for its pressure multigrid and
        returns it, then the particles via migrate_to_weights(w, align=<that alignment>). Both build
        the SAME deterministic partition from the same array and alignment, so they stay
        co-located; the moving step's per-step migration reuses both. Co-location is then asserted
        on every rank (every particle dem owns lies in flow's block) and a violation raises
        RuntimeError on every rank. Call at a step boundary. No-op single-rank.

        A moving multi-rank CfdDem already runs this once at construction, with the default gamma,
        so the coupled run owns one partition from the start; call it again as the particle
        distribution evolves. `gamma` (>= 0, dimensionless) is the cost of one particle in fluid
        cells."""
        _checks.nonneg("CfdDem.rebalance", "gamma", gamma, "dimensionless: cost of one particle "
                       "in fluid cells")
        if not self.mpi:
            return
        self._corebalance(gamma, "rebalance()")

    def _corebalance(self, gamma, where):
        """rebalance()'s body: the combined weight field, then flow and dem onto its aligned
        weighted ORB, then the co-location assertion (reported as raised at `where`)."""
        if self._radius0 is None and self._rad_per_scale is None:
            raise ValueError(
                "CfdDem ({}): the per-particle radius is not proportional to dem's scales, so it "
                "cannot follow its particle through the migration a co-rebalance does. Give dem "
                "the sizes (set_scales) and pass radius = scale x global_scale x base radius."
                .format(where))
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        gnx, gny, gnz = self.gnx, self.gny, self.gnz  # GLOBAL grid
        # bin this rank's OWNED particles onto the global ORB grid, then sum across ranks. `_particles`
        # hands back the solver's INDEX coordinates (global cells from the domain origin): on the
        # cell-unit path those are the caller's positions (origin 0, spacing 1), on a physical-unit
        # solver it has already subtracted the origin and divided by the spacing -- so the cell is
        # floor(p) either way, and applying the physical map a second time would bin every particle
        # into the wrong cell.
        pos, _ = self._particles()
        p = pos.get() if self.device else np.asarray(pos)
        counts = np.zeros((gnx, gny, gnz), dtype=np.float64)
        idx = np.floor(np.asarray(p, dtype=np.float64)).astype(np.int64)
        np.clip(idx[:, 0], 0, gnx - 1, out=idx[:, 0])
        np.clip(idx[:, 1], 0, gny - 1, out=idx[:, 1])
        np.clip(idx[:, 2], 0, gnz - 1, out=idx[:, 2])
        np.add.at(counts, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
        total = np.empty_like(counts)
        comm.Allreduce(counts, total, op=MPI.SUM)
        w = (1.0 + gamma * total).flatten(order="F")
        self._weights = w  # dem is migrated onto this each moving step; flow redistributes now
        align = self._diag.rebalance_by_weights(w)
        if not isinstance(align, int) or align < 1:
            raise RuntimeError(
                "CfdDem ({}): flow's rebalance_by_weights returned {!r}, not the alignment of the "
                "partition it built -- this peclet.flow predates the aligned weighted ORB, and "
                "dem cannot rebuild flow's partition without it".format(where, align))
        self._align = align
        self.dem.migrate_to_weights(w, align=align)
        self._follow_radii()
        self._resize_particles(self.dem.num_particles)
        # flow's block moved -> refresh the deposit-origin shift, local extents and the smoothing's
        # open faces (which of this block's faces are interior rank boundaries can change).
        self._adopt_flow_block()
        pos, _ = self._particles()
        self._assert_colocated(pos, where)

    def _assert_colocated(self, pos, where):
        """Fail loudly, on every rank, unless flow and dem own the same blocks.

        The deposit, the drag gather and the reaction scatter all assume that every particle dem
        owns lies in flow's block on the same rank; if the two partitions differ, a particle's
        volume and force land in cells another rank owns, silently. dem does not expose its block,
        so the check is on what the deposit relies on: right after a migration, dem owns exactly
        the particles whose cell lies in ITS block, so every owned particle's cell must lie in
        FLOW's block ``[block_origin, block_origin + cells)`` (wrapped on periodic axes, clamped
        on the others, as dem's migration bins). A tolerance of 1e-3 cells absorbs the float32
        index map at a block face; a partition mismatch moves a face by at least one cell. It also
        checks that flow's block is aligned to the alignment dem was handed. Collective: an
        Allreduce of the failure counts, so every rank raises together or none does."""
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        p = pos.get() if self.device else np.asarray(pos)
        c = np.asarray(p, dtype=np.float64)[:, 0:3]   # index coordinates, as rebalance bins them
        G = (self.gnx, self.gny, self.gnz)
        lo = self._blo
        n = (self.nx, self.ny, self.nz)
        tol = 1e-3
        outside = np.zeros(c.shape[0], dtype=bool)
        for a in range(3):
            x = c[:, a]
            if self.periodic[a]:
                x = np.mod(x, G[a])
                ok = np.zeros_like(outside)
                for shift in (-G[a], 0, G[a]):   # a particle at a wrap face may bin either side
                    ok |= (x + shift >= lo[a] - tol) & (x + shift <= lo[a] + n[a] + tol)
            else:
                x = np.clip(x, 0.0, float(G[a]))
                ok = (x >= lo[a] - tol) & (x <= lo[a] + n[a] + tol)
            outside |= ~ok
        misaligned = any(lo[a] % self._align or n[a] % self._align for a in range(3))
        mine = np.array([int(outside.sum()), int(misaligned)], dtype=np.int64)
        tot = np.empty_like(mine)
        comm.Allreduce(mine, tot, op=MPI.SUM)
        if tot.any():
            raise RuntimeError(
                "CfdDem ({}): flow and dem do not own the same blocks -- {} dem particle(s) lie "
                "outside their rank's flow block, {} rank(s) with a flow block not aligned to {} "
                "cells (this rank: block origin {}, cells {}, {} particle(s) outside). The two "
                "partitions must be built from the same weights and alignment "
                "(rebalance_by_weights' return value); refusing to couple across a mismatch.{}"
                .format(where, int(tot[0]), int(tot[1]), self._align, tuple(lo), tuple(n),
                        int(mine[0]),
                        "" if where != "the first step" else
                        " The construction-time co-rebalance put both codes on one partition, so"
                        " one of them was re-partitioned since outside CfdDem.rebalance() (e.g."
                        " flow's rebalance_by_weights or dem's rebalance/migrate_to_weights called"
                        " directly)."))
