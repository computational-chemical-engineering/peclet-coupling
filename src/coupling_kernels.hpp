/// @file
/// @brief coupling — CFD-DEM exchange kernels: void-fraction deposition + fused drag/feedback.
///
/// Built on core's trilinear particle<->grid primitive (interp/particle_grid.hpp) and the drag laws
/// (drag.hpp). Two device operations per fluid step:
///   1. depositSolidVolume + voidFraction: scatter each particle's volume to the grid -> eps.
///   2. cellVelocity, then computeDragFeedback (fused): gather the fluid velocity of the cells +
///   eps
///      at each particle, evaluate the drag law, write the drag FORCE to the particle array (-> dem
///      extForce), and scatter the equal-opposite reaction as a force DENSITY (-F/Vcell) onto the
///      fluid momentum-source fields (-> flow cellForce). Momentum is conserved: sum_particles F ==
///      -sum_cells feedback*Vcell.
/// Atomics make the deposits order-dependent (tolerance-, not bit-exact).
#ifndef PECLET_COUPLING_COUPLING_KERNELS_HPP
#define PECLET_COUPLING_COUPLING_KERNELS_HPP

#include <Kokkos_Core.hpp>

#include "drag.hpp"
#include "peclet/core/interp/particle_grid.hpp"

namespace peclet::coupling {

using peclet::core::interp::GridMap;

// Is the particle's trilinear stencil within coupling range of the local block? axisStencil CLAMPS
// out-of-range particles into the boundary cell, so a grain that has escaped the domain (e.g. pushed
// through a DEM wall by a violent contact solve and now in free fall below the distributor) would
// keep depositing its full volume and drag target (with a runaway u_p) into the boundary row forever
// — a guaranteed gas blow-up. A particle is coupled iff its stencil overlaps [-1, n] (one ghost
// layer, whose deposits the driver folds back onto the boundary cell); anything further out is
// dropped from the exchange (no deposit, zero drag — ballistic until the DEM recovers it).
KOKKOS_INLINE_FUNCTION bool axisInRange(double p, double origin, double inv, int nInner) {
  const double si = (p - origin) * inv - 0.5;  // continuous cell-centre coordinate
  return si > -2.0 && si < (double)nInner + 1.0;
}
template <class GM>
KOKKOS_INLINE_FUNCTION bool stencilInRange(double px, double py, double pz, const GM& m, int nx,
                                           int ny, int nz) {
  return axisInRange(px, m.ox, m.idx, nx) && axisInRange(py, m.oy, m.idy, ny) &&
         axisInRange(pz, m.oz, m.idz, nz);
}

// The eight cells of a particle's trilinear stencil: the low corner `b`, the strides along y and z,
// and the weights of the high side.
struct Stencil {
  long b, sy, sz;
  double wx, wy, wz;
};

template <class PosV>
KOKKOS_INLINE_FUNCTION Stencil stencilAt(const PosV& pos, int p, const GridMap& m) {
  using peclet::core::interp::detail::axisStencil;
  int i0, j0, k0;
  Stencil s;
  axisStencil((double)pos(p, 0), m.ox, m.idx, m.ex - 2 * m.g, i0, s.wx);
  axisStencil((double)pos(p, 1), m.oy, m.idy, m.ey - 2 * m.g, j0, s.wy);
  axisStencil((double)pos(p, 2), m.oz, m.idz, m.ez - 2 * m.g, k0, s.wz);
  s.sy = m.ex;
  s.sz = (long)m.ex * m.ey;
  s.b = (long)(i0 + m.g) + (long)(j0 + m.g) * s.sy + (long)(k0 + m.g) * s.sz;
  return s;
}

// A stencil corner is a FLUID cell iff the (cell-centred) SDF there is >= 0 (SDF < 0 inside the
// solid, per docs/CONVENTIONS.md). With no geometry set, flow's sdf field is all-zero -> every corner
// reads as fluid -> the wall-aware paths below reduce EXACTLY to plain trilinear (the periodic no-wall
// case is byte-identical).
template <class MaskV>
KOKKOS_INLINE_FUNCTION bool cornerIsFluid(const MaskV& sdf, long o) {
  return (double)sdf(o) >= 0.0;
}

// Stiff-safe (exponential-integrator) effective drag coefficient. The particle-side exchange applies
// a CONSTANT force over the coupling interval dt (dem substeps accumulate it linearly), so the raw
// linear coefficient beta is explicit there and blows up for beta*dt/m >~ 1 (measured: a coupled
// fluidized bed doubling |v| per step once the eps-conservative projection raised the interstitial
// velocities). The exact solution of m dv/dt = beta (u - v) over dt is reproduced by the constant
// force F = beta_eff (u - v0) with
//   beta_eff = (m/dt) (1 - exp(-beta dt / m))
// — equal to beta for beta*dt/m << 1 and saturating at m/dt (v lands exactly ON u, never beyond):
// unconditionally stable for any drag stiffness. Used for the particle force AND the fluid-side
// deposits (beta / feedback), so the exchange stays momentum-conserving. invM <= 0 (static) => raw.
KOKKOS_INLINE_FUNCTION double effectiveBeta(double beta, double invM, double dt) {
  if (invM <= 0.0 || beta <= 0.0 || dt <= 0.0)
    return beta;
  const double x = beta * invM * dt;          // beta*dt/m
  if (x < 1e-4)
    return beta;                              // expm1 not needed; avoids 0/0 noise
  return (1.0 - Kokkos::exp(-x)) / (invM * dt);
}

// Wall-aware trilinear gather: interpolate a cell-centred field at the particle using ONLY the fluid
// corners, reweighted to a partition of unity (a solid corner carries no data — its velocity is the
// no-slip 0 and its eps is meaningless — so including it biases the interpolant). Reduces to plain
// trilinear when all 8 corners are fluid. `fallback` is returned in the degenerate all-solid case
// (particle centre inside the solid — should not happen for a physical bed).
template <class FieldV, class MaskV>
KOKKOS_INLINE_FUNCTION double gatherAtMasked(const FieldV& f, const MaskV& sdf, const Stencil& s,
                                             double fallback) {
  const double w[2] = {1.0 - s.wx, s.wx}, wj[2] = {1.0 - s.wy, s.wy}, wk[2] = {1.0 - s.wz, s.wz};
  double acc = 0.0, tot = 0.0;
  for (int dk = 0; dk < 2; ++dk)
    for (int dj = 0; dj < 2; ++dj)
      for (int di = 0; di < 2; ++di) {
        const long o = s.b + di + dj * s.sy + dk * s.sz;
        if (cornerIsFluid(sdf, o)) {
          const double wgt = w[di] * wj[dj] * wk[dk];
          acc += wgt * (double)f(o);
          tot += wgt;
        }
      }
  return (tot > 0.0) ? acc / tot : fallback;
}

// The gas velocity at a particle, from the fields of cellVelocity; also written to ufluid(p, :).
template <class FieldV, class OutV>
KOKKOS_INLINE_FUNCTION void gatherVelocity(const FieldV& uc, const FieldV& vc, const FieldV& wc,
                                           const FieldV& sdf, const Stencil& s, int p,
                                           const OutV& ufluid, double& u, double& v, double& w) {
  u = gatherAtMasked(uc, sdf, s, 0.0);
  v = gatherAtMasked(vc, sdf, s, 0.0);
  w = gatherAtMasked(wc, sdf, s, 0.0);
  ufluid(p, 0) = (typename OutV::value_type)u;
  ufluid(p, 1) = (typename OutV::value_type)v;
  ufluid(p, 2) = (typename OutV::value_type)w;
}

// Wall-aware scatter of a conserved quantity q (solid volume, or a momentum-source density) onto the
// 8 stencil corners: distribute ONLY over the fluid corners, reweighting them to a partition of unity
// so a corner that falls inside the solid hands its share to the fluid corners instead of leaking q
// into a cell the fluid solver never sees. sum of deposits == q exactly (mass/momentum conserved).
// Reduces to plain trilinear when all 8 corners are fluid; degenerate all-solid dumps q at the base
// corner (conserves q). The eps clamp downstream keeps the concentrated hold-up from driving eps < 0.
template <class FieldV, class MaskV>
KOKKOS_INLINE_FUNCTION void scatterAtMasked(const FieldV& f, const MaskV& sdf, const Stencil& s,
                                            double q) {
  using T = typename FieldV::value_type;
  const double w[2] = {1.0 - s.wx, s.wx}, wj[2] = {1.0 - s.wy, s.wy}, wk[2] = {1.0 - s.wz, s.wz};
  double tot = 0.0;
  for (int dk = 0; dk < 2; ++dk)
    for (int dj = 0; dj < 2; ++dj)
      for (int di = 0; di < 2; ++di) {
        const long o = s.b + di + dj * s.sy + dk * s.sz;
        if (cornerIsFluid(sdf, o))
          tot += w[di] * wj[dj] * wk[dk];
      }
  if (tot <= 0.0) {  // particle centre buried in solid: conserve q by dumping it at the base corner
    Kokkos::atomic_add(&f(s.b), (T)q);
    return;
  }
  const double inv = 1.0 / tot;
  for (int dk = 0; dk < 2; ++dk)
    for (int dj = 0; dj < 2; ++dj)
      for (int di = 0; di < 2; ++di) {
        const long o = s.b + di + dj * s.sy + dk * s.sz;
        if (cornerIsFluid(sdf, o))
          Kokkos::atomic_add(&f(o), (T)(q * w[di] * wj[dj] * wk[dk] * inv));
      }
}

// Scatter each particle's volume (4/3 pi r^3) onto `solidvol` (pre-zeroed). Trilinear -> conserves
// the total solid volume.
template <class PosV, class RadV, class FieldV>
void depositSolidVolume(int np, PosV pos, RadV rad, FieldV solidvol, FieldV sdf, GridMap m) {
  using Exec = Kokkos::DefaultExecutionSpace;
  const int nx = m.ex - 2 * m.g, ny = m.ey - 2 * m.g, nz = m.ez - 2 * m.g;
  Kokkos::parallel_for(
      "peclet::coupling::deposit_vol", Kokkos::RangePolicy<Exec>(0, np), KOKKOS_LAMBDA(int p) {
        if (!stencilInRange((double)pos(p, 0), (double)pos(p, 1), (double)pos(p, 2), m, nx, ny, nz))
          return;  // escaped the domain: no deposit (axisStencil would clamp it into the boundary)
        const Stencil s = stencilAt(pos, p, m);
        const double r = (double)rad(p);
        // Wall-aware: the solid hold-up goes only to fluid cells (partition of unity), so no particle
        // volume leaks into the solid where the fluid solver would never account for it.
        scatterAtMasked(solidvol, sdf, s, (4.0 / 3.0) * M_PI * r * r * r);
      });
}

// Volume-conserving diffusive smoothing of a deposited field (the MFIX DES_DIFFUSE_WIDTH analog).
// `nsweeps` explicit Jacobi diffusion sweeps with per-neighbour coefficient `alpha` (<= 1/6 for 3D
// stability) spread each particle's deposited volume over a Gaussian of length sigma = sqrt(2*alpha*
// nsweeps) cells, DECOUPLING the porosity smoothing length from the CFD cell size — the fix a coarse
// cell/dp bed needs for a smooth, grid-independent void fraction (MFIX-Exa: "smoothing of the fields
// is crucial to achieve grid-independent results"). Zero-flux (Neumann) at the inner-domain boundary
// so nothing diffuses out through the distributor/walls and the total solid volume is conserved
// exactly (the discrete zero-flux Laplacian sums to zero over the inner cells). Ping-pongs between
// `f` and scratch `tmp` (same padded size); the result is left in `f`. With `openFaces == 0` ghost
// cells are never read (neighbours outside the inner domain contribute the cell's own value => zero
// flux), so the caller's ghost fill after this is unaffected. Under MPI a local block face that is an
// INTERIOR rank boundary is not a wall: setting its bit in `openFaces` (bit 2*axis = minus face,
// bit 2*axis+1 = plus face) makes the sweep read the first ghost layer there instead — the caller
// must halo-fill `f` before EVERY sweep (call with nsweeps=1 per refresh; the sweep is Jacobi, so a
// per-sweep refresh reproduces the single-rank closed-box arithmetic bit-for-bit; flux out of one
// block equals flux into its neighbour, so global volume conservation is preserved). Faces on the
// GLOBAL domain boundary stay closed (bit clear) to match the validated single-rank behaviour.
// NOTE: smooths across immersed-solid cells too — fine for the walled beds here (no inner SDF); an
// SDF-masked variant is a follow-up.
/// **The diffusion coefficient is PER AXIS** (`suite/docs/PHYSICAL_UNITS_PLAN.md` Phase 3
/// follow-up). `n` explicit sweeps of this Laplacian give a Gaussian of variance
/// `sigma_a^2 = 2 alpha_a n h_a^2` along axis `a`, so a single `alpha` on a mesh whose cells are
/// boxes realises an ELLIPSOIDAL filter with axis ratios `h_a` — while the volume-filtering
/// literature (Capecelatro & Desjardins 2013; MFIX's DES_DIFFUSE_WIDTH; the anisotropic-mesh
/// generalisation of the two-stage method) defines the filter by ONE physical width `delta_f`
/// tied to the particle diameter. Choosing `alpha_a = C/h_a^2` makes `sigma_a` equal on every
/// axis, i.e. the physically isotropic Gaussian the literature prescribes.
///
/// **Bit-identity.** `ay`/`az` enter as the RATIOS `ay/ax`, `az/ax`, which are exactly 1.0 when
/// the three coefficients agree, and each of the six accumulations keeps its original left-to-
/// right order (`lap += r * term` with `r == 1.0` is `lap += term`). The single `alpha * lap`
/// multiply at the end is unchanged, so an isotropic call reproduces the previous kernel exactly.
/// `ay`/`az` default to `alpha` (pass <= 0 for "same as x"), which makes both ratios EXACTLY 1.0.
template <class FieldV>
void smoothField(FieldV f, FieldV tmp, GridMap m, int nsweeps, double alpha, int openFaces = 0,
                 double ay = -1.0, double az = -1.0) {
  const double ry = (ay > 0.0) ? ay / alpha : 1.0;
  const double rz = (az > 0.0) ? az / alpha : 1.0;
  using Exec = Kokkos::DefaultExecutionSpace;
  const int nx = m.ex - 2 * m.g, ny = m.ey - 2 * m.g, nz = m.ez - 2 * m.g, g = m.g;
  const long sx = 1, sy = m.ex, sz = (long)m.ex * m.ey;
  const bool oxm = openFaces & 1, oxp = openFaces & 2, oym = openFaces & 4, oyp = openFaces & 8,
             ozm = openFaces & 16, ozp = openFaces & 32;
  Kokkos::deep_copy(tmp, f);  // seed ghosts so an odd-count final copy-back preserves f's ghost
                              // cells (and so open faces read current ghosts from either buffer)
  for (int s = 0; s < nsweeps; ++s) {
    FieldV src = (s % 2 == 0) ? f : tmp;
    FieldV dst = (s % 2 == 0) ? tmp : f;
    Kokkos::parallel_for(
        "peclet::coupling::smooth",
        // x fastest on every backend, never Kokkos' host default (z fastest): docs/CONVENTIONS.md §1
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
            {0, 0, 0}, {nx, ny, nz}),
        KOKKOS_LAMBDA(int ix, int iy, int iz) {
          const long c = (long)(ix + g) + (long)(iy + g) * sy + (long)(iz + g) * sz;
          const double v = (double)src(c);
          double lap = 0.0;  // zero-flux: an out-of-domain neighbour contributes v (no gradient),
                             // unless that face is an open (rank-boundary) face — then read the ghost
          lap += ((ix > 0 || oxm ? (double)src(c - sx) : v) - v);
          lap += ((ix < nx - 1 || oxp ? (double)src(c + sx) : v) - v);
          lap += ry * ((iy > 0 || oym ? (double)src(c - sy) : v) - v);
          lap += ry * ((iy < ny - 1 || oyp ? (double)src(c + sy) : v) - v);
          lap += rz * ((iz > 0 || ozm ? (double)src(c - sz) : v) - v);
          lap += rz * ((iz < nz - 1 || ozp ? (double)src(c + sz) : v) - v);
          dst(c) = (typename FieldV::value_type)(v + alpha * lap);
        });
  }
  if (nsweeps % 2 == 1)
    Kokkos::deep_copy(f, tmp);  // odd sweep count left the result in tmp
}

// eps = clamp(1 - solidvol/Vcell, epsMin, 1) over the whole (padded) field. epsMin is a division
// guard (default 0.05), not a packing limit: the minimum physical voidage depends on particle shape
// and size distribution (spheres ~0.36, wide bidisperse mixes and ellipsoids ~0.25, cubes -> 0), so
// the floor must not clamp real voidage — clamping ε up to 0.4 under-predicted the Ergun 1/ε^3 drag
// ~3x in a dense bed and it never fluidized.
template <class FieldV>
void voidFraction(FieldV solidvol, FieldV eps, double invVcell, double epsMin) {
  using Exec = Kokkos::DefaultExecutionSpace;
  Kokkos::parallel_for(
      "peclet::coupling::void_fraction", Kokkos::RangePolicy<Exec>(0, (long)eps.extent(0)),
      KOKKOS_LAMBDA(long i) {
        double e = 1.0 - (double)solidvol(i) * invVcell;
        if (e < epsMin)
          e = epsMin;
        if (e > 1.0)
          e = 1.0;
        eps(i) = (typename FieldV::value_type)e;
      });
}

// The gas velocity at the cell centers, the field the drag gathers. flow keeps component a on the
// low face of a cell along a (staggered grid) and takes the drag there with the mean coefficient of
// the two cells, so the gas loses sum_f mean(beta)_f u_f = sum_c beta_c mean(u)_c. Gathered with
// the weights that deposit beta, the mean over the two faces of a cell is therefore the one
// velocity with which the grains get what the gas loses. A cell-centered solver (staggered = false)
// stores that velocity itself. Covers the block and one ghost layer; reads two (the ghosts of the
// faces must be filled).
template <class FieldV>
void cellVelocity(FieldV uf, FieldV vf, FieldV wf, FieldV uc, FieldV vc, FieldV wc, GridMap m,
                  bool staggered) {
  using Exec = Kokkos::DefaultExecutionSpace;
  using T = typename FieldV::value_type;
  const int lo = m.g - 1, hx = m.ex - m.g + 1, hy = m.ey - m.g + 1, hz = m.ez - m.g + 1;
  const long sy = m.ex, sz = (long)m.ex * m.ey;
  const long up = staggered ? 1 : 0;
  Kokkos::parallel_for(
      "peclet::coupling::cell_velocity",
      Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>(
          {lo, lo, lo}, {hx, hy, hz}),
      KOKKOS_LAMBDA(int i, int j, int k) {
        const long c = i + j * sy + k * sz;
        uc(c) = (T)(0.5 * ((double)uf(c) + (double)uf(c + up)));
        vc(c) = (T)(0.5 * ((double)vf(c) + (double)vf(c + up * sy)));
        wc(c) = (T)(0.5 * ((double)wf(c) + (double)wf(c + up * sz)));
      });
}

// Fused drag + feedback. Gathers (uc,vc,wc,eps) at each particle, writes that velocity to
// ufluid(p,:), evaluates the drag law, writes the drag force to fdrag(p,:) (dem external force),
// and scatters the reaction -F*invVcell onto the (pre-zeroed) grid force-density fields fx,fy,fz.
// rho/mu physical; dragKind per drag.hpp.
template <class PosV, class VelV, class RadV, class InvMV, class FieldV, class OutV>
void computeDragFeedback(int np, PosV pos, VelV vel, RadV rad, InvMV invMass, FieldV uc, FieldV vc,
                         FieldV wc, FieldV eps, FieldV sdf, OutV fdrag, OutV ufluid, FieldV fx,
                         FieldV fy, FieldV fz, GridMap m, double mu, double rhof, double invVcell,
                         int dragKind, bool modelB, double dtExch, double gx, double gy,
                         double gz) {
  using Exec = Kokkos::DefaultExecutionSpace;
  const int nx = m.ex - 2 * m.g, ny = m.ey - 2 * m.g, nz = m.ez - 2 * m.g;
  Kokkos::parallel_for(
      "peclet::coupling::drag_feedback", Kokkos::RangePolicy<Exec>(0, np), KOKKOS_LAMBDA(int p) {
        const Stencil s = stencilAt(pos, p, m);
        double uF, vF, wF;
        gatherVelocity(uc, vc, wc, sdf, s, p, ufluid, uF, vF, wF);
        if (!stencilInRange((double)pos(p, 0), (double)pos(p, 1), (double)pos(p, 2), m, nx, ny, nz)) {
          fdrag(p, 0) = fdrag(p, 1) = fdrag(p, 2) = 0;  // escaped: ballistic, no exchange
          return;
        }
        // Wall-aware gather: interpolate from fluid corners only (a solid corner's velocity is the
        // no-slip 0 and its eps is meaningless).
        const double eP = gatherAtMasked(eps, sdf, s, 1.0);
        const double vrx = uF - (double)vel(p, 0), vry = vF - (double)vel(p, 1),
                     vrz = wF - (double)vel(p, 2);
        double Fx, Fy, Fz;
        dragForce(dragKind, vrx, vry, vrz, (double)rad(p), mu, rhof, eP, Fx, Fy, Fz);
        if (modelB) {  // Model-B conversion beta_B = beta_A/eps: the fluid carries the FULL -grad(p)
          Fx /= eP;    // (no -eps*grad p split), so the drag absorbs the particles' share. eps>=eps_min>0.
          Fy /= eP;
          Fz /= eP;
        }
        // Stiff-safe cap + gravity-exact correction. The constant force reproducing the exact
        // endpoint of m dv/dt = beta (u - v) + m g over dtExch is
        //   F = beta_eff (u - v0) - m g (1 - beta_eff/beta)
        // — without the g term the discrete steady state balances at slip = m g / beta_eff (biased
        // by the cap factor, measured 26% on the Stokes terminal-velocity test); with it the fixed
        // point is the physical slip = m g / beta. F*dt stays the exact drag impulse, so the fluid
        // reaction (-F) remains exactly momentum-conserving. g is the constant external
        // acceleration dem applies per substep (gravity); invM<=0 or dtExch<=0 => raw beta, no
        // correction.
        {
          const double vmag2 = vrx * vrx + vry * vry + vrz * vrz;
          if (vmag2 > 1e-60) {
            const double vmag = Kokkos::sqrt(vmag2);
            const double bon = Kokkos::sqrt(Fx * Fx + Fy * Fy + Fz * Fz) / vmag;
            const double invM = (double)invMass(p);
            if (bon > 0.0) {
              const double sc = effectiveBeta(bon, invM, dtExch) / bon;
              Fx *= sc;
              Fy *= sc;
              Fz *= sc;
              if (invM > 0.0 && sc < 1.0) {
                const double corr = (1.0 - sc) / invM;  // m (1 - beta_eff/beta)
                Fx -= corr * gx;
                Fy -= corr * gy;
                Fz -= corr * gz;
              }
            }
          }
        }
        fdrag(p, 0) = (typename OutV::value_type)Fx;
        fdrag(p, 1) = (typename OutV::value_type)Fy;
        fdrag(p, 2) = (typename OutV::value_type)Fz;
        scatterAtMasked(fx, sdf, s, -Fx * invVcell);
        scatterAtMasked(fy, sdf, s, -Fy * invVcell);
        scatterAtMasked(fz, sdf, s, -Fz * invVcell);
      });
}

// Implicit-drag feedback (fused). Same as computeDragFeedback but instead of scattering the explicit
// reaction force it deposits the linear-drag COEFFICIENT density (beta_over_n * invVcell) onto
// `dragBeta` and the drag TARGET (beta_over_n * u_p * invVcell) onto (fx,fy,fz) — so the fluid solve
// treats -beta*(u - u_p) implicitly (unconditionally stable for a stiff bed). The particle drag
// force (evaluated at the current slip) still goes to `fdrag` (explicit on the particle side).
// beta_over_n = |F_p| / |vrel|, recovered from the drag law by a unit-slip evaluation.
template <class PosV, class VelV, class RadV, class InvMV, class FieldV, class OutV>
void computeDragImplicit(int np, PosV pos, VelV vel, RadV rad, InvMV invMass, FieldV uc, FieldV vc,
                         FieldV wc, FieldV eps, FieldV sdf, OutV fdrag, OutV ufluid,
                         FieldV dragBeta, FieldV fx, FieldV fy, FieldV fz, GridMap m, double mu,
                         double rhof, double invVcell, int dragKind, bool modelB, double dtExch,
                         double gx, double gy, double gz) {
  using Exec = Kokkos::DefaultExecutionSpace;
  const int nx = m.ex - 2 * m.g, ny = m.ey - 2 * m.g, nz = m.ez - 2 * m.g;
  Kokkos::parallel_for(
      "peclet::coupling::drag_implicit", Kokkos::RangePolicy<Exec>(0, np), KOKKOS_LAMBDA(int p) {
        const Stencil s = stencilAt(pos, p, m);
        double uF, vF, wF;
        gatherVelocity(uc, vc, wc, sdf, s, p, ufluid, uF, vF, wF);
        if (!stencilInRange((double)pos(p, 0), (double)pos(p, 1), (double)pos(p, 2), m, nx, ny, nz)) {
          fdrag(p, 0) = fdrag(p, 1) = fdrag(p, 2) = 0;  // escaped: ballistic, no exchange
          return;
        }
        // Wall-aware gather: fluid corners only (partition of unity).
        const double eP = gatherAtMasked(eps, sdf, s, 1.0);
        const double upx = (double)vel(p, 0), upy = (double)vel(p, 1), upz = (double)vel(p, 2);
        const double vrx = uF - upx, vry = vF - upy, vrz = wF - upz;
        double Fx, Fy, Fz;
        dragForce(dragKind, vrx, vry, vrz, (double)rad(p), mu, rhof, eP, Fx, Fy, Fz);
        if (modelB) {  // Model-B conversion beta_B = beta_A/eps (fluid carries the full -grad p)
          Fx /= eP;
          Fy /= eP;
          Fz /= eP;
        }
        // beta_over_n = |F|/|vrel| (isotropic linear coefficient at the frozen slip), then the
        // stiff-safe exponential-integrator cap (effectiveBeta) — used consistently for the
        // particle force AND the fluid-side deposits so the exchange conserves momentum. The
        // gravity-exact correction -m g (1 - beta_eff/beta) (see computeDragFeedback) rides the
        // particle force, and its reaction is deposited as a constant term with the drag target.
        const double vmag = Kokkos::sqrt(vrx * vrx + vry * vry + vrz * vrz);
        const double Fmag = Kokkos::sqrt(Fx * Fx + Fy * Fy + Fz * Fz);
        const double bonRaw = (vmag > 1e-30) ? Fmag / vmag : 0.0;
        const double bon = effectiveBeta(bonRaw, (double)invMass(p), dtExch);
        double cgx = 0.0, cgy = 0.0, cgz = 0.0;  // m (1 - beta_eff/beta) * g
        if (bonRaw > 0.0) {
          const double sc = bon / bonRaw;
          Fx *= sc;
          Fy *= sc;
          Fz *= sc;
          const double invM = (double)invMass(p);
          if (invM > 0.0 && sc < 1.0) {
            const double corr = (1.0 - sc) / invM;
            cgx = corr * gx;
            cgy = corr * gy;
            cgz = corr * gz;
            Fx -= cgx;
            Fy -= cgy;
            Fz -= cgz;
          }
        }
        fdrag(p, 0) = (typename OutV::value_type)Fx;
        fdrag(p, 1) = (typename OutV::value_type)Fy;
        fdrag(p, 2) = (typename OutV::value_type)Fz;
        scatterAtMasked(dragBeta, sdf, s, bon * invVcell);
        scatterAtMasked(fx, sdf, s, (bon * upx + cgx) * invVcell);
        scatterAtMasked(fy, sdf, s, (bon * upy + cgy) * invVcell);
        scatterAtMasked(fz, sdf, s, (bon * upz + cgz) * invVcell);
      });
}

}  // namespace peclet::coupling

#endif  // PECLET_COUPLING_COUPLING_KERNELS_HPP
