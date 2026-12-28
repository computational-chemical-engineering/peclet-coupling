/// @file
/// @brief nanobind module `peclet.coupling` — CFD-DEM exchange kernels on shared arrays.
///
/// Physics-free glue: the functions here take the particle arrays (from peclet.dem) and the grid
/// fields (from peclet.flow) as ndarrays and run the deposition / drag / feedback kernels IN PLACE,
/// so a coupled run never links the two solvers in C++ — the Python CfdDem driver composes them.
/// Particle arrays are float32 (dem SoA precision), grid fields float64 (flow field precision); each
/// array is wrapped as an unmanaged Kokkos View over the SAME memory (zero-copy on host and, for
/// DLPack device arrays on a GPU build, on device). The arrays are borrowed (owned by the caller),
/// so this module owns no Kokkos Views and its teardown registry stays empty; it still follows the
/// suite-wide pattern of peclet/core/python/kokkos_teardown.hpp (Kokkos initialised at import, one
/// atexit hook that releases and THEN finalizes -- required on CUDA, where a Kokkos left to its
/// static destructors aborts with cudaErrorCudartUnloading after the runtime unloads -- plus
/// `finalize()` and `execution_space`).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Kokkos_Core.hpp>
#include <stdexcept>
#include <string>

#include "coupling_kernels.hpp"
#include "peclet/core/python/kokkos_teardown.hpp"
#include "peclet/core/python/ndarray_interop.hpp"

namespace nb = nanobind;
using peclet::core::MemSpace;
using peclet::core::interp::GridMap;
using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

namespace {

// Assert the array lives where this build's kernels run (cpu for a host build; the GPU backend for a
// device build) — otherwise the unmanaged View would dangle across the host/device boundary.
void require_here(const nb::ndarray<>& a, const char* who) {
  const int want = peclet::core::python::dlpack_device<MemSpace>().first;
  if (a.device_type() != want)
    throw std::runtime_error(std::string(who) +
                             ": array is on the wrong device for this build (pass a host array on a "
                             "CPU build, a CuPy/DLPack device array on a GPU build)");
}

using FlatV = Kokkos::View<double*, MemSpace, Unmanaged>;
using Vec3V = Kokkos::View<float* [3], Kokkos::LayoutRight, MemSpace, Unmanaged>;
using VecfV = Kokkos::View<float*, MemSpace, Unmanaged>;

// Flat x-fastest field (any shape; the underlying buffer is treated as size() contiguous doubles).
FlatV flatField(const nb::ndarray<>& a, const char* who) {
  peclet::core::python::require_dtype<double>(a, who);
  require_here(a, who);
  return FlatV(static_cast<double*>(a.data()), a.size());
}
// (N,3) C-contiguous float particle array -> row-major unmanaged View.
Vec3V vec3(const nb::ndarray<>& a, const char* who) {
  peclet::core::python::require_dtype<float>(a, who);
  require_here(a, who);
  return Vec3V(static_cast<float*>(a.data()), a.shape(0));
}
// (N,) float particle array.
VecfV vecf(const nb::ndarray<>& a, const char* who) {
  peclet::core::python::require_dtype<float>(a, who);
  require_here(a, who);
  return VecfV(static_cast<float*>(a.data()), a.size());
}

GridMap gmap(double ox, double oy, double oz, double h, int ex, int ey, int ez, int g) {
  return GridMap{ox, oy, oz, 1.0 / h, 1.0 / h, 1.0 / h, ex, ey, ez, g};
}

// Cross-module hand-off. flow, dem and this module each statically link their OWN Kokkos, hence
// their own CUDA/HIP stream(s): nothing orders a kernel enqueued here against the next kernel flow
// or dem enqueues on the SAME zero-copy arrays. This module owns that hand-off, so the rule is:
// every wrapper that reads or writes arrays shared with flow/dem opens with a `HandOff` guard,
// which fences on entry (never read another module's in-flight output) and on exit (the outputs
// are complete before Python hands them to another module). The global Kokkos::fence() -- not an
// execution-space instance's fence() -- is a DEVICE-wide synchronisation: in Kokkos 5.1.1 it is
// Cuda::impl_static_fence -> cudaDeviceSynchronize (HIP: hipDeviceSynchronize) on every device this
// Kokkos used, so it also waits for the other modules' streams. On a host backend the kernels are
// already synchronous and the fence changes no number.
// The bug it fixes: CfdDem.update_void_fraction ran compute_void_fraction on this module's stream,
// then flow's exchange_field("eps") packed the ghosts on flow's stream -> stale eps ghosts
// (mpi_polydisperse_moving np=4 on CUDA: rel-err 4.9e-3 vs tol 1e-4 in ~15-30 % of runs). The
// smoothing loop (exchange_field("solidvol") then smooth_solid_volume) is the entry-side twin.
struct HandOff {
  explicit HandOff(const char* who) : who_(who) { Kokkos::fence(label(": enter")); }
  ~HandOff() { Kokkos::fence(label(": exit")); }
  HandOff(const HandOff&) = delete;
  HandOff& operator=(const HandOff&) = delete;

 private:
  std::string label(const char* when) const {
    return std::string("peclet::coupling::") + who_ + when;
  }
  const char* who_;
};
}  // namespace

NB_MODULE(_coupling, m) {
  m.doc() = "CFD-DEM coupling kernels (deposition, drag, momentum feedback) on shared arrays.";
  // Kokkos init + the release-then-finalize atexit hook + finalize() + execution_space (the
  // suite-wide teardown pattern; see the file comment).
  peclet::core::python::install(m);

  m.def(
      "deposit_solid_volume",
      [](nb::ndarray<> pos, nb::ndarray<> rad, nb::ndarray<> solidvol, nb::ndarray<> sdf, double ox,
         double oy, double oz, double h, int ex, int ey, int ez, int g) {
        const HandOff fence("deposit_solid_volume");
        auto sv = flatField(solidvol, "deposit_solid_volume(solidvol)");
        Kokkos::deep_copy(sv, 0.0);
        peclet::coupling::depositSolidVolume((int)pos.shape(0), vec3(pos, "pos"), vecf(rad, "rad"),
                                             sv, flatField(sdf, "sdf"),
                                             gmap(ox, oy, oz, h, ex, ey, ez, g));
      },
      nb::arg("pos"), nb::arg("rad"), nb::arg("solidvol"), nb::arg("sdf"), nb::arg("ox"),
      nb::arg("oy"), nb::arg("oz"), nb::arg("h"), nb::arg("ex"), nb::arg("ey"), nb::arg("ez"),
      nb::arg("g"),
      "Scatter particle volumes (4/3 pi r^3) onto the flat padded `solidvol` buffer (zeroed here), "
      "wall-aware: the hold-up is distributed over the fluid corners only (sdf>=0), reweighted to a "
      "partition of unity so no volume leaks into the solid. Fold ghosts before compute_void_fraction.");

  m.def(
      "smooth_solid_volume",
      [](nb::ndarray<> solidvol, double ox, double oy, double oz, double h, int ex, int ey, int ez,
         int g, int nsweeps, double alpha, int open_faces, double alpha_y, double alpha_z) {
        const HandOff fence("smooth_solid_volume");
        auto sv = flatField(solidvol, "smooth_solid_volume(solidvol)");
        Kokkos::View<double*, MemSpace> owner("peclet::coupling::smooth_tmp", sv.extent(0));
        FlatV tmp(owner.data(), owner.extent(0));  // unmanaged alias: same View type as `sv`
        peclet::coupling::smoothField(sv, tmp, gmap(ox, oy, oz, h, ex, ey, ez, g), nsweeps, alpha,
                                      open_faces, alpha_y, alpha_z);
      },
      nb::arg("solidvol"), nb::arg("ox"), nb::arg("oy"), nb::arg("oz"), nb::arg("h"), nb::arg("ex"),
      nb::arg("ey"), nb::arg("ez"), nb::arg("g"), nb::arg("nsweeps"), nb::arg("alpha") = 1.0 / 6.0,
      nb::arg("open_faces") = 0, nb::arg("alpha_y") = -1.0, nb::arg("alpha_z") = -1.0,
      "Volume-conserving diffusive smoothing of the deposited `solidvol` (MFIX DES_DIFFUSE_WIDTH "
      "analog): nsweeps explicit diffusion sweeps => Gaussian sigma_a=sqrt(2*alpha_a*nsweeps) "
      "CELLS along axis a, i.e. a PHYSICAL sigma of sqrt(2*alpha_a*nsweeps)*h_a. `alpha_y`/"
      "`alpha_z` default to `alpha` (the isotropic kernel, bit for bit); set alpha_a = C/h_a^2 to "
      "realise the physically ISOTROPIC Gaussian the volume-filtering literature prescribes on a "
      "mesh whose cells are boxes. Zero-flux at the domain boundary conserves total solid volume, "
      "and it must be called after folding ghosts, "
      "before compute_void_fraction. `open_faces` (bit 2*axis / 2*axis+1 = minus/plus face): local "
      "faces that are interior MPI rank boundaries read the halo ghost instead of zero-flux — "
      "halo-fill before every sweep (nsweeps=1 per refresh).");

  m.def(
      "compute_void_fraction",
      [](nb::ndarray<> solidvol, nb::ndarray<> eps, double inv_vcell, double eps_min) {
        const HandOff fence("compute_void_fraction");
        peclet::coupling::voidFraction(flatField(solidvol, "solidvol"), flatField(eps, "eps"),
                                       inv_vcell, eps_min);
      },
      nb::arg("solidvol"), nb::arg("eps"), nb::arg("inv_vcell"), nb::arg("eps_min") = 0.05,
      "eps = clamp(1 - solidvol/Vcell, eps_min, 1), elementwise on the flat padded buffers. The "
      "default floor 0.05 is the one CfdDem uses: a division guard, not a packing limit.");

  m.def(
      "cell_velocity",
      [](nb::ndarray<> uf, nb::ndarray<> vf, nb::ndarray<> wf, nb::ndarray<> uc, nb::ndarray<> vc,
         nb::ndarray<> wc, int ex, int ey, int ez, int g, bool staggered) {
        const HandOff fence("cell_velocity");
        peclet::coupling::cellVelocity(flatField(uf, "uf"), flatField(vf, "vf"),
                                       flatField(wf, "wf"), flatField(uc, "uc"),
                                       flatField(vc, "vc"), flatField(wc, "wc"),
                                       gmap(0.0, 0.0, 0.0, 1.0, ex, ey, ez, g), staggered);
      },
      nb::arg("uf"), nb::arg("vf"), nb::arg("wf"), nb::arg("uc"), nb::arg("vc"), nb::arg("wc"),
      nb::arg("ex"), nb::arg("ey"), nb::arg("ez"), nb::arg("g"), nb::arg("staggered"),
      "Gas velocity at the cell centers (uc,vc,wc) from the components as flow stores them: the "
      "mean of "
      "the two faces of the cell on the staggered grid, the value itself otherwise.");

  m.def(
      "compute_drag_feedback",
      [](nb::ndarray<> pos, nb::ndarray<> vel, nb::ndarray<> rad, nb::ndarray<> inv_mass,
         nb::ndarray<> uc, nb::ndarray<> vc, nb::ndarray<> wc, nb::ndarray<> eps, nb::ndarray<> sdf,
         nb::ndarray<> fdrag, nb::ndarray<> ufluid, nb::ndarray<> fx, nb::ndarray<> fy,
         nb::ndarray<> fz, double ox, double oy, double oz, double h, int ex, int ey, int ez, int g,
         double mu, double rho, double inv_vcell, int drag_kind, bool model_b, double dt_exch,
         double gx, double gy, double gz) {
        const HandOff fence("compute_drag_feedback");
        const GridMap mp = gmap(ox, oy, oz, h, ex, ey, ez, g);
        auto Fx = flatField(fx, "fx"), Fy = flatField(fy, "fy"), Fz = flatField(fz, "fz");
        Kokkos::deep_copy(Fx, 0.0);
        Kokkos::deep_copy(Fy, 0.0);
        Kokkos::deep_copy(Fz, 0.0);
        peclet::coupling::computeDragFeedback(
            (int)pos.shape(0), vec3(pos, "pos"), vec3(vel, "vel"), vecf(rad, "rad"),
            vecf(inv_mass, "inv_mass"), flatField(uc, "uc"), flatField(vc, "vc"),
            flatField(wc, "wc"), flatField(eps, "eps"), flatField(sdf, "sdf"), vec3(fdrag, "fdrag"),
            vec3(ufluid, "ufluid"), Fx, Fy, Fz, mp, mu, rho, inv_vcell, drag_kind, model_b, dt_exch,
            gx, gy, gz);
      },
      nb::arg("pos"), nb::arg("vel"), nb::arg("rad"), nb::arg("inv_mass"), nb::arg("uc"),
      nb::arg("vc"), nb::arg("wc"), nb::arg("eps"), nb::arg("sdf"), nb::arg("fdrag"),
      nb::arg("ufluid"), nb::arg("fx"), nb::arg("fy"), nb::arg("fz"), nb::arg("ox"), nb::arg("oy"),
      nb::arg("oz"), nb::arg("h"), nb::arg("ex"), nb::arg("ey"), nb::arg("ez"), nb::arg("g"),
      nb::arg("mu"), nb::arg("rho"), nb::arg("inv_vcell"), nb::arg("drag_kind"),
      nb::arg("model_b") = false, nb::arg("dt_exch") = 0.0, nb::arg("gx") = 0.0,
      nb::arg("gy") = 0.0, nb::arg("gz") = 0.0,
      "Gather the cell-centered gas velocity (uc,vc,wc) and eps at each particle, write that "
      "velocity to "
      "`ufluid` (N,3), evaluate the drag law (0 Stokes, 1 Schiller-Naumann, "
      "2 Ergun, 3 Di Felice, 4 Wen-Yu, 5 Gidaspow, 6 Beetstra, 7 Tang), write the drag force to "
      "`fdrag` "
      "(N,3) and the reaction force density "
      "-F/Vcell onto (fx,fy,fz) (zeroed here). Momentum-conserving. EXPLICIT feedback — use "
      "compute_drag_implicit for stiff (dense-bed) drag.");

  m.def(
      "compute_drag_implicit",
      [](nb::ndarray<> pos, nb::ndarray<> vel, nb::ndarray<> rad, nb::ndarray<> inv_mass,
         nb::ndarray<> uc, nb::ndarray<> vc, nb::ndarray<> wc, nb::ndarray<> eps, nb::ndarray<> sdf,
         nb::ndarray<> fdrag, nb::ndarray<> ufluid, nb::ndarray<> dragbeta, nb::ndarray<> fx,
         nb::ndarray<> fy, nb::ndarray<> fz, double ox, double oy, double oz, double h, int ex,
         int ey, int ez, int g, double mu, double rho, double inv_vcell, int drag_kind,
         bool model_b, double dt_exch, double gx, double gy, double gz) {
        const HandOff fence("compute_drag_implicit");
        const GridMap mp = gmap(ox, oy, oz, h, ex, ey, ez, g);
        auto Db = flatField(dragbeta, "drag_beta"), Fx = flatField(fx, "fx"),
             Fy = flatField(fy, "fy"), Fz = flatField(fz, "fz");
        Kokkos::deep_copy(Db, 0.0);
        Kokkos::deep_copy(Fx, 0.0);
        Kokkos::deep_copy(Fy, 0.0);
        Kokkos::deep_copy(Fz, 0.0);
        peclet::coupling::computeDragImplicit(
            (int)pos.shape(0), vec3(pos, "pos"), vec3(vel, "vel"), vecf(rad, "rad"),
            vecf(inv_mass, "inv_mass"), flatField(uc, "uc"), flatField(vc, "vc"),
            flatField(wc, "wc"), flatField(eps, "eps"), flatField(sdf, "sdf"), vec3(fdrag, "fdrag"),
            vec3(ufluid, "ufluid"), Db, Fx, Fy, Fz, mp, mu, rho, inv_vcell, drag_kind, model_b,
            dt_exch, gx, gy, gz);
      },
      nb::arg("pos"), nb::arg("vel"), nb::arg("rad"), nb::arg("inv_mass"), nb::arg("uc"),
      nb::arg("vc"), nb::arg("wc"), nb::arg("eps"), nb::arg("sdf"), nb::arg("fdrag"),
      nb::arg("ufluid"), nb::arg("drag_beta"), nb::arg("fx"), nb::arg("fy"), nb::arg("fz"),
      nb::arg("ox"), nb::arg("oy"), nb::arg("oz"), nb::arg("h"), nb::arg("ex"), nb::arg("ey"),
      nb::arg("ez"), nb::arg("g"), nb::arg("mu"), nb::arg("rho"), nb::arg("inv_vcell"),
      nb::arg("drag_kind"), nb::arg("model_b") = false, nb::arg("dt_exch") = 0.0,
      nb::arg("gx") = 0.0, nb::arg("gy") = 0.0, nb::arg("gz") = 0.0,
      "Implicit (semi-implicit) drag: writes `fdrag` (particle force) and `ufluid` (gas velocity "
      "at the particle) and deposits the linear-drag "
      "coefficient density onto `drag_beta` and the target beta*u_p onto (fx,fy,fz) (all zeroed "
      "here) for flow.enable_drag() to treat -beta*(u-u_p) implicitly. Stable for stiff beds.");
}
