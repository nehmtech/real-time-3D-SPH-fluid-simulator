// Grid solver vs CPU naive reference, and vs the naive CUDA solver.
// REQUIRES an NVIDIA GPU; not run in CI. Summation order differs between
// solvers, so agreement is within a float tolerance, not bit-exact.
#include <cmath>
#include <cstdio>
#include "hydro/sph_cpu.h"
#include "hydro/sph_cuda.h"
#include "hydro/sph_grid.h"

static float rel_err(float a, float b) { return std::fabs(a - b) / (std::fabs(b) + 1e-3f); }

static float worst_diff(const hydro::Particles& a, const hydro::Particles& b) {
  float w = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    w = std::fmax(w, rel_err(a.rho[i], b.rho[i]));
    w = std::fmax(w, rel_err(a.ax[i], b.ax[i]));
    w = std::fmax(w, rel_err(a.ay[i], b.ay[i]));
    w = std::fmax(w, rel_err(a.az[i], b.az[i]));
  }
  return w;
}

int main() {
  hydro::SimConfig cfg;
  const float s = cfg.h * 0.5f;
  const float lo[3] = {0.1f, 0.1f, 0.1f}, hi[3] = {0.5f, 0.5f, 0.5f};
  hydro::Particles ref = hydro::make_block(lo, hi, s, 8192);
  for (size_t i = 0; i < ref.size(); ++i) {
    ref.vx[i] = 0.1f * std::sin(0.37f * i); ref.vy[i] = 0.1f * std::cos(0.11f * i);
  }
  cfg.particle_count = static_cast<std::uint32_t>(ref.size());

  hydro::cuda::GridSolver grid(cfg, ref);
  grid.compute_fields();
  hydro::Particles g; grid.download(g);

  hydro::cuda::NaiveSolver naive(cfg, ref);
  naive.compute_fields();
  hydro::Particles nv; naive.download(nv);

  hydro::cpu::compute_density_pressure(cfg, ref);
  hydro::cpu::compute_forces(cfg, ref);

  const float tol = 1e-3f;
  const float e_cpu = worst_diff(g, ref), e_naive = worst_diff(g, nv);
  std::printf("n=%zu grid-vs-cpu worst=%.3e  grid-vs-naiveCUDA worst=%.3e (tol %.1e)\n",
              ref.size(), e_cpu, e_naive, tol);
  int fail = (e_cpu < tol && e_naive < tol) ? 0 : 1;

  // Stepping must keep every particle finite and inside the domain, and keep
  // the id permutation intact (download returns original order).
  for (int i = 0; i < 20; ++i) grid.step();
  hydro::Particles after; grid.download(after);
  for (size_t i = 0; i < after.size(); ++i) {
    const bool ok = std::isfinite(after.x[i]) && std::isfinite(after.y[i]) && std::isfinite(after.z[i]) &&
                    after.x[i] >= 0 && after.x[i] <= 1 && after.y[i] >= 0 && after.y[i] <= 1 &&
                    after.z[i] >= 0 && after.z[i] <= 1;
    if (!ok) { std::printf("particle %zu invalid after stepping\n", i); fail = 1; break; }
  }
  return fail;
}
