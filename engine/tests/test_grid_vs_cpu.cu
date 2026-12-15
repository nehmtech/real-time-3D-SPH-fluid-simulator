// Grid solver vs CPU naive reference, and vs the naive CUDA solver.
// REQUIRES an NVIDIA GPU; not run in CI. Summation order differs between
// solvers, so agreement is within a float tolerance, not bit-exact.
#include <cmath>
#include <cstdio>
#include "compare.h"
#include "hydro/sph_cpu.h"
#include "hydro/sph_cuda.h"
#include "hydro/sph_grid.h"

static float worst_diff(const hydro::Particles& a, const hydro::Particles& b) {
  float w = 0;
  w = std::fmax(w, worst_score("rho", a.rho, b.rho, kRhoTol));
  w = std::fmax(w, worst_score("ax", a.ax, b.ax, kAccTol));
  w = std::fmax(w, worst_score("ay", a.ay, b.ay, kAccTol));
  w = std::fmax(w, worst_score("az", a.az, b.az, kAccTol));
  return w;
}

int main() {
  hydro::SimConfig cfg;
  const float s = cfg.h * 0.5f;
  const float lo[3] = {0.1f, 0.1f, 0.1f}, hi[3] = {0.5f, 0.5f, 0.5f};
  hydro::Particles ref = hydro::make_block(lo, hi, s, 8192);
  for (size_t i = 0; i < ref.size(); ++i) {
    ref.vx[i] = 0.1f * std::sin(0.37f * static_cast<float>(i));
    ref.vy[i] = 0.1f * std::cos(0.11f * static_cast<float>(i));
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

  std::printf("n=%zu grid vs CPU reference:\n", ref.size());
  const float e_cpu = worst_diff(g, ref);
  std::printf("grid vs naive CUDA:\n");
  const float e_naive = worst_diff(g, nv);
  int fail = (e_cpu < 1.0f && e_naive < 1.0f) ? 0 : 1;  // score < 1 == within tolerance; NaN fails
  std::printf("%s (scores %.3e / %.3e, pass if < 1)\n", fail ? "FAIL" : "PASS", e_cpu, e_naive);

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
