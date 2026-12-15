// GPU-vs-CPU reference comparison. REQUIRES an NVIDIA GPU; not run in CI.
// Compares density, pressure and acceleration after one field evaluation.
#include <cmath>
#include <cstdio>
#include "hydro/sph_cpu.h"
#include "hydro/sph_cuda.h"

static float rel_err(float a, float b) { return std::fabs(a - b) / (std::fabs(b) + 1e-3f); }

int main() {
  hydro::SimConfig cfg;
  const float s = cfg.h * 0.5f;
  const float lo[3] = {0.1f, 0.1f, 0.1f}, hi[3] = {0.34f, 0.34f, 0.34f};
  hydro::Particles ref = hydro::make_block(lo, hi, s, 4096);
  // Perturb velocities deterministically so the viscosity term is exercised.
  for (size_t i = 0; i < ref.size(); ++i) {
    ref.vx[i] = 0.1f * std::sin(0.37f * i); ref.vy[i] = 0.1f * std::cos(0.11f * i);
  }
  cfg.particle_count = static_cast<std::uint32_t>(ref.size());
  hydro::cuda::NaiveSolver gpu(cfg, ref);
  gpu.compute_fields();
  hydro::Particles out; gpu.download(out);
  hydro::cpu::compute_density_pressure(cfg, ref);
  hydro::cpu::compute_forces(cfg, ref);

  const float tol = 1e-3f;
  float worst = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::fmax(worst, rel_err(out.rho[i], ref.rho[i]));
    worst = std::fmax(worst, rel_err(out.ax[i], ref.ax[i]));
    worst = std::fmax(worst, rel_err(out.ay[i], ref.ay[i]));
    worst = std::fmax(worst, rel_err(out.az[i], ref.az[i]));
  }
  std::printf("n=%zu worst relative error = %.3e (tol %.1e)\n", ref.size(), worst, tol);
  return worst < tol ? 0 : 1;
}
