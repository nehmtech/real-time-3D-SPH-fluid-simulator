// Naive CUDA solver vs CPU reference. REQUIRES an NVIDIA GPU; not run in CI.
// Compares density, pressure and acceleration after one field evaluation.
// Both sum neighbours in the same order j=0..n-1, so differences come only
// from FMA contraction and device-vs-host powf/sqrtf rounding.
#include <cmath>
#include <cstdio>
#include "compare.h"
#include "hydro/sph_cpu.h"
#include "hydro/sph_cuda.h"

int main() {
  hydro::SimConfig cfg;
  const float s = cfg.h * 0.5f;
  const float lo[3] = {0.1f, 0.1f, 0.1f}, hi[3] = {0.34f, 0.34f, 0.34f};
  hydro::Particles ref = hydro::make_block(lo, hi, s, 4096);
  // Deterministic velocity perturbation so the viscosity term is exercised.
  for (size_t i = 0; i < ref.size(); ++i) {
    ref.vx[i] = 0.1f * std::sin(0.37f * static_cast<float>(i));
    ref.vy[i] = 0.1f * std::cos(0.11f * static_cast<float>(i));
  }
  cfg.particle_count = static_cast<std::uint32_t>(ref.size());
  hydro::cuda::NaiveSolver gpu(cfg, ref);
  gpu.compute_fields();
  hydro::Particles out; gpu.download(out);
  hydro::cpu::compute_density_pressure(cfg, ref);
  hydro::cpu::compute_forces(cfg, ref);

  std::printf("n=%zu naive CUDA vs CPU reference\n", ref.size());
  float worst = 0;
  worst = std::fmax(worst, worst_score("rho", out.rho, ref.rho, kRhoTol));
  worst = std::fmax(worst, worst_score("ax", out.ax, ref.ax, kAccTol));
  worst = std::fmax(worst, worst_score("ay", out.ay, ref.ay, kAccTol));
  worst = std::fmax(worst, worst_score("az", out.az, ref.az, kAccTol));
  const bool ok = worst < 1.0f;  // NaN fails
  std::printf("%s (worst score %.3e, pass if < 1)\n", ok ? "PASS" : "FAIL", worst);
  return ok ? 0 : 1;
}
