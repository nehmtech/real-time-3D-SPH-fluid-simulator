// CPU reference sanity tests (run in CI, no GPU needed).
#include <cmath>
#include <cstdio>
#include "hydro/sph_cpu.h"

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL: %s\n", msg); ++fails; } } while (0)

int main() {
  hydro::SimConfig cfg;
  cfg.h = 0.04f;
  const float s = cfg.h * 0.5f;  // lattice spacing the mass is derived for
  const float lo[3] = {0, 0, 0}, hi[3] = {0.24f, 0.24f, 0.24f};
  hydro::Particles ps = hydro::make_block(lo, hi, s, 100000);
  CHECK(ps.size() == 13u * 13u * 13u, "lattice must be exactly 13^3 particles");
  cfg.particle_count = static_cast<std::uint32_t>(ps.size());
  hydro::cpu::compute_density_pressure(cfg, ps);

  // Interior particle (centre of block): analytic lattice sum gives ~1.0098*rho0
  // (computed offline from the poly6 sum); allow 3%.
  std::size_t centre = 0; float best = 1e9f;
  for (std::size_t i = 0; i < ps.size(); ++i) {
    const float d = std::fabs(ps.x[i] - 0.12f) + std::fabs(ps.y[i] - 0.12f) + std::fabs(ps.z[i] - 0.12f);
    if (d < best) { best = d; centre = i; }
  }
  const float ratio = ps.rho[centre] / cfg.rest_density;
  std::printf("interior density ratio = %.4f\n", ratio);
  CHECK(std::fabs(ratio - 1.0098f) < 0.03f, "interior density off lattice expectation");

  // Surface particles are under-dense, so their density must be lower.
  CHECK(ps.rho[0] < ps.rho[centre], "corner density should be below interior");

  // Interior force: symmetric neighbourhood => pressure/viscous accel ~ 0, so
  // acceleration ~ gravity.
  hydro::cpu::compute_forces(cfg, ps);
  CHECK(std::fabs(ps.ay[centre] - cfg.gravity[1]) < 0.5f, "interior ay should be ~gravity");
  CHECK(std::fabs(ps.ax[centre]) < 0.5f && std::fabs(ps.az[centre]) < 0.5f, "interior lateral accel ~0");

  // Stepping keeps particles inside the domain.
  for (int i = 0; i < 5; ++i) hydro::cpu::step(cfg, ps);
  for (std::size_t i = 0; i < ps.size(); ++i)
    CHECK(ps.x[i] >= 0 && ps.x[i] <= 1 && ps.y[i] >= 0 && ps.y[i] <= 1 && ps.z[i] >= 0 && ps.z[i] <= 1,
          "particle left domain");
  return fails ? 1 : 0;
}
