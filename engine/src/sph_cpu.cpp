#include "hydro/sph_cpu.h"
#include <cmath>
#include "hydro/sph_kernels.h"

namespace hydro::cpu {

void compute_density_pressure(const SimConfig& cfg, Particles& ps) {
  const KernelCoeffs k = make_kernel_coeffs(cfg.h);
  const float m = cfg.particle_mass();
  const std::size_t n = ps.size();
  for (std::size_t i = 0; i < n; ++i) {
    float rho = 0.0f;
    for (std::size_t j = 0; j < n; ++j) {  // includes j == i (self contribution)
      const float dx = ps.x[i] - ps.x[j], dy = ps.y[i] - ps.y[j], dz = ps.z[i] - ps.z[j];
      const float r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < k.h2) rho += m * w_poly6(k, r2);
    }
    ps.rho[i] = rho;
    ps.p[i] = tait_pressure(rho, cfg.rest_density, cfg.stiffness, cfg.gamma);
  }
}

void compute_forces(const SimConfig& cfg, Particles& ps) {
  const KernelCoeffs k = make_kernel_coeffs(cfg.h);
  const float m = cfg.particle_mass();
  const std::size_t n = ps.size();
  for (std::size_t i = 0; i < n; ++i) {
    float fx = 0, fy = 0, fz = 0;  // force density (N/m^3)
    for (std::size_t j = 0; j < n; ++j) {
      if (j == i) continue;
      const float dx = ps.x[i] - ps.x[j], dy = ps.y[i] - ps.y[j], dz = ps.z[i] - ps.z[j];
      const float r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= k.h2 || r2 < 1e-12f) continue;
      const float r = std::sqrt(r2);
      const float inv_rho_j = 1.0f / ps.rho[j];
      // pressure: -m (p_i + p_j)/(2 rho_j) grad W
      const float pc = -m * (ps.p[i] + ps.p[j]) * 0.5f * inv_rho_j * spiky_scale(k, r) / r;
      fx += pc * dx; fy += pc * dy; fz += pc * dz;
      // viscosity: mu m (v_j - v_i)/rho_j lap W
      const float vc = cfg.viscosity * m * inv_rho_j * visc_laplacian(k, r);
      fx += vc * (ps.vx[j] - ps.vx[i]);
      fy += vc * (ps.vy[j] - ps.vy[i]);
      fz += vc * (ps.vz[j] - ps.vz[i]);
    }
    const float inv_rho = 1.0f / ps.rho[i];
    ps.ax[i] = fx * inv_rho + cfg.gravity[0];
    ps.ay[i] = fy * inv_rho + cfg.gravity[1];
    ps.az[i] = fz * inv_rho + cfg.gravity[2];
  }
}

void integrate(const SimConfig& cfg, Particles& ps) {
  constexpr float kDamp = 0.3f;  // velocity retained on wall bounce
  for (std::size_t i = 0; i < ps.size(); ++i) {
    float* pos[3] = {&ps.x[i], &ps.y[i], &ps.z[i]};
    float* vel[3] = {&ps.vx[i], &ps.vy[i], &ps.vz[i]};
    const float acc[3] = {ps.ax[i], ps.ay[i], ps.az[i]};
    for (int d = 0; d < 3; ++d) {
      *vel[d] += acc[d] * cfg.dt;
      *pos[d] += *vel[d] * cfg.dt;
      if (*pos[d] < cfg.domain_min[d]) { *pos[d] = cfg.domain_min[d]; *vel[d] *= -kDamp; }
      if (*pos[d] > cfg.domain_max[d]) { *pos[d] = cfg.domain_max[d]; *vel[d] *= -kDamp; }
    }
  }
}

void step(const SimConfig& cfg, Particles& ps) {
  compute_density_pressure(cfg, ps);
  compute_forces(cfg, ps);
  integrate(cfg, ps);
}

}  // namespace hydro::cpu
