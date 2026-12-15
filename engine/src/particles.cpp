#include "hydro/particles.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace hydro {

void Particles::resize(std::size_t n) {
  for (auto* v : {&x, &y, &z, &vx, &vy, &vz, &rho, &p, &ax, &ay, &az}) v->assign(n, 0.0f);
}

bool Particles::consistent() const {
  const std::size_t n = x.size();
  for (const auto* v : {&y, &z, &vx, &vy, &vz, &rho, &p, &ax, &ay, &az})
    if (v->size() != n) return false;
  return true;
}

// Positions are computed as lo + index*spacing (not by repeated addition), so
// the particle count is exact and identical on every compiler/platform. All
// arrays are sized in one place (resize), so they can never disagree.
Particles make_block(const float lo[3], const float hi[3], float spacing, std::size_t max_count) {
  Particles ps;
  if (!(spacing > 0.0f) || max_count == 0) return ps;

  std::size_t dims[3];
  for (int d = 0; d < 3; ++d) {
    const float span = hi[d] - lo[d];
    if (!(span >= 0.0f)) return ps;  // also rejects NaN
    // +1e-3 absorbs float error so that e.g. 0.24/0.02 = 11.999999 still gives 13 points.
    const double pts = std::floor(static_cast<double>(span) / spacing + 1e-3);
    dims[d] = static_cast<std::size_t>(std::min(pts, 4294967295.0)) + 1;  // clamp: avoids UB on huge ratios
  }
  std::size_t total = 1;  // saturating product, capped at max_count
  for (int d = 0; d < 3; ++d) {
    if (total > max_count / dims[d]) { total = max_count; break; }
    total *= dims[d];
  }
  const std::size_t n = std::min(total, max_count);

  ps.resize(n);
  for (std::size_t k = 0; k < n; ++k) {  // x fastest, then y, then z
    const std::size_t ix = k % dims[0], iy = (k / dims[0]) % dims[1], iz = k / (dims[0] * dims[1]);
    ps.x[k] = lo[0] + static_cast<float>(ix) * spacing;
    ps.y[k] = lo[1] + static_cast<float>(iy) * spacing;
    ps.z[k] = lo[2] + static_cast<float>(iz) * spacing;
  }
  return ps;
}

void validate_inputs(const SimConfig& cfg, const Particles& ps, bool require_inside_domain) {
  if (!cfg.valid()) throw std::invalid_argument("hydro: invalid SimConfig (check h, rest_density, dt, domain)");
  if (ps.size() == 0) throw std::invalid_argument("hydro: no particles");
  if (!ps.consistent()) throw std::invalid_argument("hydro: particle arrays have different sizes");
  if (!require_inside_domain) return;
  for (std::size_t i = 0; i < ps.size(); ++i) {
    const float pos[3] = {ps.x[i], ps.y[i], ps.z[i]};
    for (int d = 0; d < 3; ++d)
      if (!(pos[d] >= cfg.domain_min[d] && pos[d] <= cfg.domain_max[d]))  // also rejects NaN
        throw std::invalid_argument("hydro: particle " + std::to_string(i) + " is outside the simulation domain");
  }
}

}  // namespace hydro
