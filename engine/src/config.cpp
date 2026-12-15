#include "hydro/config.h"

namespace hydro {

float SimConfig::particle_mass() const {
  const float spacing = h * 0.5f;
  return rest_density * spacing * spacing * spacing;
}

bool SimConfig::valid() const {
  if (particle_count == 0 || h <= 0.0f || rest_density <= 0.0f || dt <= 0.0f) return false;
  for (int i = 0; i < 3; ++i)
    if (domain_max[i] <= domain_min[i]) return false;
  return true;
}

}  // namespace hydro
