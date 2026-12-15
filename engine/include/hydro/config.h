#pragma once
#include <cstdint>

namespace hydro {

// Tunable simulation parameters. Plain struct so it can be shared with CUDA
// kernels and serialized in the wire protocol.
struct SimConfig {
  std::uint32_t particle_count = 65536;
  float h = 0.04f;               // smoothing radius (m)
  float rest_density = 1000.0f;  // kg/m^3
  float viscosity = 0.05f;       // dynamic viscosity coefficient
  float stiffness = 50.0f;       // Tait EOS B scale
  float gamma = 7.0f;            // Tait EOS exponent
  float gravity[3] = {0.0f, -9.81f, 0.0f};
  float domain_min[3] = {0.0f, 0.0f, 0.0f};
  float domain_max[3] = {1.0f, 1.0f, 1.0f};
  float dt = 0.0005f;

  float particle_mass() const;  // derived from rest density and spacing h/2
  bool valid() const;
};

}  // namespace hydro
