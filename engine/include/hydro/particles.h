#pragma once
#include <vector>
#include "hydro/config.h"

namespace hydro {

// Structure-of-arrays host particle storage (SoA gives coalesced GPU access).
struct Particles {
  std::vector<float> x, y, z;     // position
  std::vector<float> vx, vy, vz;  // velocity
  std::vector<float> rho, p;      // density, pressure
  std::vector<float> ax, ay, az;  // acceleration (from last force pass)

  std::size_t size() const { return x.size(); }
  void resize(std::size_t n);
};

// Fills a box [lo, hi] with a regular lattice of spacing `spacing`, at most
// `max_count` particles (x fastest). Returns the particles created.
Particles make_block(const float lo[3], const float hi[3], float spacing, std::size_t max_count);

}  // namespace hydro
