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
  void resize(std::size_t n);     // sizes and zeroes every array
  bool consistent() const;        // all arrays have the same length
};

// Fills the box [lo, hi] (inclusive) with a regular lattice: exactly
// (floor((hi-lo)/spacing)+1) points per axis, x fastest, truncated to at most
// `max_count` particles. Returns an empty set for non-positive spacing or hi<lo.
Particles make_block(const float lo[3], const float hi[3], float spacing, std::size_t max_count);

// Throws std::invalid_argument on an invalid config, empty/inconsistent arrays, or
// (if requested) particles outside the domain. Called by the CUDA solvers: the grid
// clamps out-of-domain particles into edge cells, which would silently give wrong
// neighbours, so such input is rejected instead.
void validate_inputs(const SimConfig& cfg, const Particles& ps, bool require_inside_domain);

}  // namespace hydro
