#pragma once
// Uniform spatial-hash grid parameters. Cell edge == smoothing radius h, so all
// neighbours of a particle lie in its own cell plus the 26 surrounding ones.
#include <cmath>
#include "hydro/config.h"
#include "hydro/sph_kernels.h"

namespace hydro {

struct GridParams {
  float origin[3];
  float inv_cell;
  int dim[3];
  int num_cells() const { return dim[0] * dim[1] * dim[2]; }
};

inline GridParams make_grid(const SimConfig& c) {
  GridParams g;
  g.inv_cell = 1.0f / c.h;
  for (int d = 0; d < 3; ++d) {
    g.origin[d] = c.domain_min[d];
    g.dim[d] = static_cast<int>(std::ceil((c.domain_max[d] - c.domain_min[d]) / c.h));
    if (g.dim[d] < 1) g.dim[d] = 1;
  }
  return g;
}

// Clamped cell coordinate along one axis (particles are kept inside the domain
// by the boundary handling; clamping makes the edge case safe).
HYDRO_HD int cell_coord(float v, float origin, float inv_cell, int dim) {
  int c = static_cast<int>(std::floor((v - origin) * inv_cell));
  return c < 0 ? 0 : (c >= dim ? dim - 1 : c);
}

HYDRO_HD int cell_index(int cx, int cy, int cz, const int dim[3]) {
  return (cz * dim[1] + cy) * dim[0] + cx;
}

}  // namespace hydro
