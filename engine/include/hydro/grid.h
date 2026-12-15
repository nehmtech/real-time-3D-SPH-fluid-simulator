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
  long long num_cells() const { return static_cast<long long>(dim[0]) * dim[1] * dim[2]; }
};

inline GridParams make_grid(const SimConfig& c) {
  GridParams g;
  g.inv_cell = 1.0f / c.h;
  for (int d = 0; d < 3; ++d) {
    g.origin[d] = c.domain_min[d];
    // Computed in double and clamped so a huge domain/tiny h cannot overflow int;
    // the solver rejects grids with too many cells (see GridSolver).
    const double cells = std::ceil(static_cast<double>(c.domain_max[d] - c.domain_min[d]) / c.h);
    g.dim[d] = cells < 1.0 ? 1 : (cells > 1048576.0 ? 1048576 : static_cast<int>(cells));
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
