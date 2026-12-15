#pragma once
// CUDA solver with uniform-grid spatial hashing (Milestone 3).
// Pipeline per evaluation: cell hash -> radix sort by cell (Thrust) -> gather
// particles into sorted order (double buffer) -> cell start/end table ->
// density -> force (27-cell neighbour loops) [-> integrate].
#include "hydro/config.h"
#include "hydro/particles.h"

namespace hydro::cuda {

struct GridTimings {
  float hash_ms = 0, sort_ms = 0, reorder_ms = 0, cells_ms = 0;
  float density_ms = 0, force_ms = 0, integrate_ms = 0;
  float fields_total_ms() const { return hash_ms + sort_ms + reorder_ms + cells_ms + density_ms + force_ms; }
};

class GridSolver {
 public:
  GridSolver(const SimConfig& cfg, const Particles& initial);
  ~GridSolver();
  GridSolver(const GridSolver&) = delete;
  GridSolver& operator=(const GridSolver&) = delete;

  GridTimings compute_fields();  // rebuild grid + density/pressure + forces
  GridTimings step();            // compute_fields + integrate
  // Copies back in the ORIGINAL particle order (undoes the sort permutation).
  void download(Particles& out) const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace hydro::cuda
