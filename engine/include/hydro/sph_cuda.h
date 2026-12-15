#pragma once
// CUDA backend (compiled only with HYDRO_BUILD_CUDA). Milestone 2: naive O(n^2)
// neighbour search as a correctness baseline; grid + sort arrives in Milestone 3.
#include "hydro/config.h"
#include "hydro/particles.h"

namespace hydro::cuda {

struct KernelTimings { float density_ms = 0, force_ms = 0, integrate_ms = 0; };

class NaiveSolver {
 public:
  NaiveSolver(const SimConfig& cfg, const Particles& initial);
  ~NaiveSolver();
  NaiveSolver(const NaiveSolver&) = delete;
  NaiveSolver& operator=(const NaiveSolver&) = delete;

  // Density+pressure then forces (no integration); results readable via download().
  KernelTimings compute_fields();
  KernelTimings step();  // fields + integrate
  void download(Particles& out) const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace hydro::cuda
