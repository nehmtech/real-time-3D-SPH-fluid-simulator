// Benchmark: naive O(n^2) vs uniform-grid solver. Prints CSV with the GPU name.
// Run on an NVIDIA machine; see docs/GPU_TESTING.md. Nothing here is measured
// until you run it: do not copy numbers anywhere that were not produced by it.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>
#include "hydro/sph_cuda.h"
#include "hydro/sph_grid.h"

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static int run(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
  if (iters < 1) { std::fprintf(stderr, "usage: hydro_bench_grid [iterations >= 1]\n"); return 2; }
  const int naive_max = 65536;  // naive is O(n^2); skip beyond this
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    std::fprintf(stderr, "no CUDA device available\n");
    return 1;
  }
  std::fprintf(stderr, "GPU: %s (cc %d.%d), iters=%d (median of timed iterations, 3 warmup)\n",
               prop.name, prop.major, prop.minor, iters);
  std::printf("gpu,n,solver,median_fields_ms,hash_ms,sort_ms,reorder_ms,cells_ms,density_ms,force_ms\n");

  // Exact cubes of side^3 particles at spacing h/2 (index-based lattice, so the
  // count is exactly side^3 on every platform).
  for (int side : {16, 25, 40, 64, 100}) {
    const int n = side * side * side;
    hydro::SimConfig cfg;
    const float s = cfg.h * 0.5f;
    const float extent = static_cast<float>(side - 1) * s;
    const float lo[3] = {0.02f, 0.02f, 0.02f}, hi[3] = {0.02f + extent, 0.02f + extent, 0.02f + extent};
    cfg.domain_min[0] = cfg.domain_min[1] = cfg.domain_min[2] = 0.0f;
    cfg.domain_max[0] = cfg.domain_max[1] = cfg.domain_max[2] = 0.02f + extent + 0.1f;
    hydro::Particles ps = hydro::make_block(lo, hi, s, static_cast<std::size_t>(n));
    if (static_cast<int>(ps.size()) != n) { std::fprintf(stderr, "lattice produced %zu, expected %d\n", ps.size(), n); return 1; }
    cfg.particle_count = static_cast<std::uint32_t>(ps.size());

    if (n <= naive_max) {
      hydro::cuda::NaiveSolver sol(cfg, ps);
      std::vector<float> tot, d, f;
      for (int i = 0; i < 3 + iters; ++i) {
        auto t = sol.compute_fields();
        if (i >= 3) { tot.push_back(t.density_ms + t.force_ms); d.push_back(t.density_ms); f.push_back(t.force_ms); }
      }
      std::printf("\"%s\",%zu,naive,%.4f,,,,,%.4f,%.4f\n", prop.name, ps.size(), median(tot), median(d), median(f));
    }
    {
      hydro::cuda::GridSolver sol(cfg, ps);
      std::vector<float> tot, h, so, r, c, d, f;
      for (int i = 0; i < 3 + iters; ++i) {
        auto t = sol.compute_fields();
        if (i >= 3) {
          tot.push_back(t.fields_total_ms()); h.push_back(t.hash_ms); so.push_back(t.sort_ms);
          r.push_back(t.reorder_ms); c.push_back(t.cells_ms); d.push_back(t.density_ms); f.push_back(t.force_ms);
        }
      }
      std::printf("\"%s\",%zu,grid,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", prop.name, ps.size(), median(tot),
                  median(h), median(so), median(r), median(c), median(d), median(f));
    }
    std::fflush(stdout);
  }
  return 0;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "benchmark failed: %s\n", e.what());
    return 1;
  }
}
