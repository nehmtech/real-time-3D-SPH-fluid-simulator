// Benchmark: naive O(n^2) vs uniform-grid solver. Prints CSV with the GPU name.
// Run on an NVIDIA machine; see docs/GPU_TESTING.md. Nothing here is measured
// until you run it: do not copy numbers anywhere that were not produced by it.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "hydro/sph_cuda.h"
#include "hydro/sph_grid.h"

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
  const int naive_max = 65536;  // naive is O(n^2); skip beyond this
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  std::fprintf(stderr, "GPU: %s (cc %d.%d), iters=%d (median of timed iterations, 3 warmup)\n",
               prop.name, prop.major, prop.minor, iters);
  std::printf("gpu,n,solver,median_fields_ms,hash_ms,sort_ms,reorder_ms,cells_ms,density_ms,force_ms\n");

  for (int n : {4096, 16384, 65536, 262144, 1048576}) {
    hydro::SimConfig cfg;
    const float s = cfg.h * 0.5f;
    const int side = static_cast<int>(std::ceil(std::cbrt(static_cast<double>(n))));
    const float extent = side * s;
    cfg.domain_min[0] = cfg.domain_min[1] = cfg.domain_min[2] = 0.0f;
    cfg.domain_max[0] = cfg.domain_max[1] = cfg.domain_max[2] = extent + 0.1f;
    const float lo[3] = {0.02f, 0.02f, 0.02f}, hi[3] = {extent, extent, extent};
    hydro::Particles ps = hydro::make_block(lo, hi, s, n);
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
