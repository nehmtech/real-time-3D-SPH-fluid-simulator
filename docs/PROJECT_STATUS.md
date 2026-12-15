# HydroGPU — project status brief

> Project summary, updated at the end of each milestone (this file is the source
> of truth; the repo history is the evidence).

**Repository:** https://github.com/nehmtech/real-time-3D-SPH-fluid-simulator
**Owner:** nehmtech · **License:** MIT

## Summary

```
PROJECT: HydroGPU — hybrid CUDA-to-WebGPU real-time 3D SPH (Smoothed Particle
Hydrodynamics) fluid engine. Portfolio project for Senior GPU Programmer roles
(CUDA, WebGPU, GLSL, C++).
REPO: https://github.com/nehmtech/real-time-3D-SPH-fluid-simulator

WHAT IT IS: A CUDA SPH simulator (uniform-grid spatial hashing, radix sort,
Poly6/Spiky/Viscosity kernels, Tait EOS, symplectic integration) that streams
quantized frames over WebSocket to a browser, rendered with WebGPU (screen-space
fluid rendering) with a browser-only WebGPU-compute SPH fallback and replay mode.
Shaders authored in GLSL 450 -> SPIR-V -> WGSL (naga). Optional Wasm codec.

HONESTY RULE: no performance number goes in the README unless produced by a
script in /bench that was actually run, with machine+GPU recorded. Development
machine has NO NVIDIA GPU (Intel UHD 620), so CUDA code is unverified until the
owner runs bench/run_gpu_checks on an NVIDIA machine (CI had not run as of 2026-12-15: GitHub reported a billing lock) and all GPU results are TODO until then.

COMPLETED (as of 2026-12-15):
- Milestone 1: repo scaffold, CMake (options HYDRO_BUILD_CUDA/SERVER/TESTS),
  GitHub Actions CI, docs skeleton, environment report, MIT license. PUSHED.
- Milestone 2 (CPU part verified, CUDA part not): the C++ core was compiled with
  g++ on Linux on 2026-12-15 and the `config` and `sph_cpu` tests passed
  (interior density ratio 1.0098) - reported by the owner; the log is not in the
  repo yet. The CUDA code has NOT been compiled or run. Contents:
  SoA particles, shared host/device smoothing kernels, CPU O(n^2) reference
  (density, Tait pressure, pressure+viscosity forces, integration), CPU sanity
  tests, naive CUDA O(n^2) baseline kernels with CUDA-event timings, and a
  GPU-vs-CPU comparison test (needs NVIDIA GPU to run).

- Milestone 3 (code present from an early start, UNREVIEWED and unverified;
  not part of the verified scope - milestone 3 formally begins after milestone 2
  is verified on a GPU): uniform-grid spatial hash, Thrust
  radix sort, double-buffered gather, cell start/end table, 27-cell neighbour
  loops, grid_vs_cpu test and a grid-vs-naive benchmark (no results yet).

NOT DONE YET: server/wire format/pinned memory/streams
(M4), WebGPU client (M5), GLSL->WGSL + screen-space rendering (M6), interpolation/
culling/replay/browser SPH fallback (M7), profiling-driven optimization (M8),
Wasm bridge + native viewer (M9), README polish/results/deploy (M10).

NO MEASURED RESULTS EXIST YET.
```

## Verification status

| Item | State |
|---|---|
| Web TypeScript build | Built locally (`npm run build`) |
| C++ core + CPU tests (`config`, `sph_cpu`) | **Pass** - g++ on Linux, 2026-12-15, owner-reported. TODO: commit the log (e.g. `docs/evidence/cpu-tests-2026-12-15.txt`) |
| `ctest` discovery | Fixed: `enable_testing()` now in root CMakeLists; `--no-tests=error` everywhere so "no tests found" fails |
| CUDA code (naive + grid) | **Never compiled, never run.** Reviewed by eye only |
| GPU-vs-CPU tests (`gpu_vs_cpu`, `grid_vs_cpu`) | Written, **not run**. TODO: `bash bench/run_gpu_checks.sh` (or `.ps1`) on an NVIDIA machine |
| GitHub Actions | Configured. Runs on 2026-12-15 failed with "account is locked due to a billing issue" before any step started - no CI result exists yet |
| Benchmarks | None |

## Milestone log

| # | Milestone | Status |
|---|---|---|
| 1 | Scaffold, CMake, CI, docs | Done, pushed |
| 2 | CPU reference + CUDA naive + comparison test | CPU part tested and passing; CUDA part awaiting first GPU build |
| 3–10 | planned | Not started |
