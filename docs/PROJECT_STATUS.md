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
machine has NO NVIDIA GPU (Intel UHD 620), so CUDA code is verified by running
bench/run_gpu_checks on an NVIDIA machine or a Google Colab GPU runtime. (CI had
not run as of 2026-12-15: GitHub reported a billing lock.)

COMPLETED (as of 2026-12-15):
- Milestone 1: repo scaffold, CMake (options HYDRO_BUILD_CUDA/SERVER/TESTS),
  GitHub Actions CI, docs skeleton, environment report, MIT license. PUSHED.
- Milestone 2 (VERIFIED on a Tesla T4, 2026-12-15, commit f12e237): `config`,
  `sph_cpu` (interior density ratio 1.0098) and `gpu_vs_cpu` pass. Contents:
  SoA particles, shared host/device smoothing kernels, CPU O(n^2) reference
  (density, Tait pressure, pressure+viscosity forces, integration), CPU sanity
  tests, naive CUDA O(n^2) baseline kernels with CUDA-event timings, and a
  GPU-vs-CPU comparison test.

- Milestone 3 (tests and benchmark pass on a Tesla T4, same run; code review
  pending): uniform-grid spatial hash, Thrust
  radix sort, double-buffered gather, cell start/end table, 27-cell neighbour
  loops, grid_vs_cpu test and a grid-vs-naive benchmark.

- Milestone 4, part 1 (wire format only): protocol v1 specified in docs/protocol.md;
  TypeScript codec + control-message validation tested (8 tests, Node 22); C++ codec
  written, NOT yet compiled; both are checked against one shared golden frame.

- Milestones 5 and 7, browser side: WebGPU point renderer, orbit camera, telemetry HUD, replay
  mode (recorded 120-frame file), browser-only SPH in WGSL compute, GPU dequantize/interpolate
  and frustum-culling passes with indirect draw. 24 tests pass, including WGSL-vs-CPU checks
  run on a real GPU through Dawn, and a real-Chrome smoke test. See docs/web-client.md.
  Measured here: Intel UHD 620, 30-54 FPS; the 60 FPS target is NOT yet demonstrated.

NOT DONE YET: server, pinned memory, CUDA streams
(rest of M4), live-mode end-to-end test, screen-space fluid rendering and the
GLSL->SPIR-V->WGSL pipeline (M6), WebGPU client (M5), GLSL->WGSL + screen-space rendering (M6), interpolation/
culling/replay/browser SPH fallback (M7), profiling-driven optimization (M8),
Wasm bridge + native viewer (M9), README polish/results/deploy (M10).

MEASURED (Tesla T4 on Google Colab, CUDA 13.0, median of 20): field evaluation at
65,536 particles 41.233 ms naive vs 0.582 ms grid (70.9x over the repo's own naive
CUDA solver, not a CPU); grid at 1,048,576 particles 6.069 ms. Excludes
integration, transfer and rendering, so NOT a frame rate. Raw data:
bench/results/grid_vs_naive-20261215-164100.csv
```

## Verification status

| Item | State |
|---|---|
| Web TypeScript build | Built locally (`npm run build`) |
| C++ core + CPU tests (`config`, `sph_cpu`) | **Pass** - g++ 13.3, Linux, 2026-12-15 (`bench/results/gpu-checks-20261215-164100.txt`) |
| `ctest` discovery | Fixed: `enable_testing()` now in root CMakeLists; `--no-tests=error` everywhere so "no tests found" fails |
| CUDA code (naive + grid) | **Compiles and runs** - nvcc 13.0.88, Tesla T4, commit `f12e237` |
| GPU-vs-CPU tests (`gpu_vs_cpu`, `grid_vs_cpu`) | **Pass** - worst scores 5.7e-03 and 7.8e-03 (pass if < 1), same log |
| GitHub Actions | Configured. Runs on 2026-12-15 failed with "account is locked due to a billing issue" before any step started - no CI result exists yet |
| Benchmarks | Grid vs naive, 4,096 to 1,048,576 particles, Tesla T4 only (`bench/results/grid_vs_naive-20261215-164100.csv`) |
| Changes after `f12e237` (index-based `make_block`, `validate_inputs`, throwing `CUDA_CHECK`, leak-safe constructors, exact-cube benchmark) | **Written but not compiled or run** - TODO: `bash bench/run_gpu_checks.sh` and commit the new log |
| Wire format: TypeScript codec | **Pass** - `cd web && npm test`, 8/8, Node 22.14 |
| Wire format: C++ codec + `wire_format` test | Written, **not compiled** (no compiler on the dev machine). TODO: `ctest --test-dir build -R wire_format` - must reproduce `engine/tests/data/frame_v1.bin` byte for byte |
| Web client (replay, browser SPH, interpolation, culling, HUD) | **Pass** - `cd web && npm test` 24/24 (WGSL SPH vs CPU reference on a real GPU via Dawn; interpolation 3.6e-7; culling identical sets); `npm run smoke` in real Chrome, no console errors |
| Web client on a discrete GPU / 60 FPS target | **Not measured** (only an Intel UHD 620 is available here) |
| Web client live mode | **Untested end to end** (no server yet) |
| Windows / MSVC CUDA build (`run_gpu_checks.ps1`) | **Not run** |

## Milestone log

| # | Milestone | Status |
|---|---|---|
| 1 | Scaffold, CMake, CI, docs | Done, pushed |
| 2 | CPU reference + CUDA naive + comparison test | Done, verified on a Tesla T4 |
| 3 | Spatial hash + sort + benchmark | Tests and benchmark pass on a Tesla T4; code review pending |
| 4 | Wire format, server, pinned memory, CUDA streams | Wire format done (TS tested, C++ unrun); server/streams not started |
| 5 | WebGPU client: points, camera, telemetry | Done (live mode awaits the server) |
| 6 | GLSL→SPIR-V→WGSL + screen-space fluid rendering | Not started |
| 7 | Interpolation, culling, replay, browser SPH fallback | Done |
| 8–10 | Profiling-driven optimization, Wasm + native viewer, polish | Not started |
