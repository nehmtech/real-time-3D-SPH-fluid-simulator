# HydroGPU

Real-time 3D fluid simulation (Smoothed Particle Hydrodynamics) with a CUDA
backend, streamed to a browser and rendered with WebGPU. Built as a
GPU-programming portfolio project. MIT licensed.

## Status at a glance

| Area | State | Evidence |
|---|---|---|
| Repo, CMake, docs | Done | this repo |
| C++ SPH core + CPU reference (O(n²)) | **Tested** | `config` and `sph_cpu` pass; interior density ratio 1.0098 ([log](bench/results/gpu-checks-20261215-164100.txt)) |
| CUDA naive baseline (`engine/src/cuda/sph_naive.cu`) | **Tested on a Tesla T4** | `gpu_vs_cpu` passes against the CPU reference ([log](bench/results/gpu-checks-20261215-164100.txt)) |
| CUDA grid solver (Milestone 3: spatial hash + radix sort) | **Tested on a Tesla T4**; code review pending | `grid_vs_cpu` passes against the CPU reference and the naive solver ([log](bench/results/gpu-checks-20261215-164100.txt)) |
| CI (GitHub Actions) | Configured; **not confirmed running** (account billing lock at last check) | see [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) |
| Benchmarks | Grid vs naive, one GPU | [Results](#results) |
| Server, WebGPU client, shaders, Wasm | Not started | roadmap below |

## What it will be
- `engine/` — SPH simulation core, independent of any renderer (CPU reference + CUDA).
- `server/` — WebSocket frame streaming with pinned memory and CUDA streams.
- `web/` — TypeScript WebGPU client: screen-space fluid rendering, telemetry overlay,
  browser-only WebGPU-compute SPH fallback and replay mode.
- `shaders/` — GLSL 450 → SPIR-V → WGSL pipeline. `wasm/` — optional codec.

Roadmap and per-milestone status: [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md).

## Build and test (no GPU needed for the CPU part)
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure --no-tests=error
```
Expected: 2 tests (`config`, `sph_cpu`) pass.

Web client: `cd web && npm install && npm run build`.

CUDA build + GPU tests + benchmark (needs an NVIDIA GPU and CUDA Toolkit 12.x or 13.x):
```
bash bench/run_gpu_checks.sh                                              # Linux / WSL
powershell -ExecutionPolicy Bypass -File bench/run_gpu_checks.ps1         # Windows
```
Both save a log to `bench/results/` and exit non-zero on any failure.
Full instructions: [docs/GPU_TESTING.md](docs/GPU_TESTING.md).

## Results
Every figure here comes from a script in `bench/` that was actually run.

**Grid vs naive CUDA solver**, Tesla T4 (Google Colab, Linux), CUDA 13.0, driver
580.82.07, commit `f12e237`, 2026-12-15. Median of 20 iterations after 3 warm-up.

| Particles | Naive O(n²) (ms) | Grid (ms) | Speedup |
|---:|---:|---:|---:|
| 4,096 | 0.809 | 0.241 | 3.4x |
| 15,625 | 4.139 | 0.346 | 12.0x |
| 65,536 | 41.233 | 0.582 | 70.9x |
| 262,144 | not run | 1.546 | - |
| 1,048,576 | not run | 6.069 | - |

What is timed: GPU time for one field evaluation (grid: hash, sort, reorder, cell
table, density, forces; naive: density, forces). Integration, data transfer and
rendering are **not** included, so these are not frame rates. The speedup is over
this repo's own unoptimised naive CUDA solver, not over a CPU. The particles are a
regular lattice at rest, not a developed flow.

Raw data: [CSV](bench/results/grid_vs_naive-20261215-164100.csv), [full log](bench/results/gpu-checks-20261215-164100.txt).
Reproduce: `bash bench/run_gpu_checks.sh`.

Environment this was developed on: [docs/environment.md](docs/environment.md).
