# HydroGPU

Real-time 3D fluid simulation (Smoothed Particle Hydrodynamics) with a CUDA
backend, streamed to a browser and rendered with WebGPU. Built as a
GPU-programming portfolio project. MIT licensed.

## Status at a glance

| Area | State | Evidence |
|---|---|---|
| Repo, CMake, docs | Done | this repo |
| C++ SPH core + CPU reference (O(n²)) | **Compiled and tested** (g++, Linux, 2026-12-15; owner-reported, log not yet committed) | `config` and `sph_cpu` tests pass; interior density ratio 1.0098 |
| CUDA naive baseline (`engine/src/cuda/sph_naive.cu`) | Written, **never compiled or run** | `ctest -R gpu_vs_cpu` on an NVIDIA GPU: see [docs/GPU_TESTING.md](docs/GPU_TESTING.md) |
| CUDA grid solver (Milestone 3) | Written early, **unreviewed, never compiled or run** | same as above |
| CI (GitHub Actions) | Configured; **not confirmed running** (account billing lock at last check) | see [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) |
| Benchmarks | **None.** No performance numbers exist yet. | `bench/` scripts are ready to run |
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

CUDA build + GPU tests + benchmark (needs an NVIDIA GPU and CUDA Toolkit 12.x):
```
bash bench/run_gpu_checks.sh                                              # Linux / WSL
powershell -ExecutionPolicy Bypass -File bench/run_gpu_checks.ps1         # Windows
```
Both save a log to `bench/results/` and exit non-zero on any failure.
Full instructions: [docs/GPU_TESTING.md](docs/GPU_TESTING.md).

## Results
**None yet.** Every figure that appears here will come from a script in `bench/`
that was actually run, with the machine and GPU recorded alongside it.
TODO: run `bench/run_gpu_checks.sh` (or `.ps1`) on an NVIDIA machine.

Environment this was developed on: [docs/environment.md](docs/environment.md).
