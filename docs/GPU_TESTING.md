# Testing on an NVIDIA machine

The development machine has no NVIDIA GPU, so everything CUDA-related is
**written but unverified**. This page is the full checklist for the machine that
can run it. Results from here are the only source of GPU numbers in the README.

## Prerequisites
- NVIDIA GPU + driver (`nvidia-smi` works), CUDA Toolkit 12.x (`nvcc --version`)
- CMake >= 3.24, a host compiler (Windows: Visual Studio 2022 Build Tools "Desktop
  development with C++"; Linux: g++)
- Node 20+ for the web client (Chrome with WebGPU)

## One command (from repo root)
```
git clone https://github.com/nehmtech/real-time-3D-SPH-fluid-simulator.git
cd real-time-3D-SPH-fluid-simulator
# Windows:
powershell -ExecutionPolicy Bypass -File bench/run_gpu_checks.ps1
# Linux / WSL:
bash bench/run_gpu_checks.sh
```
It records `nvidia-smi`, `nvcc`, git commit, OS/CPU, builds with
`-DHYDRO_BUILD_CUDA=ON`, and runs every test, saving
`bench/results/gpu-checks-<timestamp>.txt`.

## What to expect (Milestone 2)
| Test | Pass criterion |
|---|---|
| `config` | exit 0 |
| `sph_cpu` | interior density ratio ≈ 1.0098 (±0.03), interior accel ≈ gravity |
| `gpu_vs_cpu` | prints `worst relative error` < 1e-3 and exits 0 |

If the build fails, a `nvcc`/MSVC error is the most likely cause (this code has
never been compiled). Paste the log file back so it can be fixed.
Set a specific architecture if `native` is unsupported by your CMake:
`-DCMAKE_CUDA_ARCHITECTURES=86` (use your GPU's compute capability).

## Milestone 3 (grid solver + benchmark)
The check script now also runs `hydro_bench_grid` and writes
`bench/results/grid_vs_naive-<timestamp>.csv` (columns: gpu, n, solver, median
fields ms, per-phase ms). Naive is skipped above 65,536 particles (O(n^2)); grid
goes up to 1,048,576 - if that OOMs or is very slow on a small GPU, edit the
`for (int n : {...})` list in `bench/bench_grid_vs_naive.cu`.
| Test | Pass criterion |
|---|---|
| `grid_vs_cpu` | grid vs CPU and grid vs naive-CUDA worst relative error < 1e-3; 20 steps stay finite and in-domain |

## Then
1. Commit `bench/results/*.txt` and push.
2. Use the log to fix issues and fill the README table from
   it. Benchmark scripts for later milestones (grid vs naive, streams, profiling
   with Nsight) are added under `/bench` with their exact commands listed here.

## Known verification gaps (update as they close)
- No C++ or CUDA code has been compiled yet. GitHub Actions is currently blocked
  by an account billing lock on the repository owner's account, so CI has not run.
- No performance numbers exist.
