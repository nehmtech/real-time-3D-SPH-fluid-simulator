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
`-DHYDRO_BUILD_CUDA=ON`, and runs every test (`ctest --no-tests=error`), saving
`bench/results/gpu-checks-<timestamp>.txt`. The log is always written; the
script **exits non-zero** if configure, build, tests or the benchmark fail, ends
with `RESULT: OK` or `RESULT: FAILED`, and skips the benchmark when tests fail.

## What to expect (Milestone 2)
| Test | Pass criterion |
|---|---|
| `config` | exit 0 (already passes on g++/Linux, owner-reported) |
| `sph_cpu` | interior density ratio within 0.03 of 1.0098, interior accel ≈ gravity (already passes on g++/Linux, owner-reported) |
| `gpu_vs_cpu` | **never run.** Prints per-field worst *score*; pass if every score < 1 |

Tolerance (`engine/tests/compare.h`): `|gpu - cpu| <= atol + rtol*|cpu|` with
`rtol = 1e-3` (unchanged from the original per-element tolerance) and a small
absolute floor: `atol = 1e-2` for density (~1e3 kg/m³) and `1e-4 m/s²` for
acceleration. Why: interior particles have near-cancelling forces, so `ax`/`az`
are ~0 and a pure relative error divided by a 1e-3 floor measures float
rounding noise, not correctness. The 1e-4 floor is ~0.25% of a single neighbour
term (~4e-2 m/s²) and ~1000x the analytical estimate of the float noise (~1e-7).
That estimate is **not measured**: if a test fails, the log shows the worst
element and its values, so we can tell a real bug from a too-tight floor.
A NaN always fails.

If the build fails, a `nvcc`/MSVC error is the most likely cause (this code has
never been compiled). Paste the log file back so it can be fixed.
Set a specific architecture if `native` is unsupported by your CMake:
`-DCMAKE_CUDA_ARCHITECTURES=86` (use your GPU's compute capability).

## Milestone 3 code (present early, unreviewed - treat failures here as expected)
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
- CUDA code (naive and grid) has never been compiled or run.
- The CPU tests passed on g++/Linux on 2026-12-15 (owner-reported); the log is not
  committed. TODO: commit it.
- GitHub Actions: runs on 2026-12-15 failed with "account is locked due to a
  billing issue" before any step started; no CI result exists yet.
- No performance numbers exist.
