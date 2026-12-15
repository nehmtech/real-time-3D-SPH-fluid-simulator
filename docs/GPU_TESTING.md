# Testing on an NVIDIA machine

The development machine has no NVIDIA GPU, so CUDA code is checked elsewhere. This
page is the full checklist. Results from here are the only source of GPU numbers in
the README. Last passing run: Tesla T4, CUDA 13.0, commit `f12e237`, 2026-12-15
([log](../bench/results/gpu-checks-20261215-164100.txt)).

## Prerequisites
- NVIDIA GPU + driver (`nvidia-smi` works), CUDA Toolkit 12.x or 13.x (`nvcc --version`)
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

## No NVIDIA machine? Use Google Colab
Open a notebook, choose Runtime > Change runtime type > T4 GPU, then run:
```
!git clone https://github.com/nehmtech/real-time-3D-SPH-fluid-simulator hydro && cd hydro && bash bench/run_gpu_checks.sh
```
Copy the files out of `hydro/bench/results/` before the runtime disconnects.

## What to expect (Milestone 2)
| Test | Pass criterion |
|---|---|
| `config` | exit 0 |
| `sph_cpu` | interior density ratio within 0.03 of 1.0098, interior accel ≈ gravity |
| `gpu_vs_cpu` | prints per-field worst *score*; pass if every score < 1 (T4 run: 5.7e-03) |

Tolerance (`engine/tests/compare.h`): `|gpu - cpu| <= atol + rtol*|cpu|` with
`rtol = 1e-3` (unchanged from the original per-element tolerance) and a small
absolute floor: `atol = 1e-2` for density (~1e3 kg/m³) and `1e-4 m/s²` for
acceleration. Why: interior particles have near-cancelling forces, so `ax`/`az`
are ~0 and a pure relative error divided by a 1e-3 floor measures float
rounding noise, not correctness. The 1e-4 floor is ~0.25% of a single neighbour
term (~4e-2 m/s²) and ~100x the noise measured on the T4 (largest near-zero `az`
difference about 8e-7 m/s²; the original analytical estimate of 1e-7 was ~8x too
low). If a test fails, the log shows the worst element and its values, so a real
bug can be told apart from a too-tight floor.
A NaN always fails.

The CUDA code has been built with nvcc 13.0 + g++ 13.3, but never with MSVC. If a
build fails, paste the log file back so it can be fixed.
Set a specific architecture if `native` is unsupported by your CMake:
`-DCMAKE_CUDA_ARCHITECTURES=86` (use your GPU's compute capability).

## Milestone 3 (grid solver)
The check script now also runs `hydro_bench_grid` and writes
`bench/results/grid_vs_naive-<timestamp>.csv` (columns: gpu, n, solver, median
fields ms, per-phase ms). Naive is skipped above 65,536 particles (O(n^2)); grid
goes up to 1,048,576 - if that OOMs or is very slow on a small GPU, edit the
`for (int n : {...})` list in `bench/bench_grid_vs_naive.cu`.
| Test | Pass criterion |
|---|---|
| `grid_vs_cpu` | grid vs CPU and grid vs naive-CUDA worst score < 1 (T4 run: 7.8e-03); 20 steps stay finite and in-domain |

## Then
1. Commit `bench/results/*.txt` and push.
2. Use the log to fix issues and fill the README table from
   it. Benchmark scripts for later milestones (grid vs naive, streams, profiling
   with Nsight) are added under `/bench` with their exact commands listed here.

## Known verification gaps (update as they close)
- CUDA results come from one GPU model (Tesla T4) and one toolkit (13.0).
- `run_gpu_checks.ps1` and the Windows/MSVC CUDA build have never been run.
- GitHub Actions: runs on 2026-12-15 failed with "account is locked due to a
  billing issue" before any step started; no CI result exists yet.
- The benchmark uses a lattice at rest; a developed flow has not been measured.
