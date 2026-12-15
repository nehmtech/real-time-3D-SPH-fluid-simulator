#!/usr/bin/env bash
# Linux/WSL equivalent of run_gpu_checks.ps1. Run from repo root.
set -u
mkdir -p bench/results
out="bench/results/gpu-checks-$(date +%Y%m%d-%H%M%S).txt"
{
  echo "== date: $(date -Is)"; echo "== git: $(git rev-parse HEAD)"; echo "== os: $(uname -a)"
  echo "== nvidia-smi"; nvidia-smi
  echo "== nvcc"; nvcc --version
  cmake -S . -B build-cuda -DHYDRO_BUILD_CUDA=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build build-cuda -j
  ctest --test-dir build-cuda --output-on-failure -V
  csv="bench/results/grid_vs_naive-$(date +%Y%m%d-%H%M%S).csv"
  b=$(find build-cuda -name hydro_bench_grid -type f | head -1)
  echo "== bench grid vs naive -> $csv"; "$b" 20 | tee "$csv"
} 2>&1 | tee "$out"
echo "Saved to $out - commit this file."
