#!/usr/bin/env bash
# Run on an NVIDIA machine (Linux/WSL), from the repo root.
# Builds with CUDA, runs all tests, then the benchmark. The full log is always
# saved to bench/results/; the script exits NON-ZERO if any step fails.
set -u -o pipefail
mkdir -p bench/results
stamp=$(date +%Y%m%d-%H%M%S)
out="bench/results/gpu-checks-$stamp.txt"
failed=0

run() {  # run <label> <command...>: log everything, record failure, never abort the log
  local name=$1; shift
  echo "== $name: $*" | tee -a "$out"
  "$@" 2>&1 | tee -a "$out"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "!! $name FAILED (exit $rc)" | tee -a "$out"; failed=1; fi
  return "$rc"
}

{ echo "== date: $(date -Is)"; echo "== git: $(git rev-parse HEAD)"; echo "== os: $(uname -a)"; } | tee -a "$out"
run nvidia-smi nvidia-smi
run nvcc nvcc --version
if run configure cmake -S . -B build-cuda -DHYDRO_BUILD_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
   && run build cmake --build build-cuda -j; then
  if run ctest ctest --test-dir build-cuda --output-on-failure --no-tests=error -V; then
    csv="bench/results/grid_vs_naive-$stamp.csv"
    b=$(find build-cuda -name hydro_bench_grid -type f | head -1)
    if [ -n "$b" ]; then
      echo "== bench grid vs naive -> $csv" | tee -a "$out"
      "$b" 20 2>>"$out" | tee "$csv" | tee -a "$out"
      [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "!! bench FAILED" | tee -a "$out"; failed=1; }
    else
      echo "!! bench executable not found" | tee -a "$out"; failed=1
    fi
  else
    echo "-- tests failed: benchmark skipped (numbers from a failing build are meaningless)" | tee -a "$out"
  fi
else
  echo "-- configure/build failed: tests and benchmark skipped" | tee -a "$out"
fi
echo "Log saved to $out (commit it and send it back)"
if [ "$failed" -ne 0 ]; then echo "RESULT: FAILED" | tee -a "$out"; exit 1; fi
echo "RESULT: OK" | tee -a "$out"
