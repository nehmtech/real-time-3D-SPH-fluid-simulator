# Run on an NVIDIA machine (Windows). Builds with CUDA, runs all tests, and
# saves a machine-stamped log to bench/results/. Usage (from repo root):
#   powershell -ExecutionPolicy Bypass -File bench/run_gpu_checks.ps1
$ErrorActionPreference = "Continue"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$out = "bench/results/gpu-checks-$stamp.txt"
New-Item -ItemType Directory -Force bench/results | Out-Null
function Log($t) { $t | Tee-Object -FilePath $out -Append }
Log "== date: $(Get-Date -Format o)"
Log "== git: $(git rev-parse HEAD)"
Log "== os: $((Get-CimInstance Win32_OperatingSystem).Caption)"
Log "== cpu: $((Get-CimInstance Win32_Processor).Name)"
Log "== nvidia-smi"; Log (nvidia-smi | Out-String)
Log "== nvcc"; Log (nvcc --version | Out-String)
Log "== configure"; Log (cmake -S . -B build-cuda -DHYDRO_BUILD_CUDA=ON -DCMAKE_BUILD_TYPE=Release | Out-String)
Log "== build";     Log (cmake --build build-cuda --config Release -j | Out-String)
Log "== ctest";     Log (ctest --test-dir build-cuda -C Release --output-on-failure -V | Out-String)
$bench = Get-ChildItem build-cuda -Recurse -Filter "hydro_bench_grid.exe" | Select-Object -First 1
if ($bench) {
  $csv = "bench/results/grid_vs_naive-$stamp.csv"
  Log "== bench grid vs naive -> $csv"
  & $bench.FullName 20 | Out-File -Encoding utf8 $csv
  Log (Get-Content $csv | Out-String)
} else { Log "bench executable not found" }
Log "Saved to $out - commit this file."
