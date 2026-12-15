# Run on an NVIDIA machine (Windows), from the repo root:
#   powershell -ExecutionPolicy Bypass -File bench/run_gpu_checks.ps1
# Builds with CUDA, runs all tests, then the benchmark. The full log is always
# saved to bench/results/; the script exits NON-ZERO if any step fails.
$ErrorActionPreference = "Continue"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
New-Item -ItemType Directory -Force bench/results | Out-Null
$script:out = "bench/results/gpu-checks-$stamp.txt"
$script:failed = $false

# Log/Invoke-Step must emit NOTHING to the pipeline except Invoke-Step's boolean
# result, so output goes to the file and the host only.
function Log($t) { "$t" | Out-File -FilePath $script:out -Append -Encoding utf8; Write-Host "$t" }

# Run a native command, tee all output to the log, return $true on exit code 0.
function Invoke-Step([string]$name, [string]$exe, [string[]]$cmdArgs) {
  Log "== ${name}: $exe $($cmdArgs -join ' ')"
  $global:LASTEXITCODE = 0
  if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
    Log "!! $name FAILED ($exe not found)"; $script:failed = $true; return $false
  }
  & $exe @cmdArgs 2>&1 | ForEach-Object { "$_" | Out-File -FilePath $script:out -Append -Encoding utf8; Write-Host "$_" }
  $rc = $LASTEXITCODE
  if ($rc -ne 0) { Log "!! $name FAILED (exit $rc)"; $script:failed = $true; return $false }
  return $true
}

Log "== date: $(Get-Date -Format o)"
Log "== git: $(git rev-parse HEAD)"
Log "== os: $((Get-CimInstance Win32_OperatingSystem).Caption)"
Log "== cpu: $((Get-CimInstance Win32_Processor).Name)"
[void](Invoke-Step "nvidia-smi" "nvidia-smi" @())
[void](Invoke-Step "nvcc" "nvcc" @("--version"))

$ok = Invoke-Step "configure" "cmake" @("-S", ".", "-B", "build-cuda", "-DHYDRO_BUILD_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release")
if ($ok) { $ok = Invoke-Step "build" "cmake" @("--build", "build-cuda", "--config", "Release", "-j") }
if ($ok) {
  $ok = Invoke-Step "ctest" "ctest" @("--test-dir", "build-cuda", "-C", "Release", "--output-on-failure", "--no-tests=error", "-V")
  if ($ok) {
    $bench = Get-ChildItem build-cuda -Recurse -Filter "hydro_bench_grid.exe" | Select-Object -First 1
    if ($bench) {
      $csv = "bench/results/grid_vs_naive-$stamp.csv"
      Log "== bench grid vs naive -> $csv"
      & $bench.FullName 20 2>>$script:out | Out-File -Encoding utf8 $csv
      if ($LASTEXITCODE -ne 0) { Log "!! bench FAILED (exit $LASTEXITCODE)"; $script:failed = $true }
      Log (Get-Content $csv | Out-String)
    } else { Log "!! bench executable not found"; $script:failed = $true }
  } else { Log "-- tests failed: benchmark skipped (numbers from a failing build are meaningless)" }
} else { Log "-- configure/build failed: tests and benchmark skipped" }

Log "Log saved to $script:out (commit it and send it back)"
if ($script:failed) { Log "RESULT: FAILED"; exit 1 }
Log "RESULT: OK"; exit 0
