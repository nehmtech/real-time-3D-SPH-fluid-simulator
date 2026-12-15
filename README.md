# HydroGPU

Real-time 3D SPH fluid simulation: CUDA backend, WebSocket streaming, WebGPU
renderer, plus a browser-only WebGPU-compute fallback.

**Status: Milestone 1 (scaffold).** No benchmark results yet; none will appear
here until they are measured by scripts in `/bench`. See
[docs/environment.md](docs/environment.md) for what this repo has been built
and tested on (no NVIDIA GPU so far).

## Build
```
cmake -S . -B build && cmake --build build && ctest --test-dir build
cd web && npm install && npm run build
```
CUDA: `-DHYDRO_BUILD_CUDA=ON` (needs nvcc). Server: `-DHYDRO_BUILD_SERVER=ON`.

## Layout
`engine/` core · `server/` streaming · `web/` WebGPU client · `shaders/` GLSL ·
`wasm/` codec · `bench/` benchmarks · `docs/` design notes. MIT licensed.
