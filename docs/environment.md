# Environment report (2026-12-15)

Development machine: Windows 11 Pro, Intel UHD Graphics 620.

- `nvidia-smi`: **not found** — no NVIDIA GPU.
- `nvcc`: **not found**.
- Present: git, Node.js, Python 3.12. Missing: cmake, MSVC, emcc, glslang, naga, gh.

Consequences: CUDA code cannot be compiled or run on this machine. All CUDA
results in this repo are **unmeasured** until run on an NVIDIA GPU; see the
`TODO` markers in `/bench`. No performance numbers are reported without a
recorded run.
