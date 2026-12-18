# Web client

TypeScript + WebGPU, no UI framework (Vite is used only to bundle). Source: `web/`.

![Replay mode](images/web-replay.png)
![Browser SPH mode](images/web-browser-sim.png)

## Run it
```
cd web
npm install
npm run dev          # dev server (Chrome/Edge with WebGPU)
npm run build        # type-check + static bundle in web/dist (serve it from any static host)
npm test             # unit + GPU tests (GPU tests skip if no adapter is available)
npm run replay       # re-record public/replay.hydrorec with the WGSL simulation
npm run smoke        # drives real headless Chrome against `vite preview`; needs Chrome
```

## Modes
| Mode | What runs | Needs |
|---|---|---|
| **replay** (default) | `public/replay.hydrorec` (120 frames, 3,750 particles, recorded from the WGSL simulation) is dequantized, interpolated and drawn | nothing: static hosting works |
| **browser SPH** | the SPH simulation itself runs in WGSL compute shaders (8,625 particles) | WebGPU |
| **live** | binary frames from the CUDA server over WebSocket (`docs/protocol.md`); controls go back as JSON | the server (**not built yet**) |

Controls: drag = orbit, wheel = zoom, shift+drag = push the fluid (browser SPH applies an
acceleration to nearby particles; live mode sends a `splash` message). Pause / reset buttons.

## Pipeline per frame
1. **Source**: replay position, a pair of received frames, or the simulation's buffer.
2. **`InterpPass`** (`src/gpu/frame_pass.ts`, `k_interp`): reads the quantized `u16` positions
   straight from the received bytes, dequantizes and blends two frames by `alpha`. Render rate is
   independent of the source frame rate (`src/net/interpolator.ts` shows frames one interval late
   so there is always a next frame; it holds the newest frame rather than extrapolating).
3. **`CullPass`** (`k_cull`, `k_finish`): frustum-culls into a compacted buffer with an atomic
   counter and writes the indirect-draw arguments, so the CPU never learns the visible count.
4. **`PointRenderer`**: camera-facing sprites shaded as lit spheres, coloured by speed, one
   `drawIndirect`.

Browser SPH (`src/shaders/sph.wgsl.ts`): uniform grid with per-cell linked lists built by atomics
(`clear -> build -> density -> force -> integrate`), same formulas as the engine. Stiffness is
higher than the engine default (see `src/sim/params.ts` for the CFL reasoning).

## Verified (all runnable here: `npm test`, `npm run smoke`)
| Check | Result |
|---|---|
| All WGSL shaders compile (real Dawn compiler; a deliberately broken shader is rejected) | pass |
| WGSL SPH fields vs a CPU reference, 729 jittered particles with random velocities | worst error scores 3.3e-4 (density) and 1.9e-2 (acceleration), pass if < 1 |
| Dam break, 3,750 particles, 960 steps | finite, inside the domain, centre of mass y 0.260 -> 0.039, peak speed 8.9 m/s (< 14.5 m/s sound speed) |
| GPU dequantize + interpolate vs CPU decode + lerp | max difference 3.6e-7 |
| GPU frustum culling vs CPU frustum test, 5,000 random points | 1,063 kept by both, identical sets |
| Wire codec, replay file, interpolator, camera/frustum, control-message parsing, telemetry formatting | 24 tests, all pass |
| Real Chrome (headless, WebGPU) loads the built app in replay and browser-SPH modes | HUD populated, particles drawn, no console errors ([log](../bench/results/web-smoke-20261218.txt)) |

## Measured performance (honest)
Only from `bench/results/web-smoke-20261218.txt`: **Intel UHD 620 (integrated), headless Chrome 159,
1258x566.** Replay ran at 42-54 FPS and browser SPH (8 substeps/frame, 8,625 particles) at about
30 FPS; the figure varied between runs. **The 60+ FPS target has not been demonstrated.**
TODO: run `npm run smoke` (or open the page) on a discrete GPU and record the result.
The HUD does not measure browser-side GPU time; it prints `n/a` for anything it does not measure.

## Not done / limitations
- **Live mode is untested end to end**: there is no server yet. The client side (WebSocket,
  frame validation, interpolation) is covered by unit tests only.
- Point sprites only: the **screen-space fluid renderer and the GLSL -> SPIR-V -> WGSL pipeline
  (milestone 6) are not built**. The shaders here are authored directly in WGSL.
- Replay frames carry no server kernel timings (they are `0` = not measured, shown as `n/a`).
- The browser simulation reflects particles at the box walls; there are no boundary particles,
  so density near walls is under-estimated (a known SPH limitation, same as the engine).
- Node tests need Dawn's Node bindings (`webgpu` package); without an adapter the GPU tests skip.
  Note for anyone extending them: keep the adapter/instance referenced (see `web/test/gpu_env.ts`),
  and do not call `queue.onSubmittedWorkDone()` there, it crashes that binding.
