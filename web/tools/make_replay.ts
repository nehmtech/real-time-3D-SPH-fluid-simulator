// Records public/replay.hydrorec by running the browser SPH shader headlessly (Node + Dawn).
//   npm run replay
// Frames are written with the same codec the server uses (docs/protocol.md), so the replay
// also exercises the quantizer and the interpolation/culling path in the app.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { getDevice } from "../test/gpu_env.ts";
import { SphGpu } from "../src/sim/sph_gpu.ts";
import { defaultParams, makeBlock } from "../src/sim/params.ts";
import { encodeFrame } from "../src/net/protocol.ts";
import { encodeReplay } from "../src/net/replay.ts";

const FRAMES = 120, SUBSTEPS = 24, FPS = 30, MAX_SPEED = 10;
const device = await getDevice();
if (!device) { console.error("no WebGPU adapter available; cannot record a replay"); process.exit(1); }

const prm = defaultParams;
const positions = makeBlock([0.02, 0.02, 0.02], [0.2, 0.5, 0.3], prm.h / 2);
const sim = await SphGpu.create(device, prm, positions);
const frames: ArrayBuffer[] = [];
let peak = 0;
for (let f = 0; f < FRAMES; ++f) {
  const enc = device.createCommandEncoder(); sim.step(enc, SUBSTEPS); device.queue.submit([enc.finish()]);
  const s = await sim.readState();
  const xyz = new Float32Array(3 * sim.n), spd = new Float32Array(sim.n);
  for (let i = 0; i < sim.n; ++i) { xyz.set(s.pos.subarray(4 * i, 4 * i + 3), 3 * i); spd[i] = s.pos[4 * i + 3]; peak = Math.max(peak, spd[i]); }
  // timings are 0 = "not measured": recorded frames do not carry server kernel times
  frames.push(encodeFrame({ frameId: f, domainMin: prm.domainMin, domainMax: prm.domainMax, simMs: 0, sortMs: 0, densityMs: 0, forceMs: 0, maxSpeed: MAX_SPEED }, xyz, spd));
}
const out = encodeReplay(frames, FPS);
const path = join(import.meta.dirname, "../public/replay.hydrorec");
writeFileSync(path, new Uint8Array(out));
console.log(`wrote ${path}: ${sim.n} particles, ${FRAMES} frames @ ${FPS} fps (${(FRAMES * SUBSTEPS * prm.dt).toFixed(2)} s of simulated time), ` +
  `${(out.byteLength / 1e6).toFixed(2)} MB, peak speed ${peak.toFixed(2)} m/s (colour/quantizer max ${MAX_SPEED})`);
process.exit(0);
