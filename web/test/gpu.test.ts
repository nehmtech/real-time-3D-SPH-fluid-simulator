import { test, after } from "node:test";
import assert from "node:assert/strict";
import { getDevice } from "./gpu_env.ts";
import { SphGpu } from "../src/sim/sph_gpu.ts";
import { defaultParams, makeBlock, particleMass } from "../src/sim/params.ts";
import { evaluateFields } from "../src/sim/sph_cpu.ts";
import { InterpPass, CullPass } from "../src/gpu/frame_pass.ts";
import { readBuffer, compileCheck } from "../src/gpu/util.ts";
import { encodeFrame, viewFrame, decodeFrame } from "../src/net/protocol.ts";
import { OrbitCamera } from "../src/camera.ts";
import { frustumPlanes } from "../src/math/mat4.ts";
import sphWGSL from "../src/shaders/sph.wgsl.ts";
import pointsWGSL from "../src/shaders/points.wgsl.ts";
import { interpWGSL, cullWGSL } from "../src/shaders/frames.wgsl.ts";

const device = await getDevice();
const skip = device ? false : "no WebGPU adapter available in this environment";
after(() => device?.destroy());

let seed = 987654321;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);

test("all WGSL shaders compile", { skip }, async () => {
  for (const [name, code] of Object.entries({ sph: sphWGSL, points: pointsWGSL, interp: interpWGSL, cull: cullWGSL }))
    await compileCheck(device!, name, code);
});

test("a broken shader is reported as an error (the check is real)", { skip }, async () => {
  await assert.rejects(compileCheck(device!, "bad", "@compute @workgroup_size(1) fn main() { let x = ; }"), /compile error/);
});

test("GPU SPH fields match the CPU reference", { skip }, async () => {
  const prm = defaultParams;
  // jittered lattice (non-zero net forces) with random velocities (exercises viscosity)
  const pos = makeBlock([0.1, 0.1, 0.1], [0.26, 0.26, 0.26], prm.h / 2);
  for (let i = 0; i < pos.length; ++i) pos[i] += (rnd() - 0.5) * 0.006;
  const vel = new Float32Array(pos.length).map(() => (rnd() - 0.5) * 0.4);
  const sim = await SphGpu.create(device!, prm, pos);
  sim.setVelocities(vel);
  const enc = device!.createCommandEncoder(); sim.evaluate(enc); device!.queue.submit([enc.finish()]);
  const g = await sim.readState();
  const c = evaluateFields(prm, pos, vel);
  let wRho = 0, wAcc = 0;
  for (let i = 0; i < sim.n; ++i) {
    wRho = Math.max(wRho, Math.abs(g.dens[2 * i] - c.rho[i]) / (1e-2 + 1e-3 * Math.abs(c.rho[i])));
    for (let d = 0; d < 3; ++d)
      wAcc = Math.max(wAcc, Math.abs(g.acc[4 * i + d] - c.acc[3 * i + d]) / (1e-2 + 2e-3 * Math.abs(c.acc[3 * i + d])));
  }
  console.log(`  n=${sim.n}: worst density score ${wRho.toExponential(2)}, worst accel score ${wAcc.toExponential(2)} (pass if < 1)`);
  assert.ok(wRho < 1, "density mismatch");
  assert.ok(wAcc < 1, "acceleration mismatch");
  assert.ok(particleMass(prm) > 0);
  sim.destroy();
});

test("dam break stays finite, inside the domain, and falls", { skip }, async () => {
  const prm = defaultParams;
  const pos = makeBlock([0.02, 0.02, 0.02], [0.2, 0.5, 0.3], prm.h / 2);
  const sim = await SphGpu.create(device!, prm, pos);
  const cy0 = pos.reduce((s, v, i) => (i % 3 === 1 ? s + v : s), 0) / sim.n;
  for (let f = 0; f < 60; ++f) { const e = device!.createCommandEncoder(); sim.step(e, 16); device!.queue.submit([e.finish()]); }
  const s = await sim.readState();
  let maxSpeed = 0, cy = 0;
  for (let i = 0; i < sim.n; ++i) {
    for (let d = 0; d < 3; ++d) {
      const x = s.pos[4 * i + d];
      assert.ok(Number.isFinite(x) && x >= prm.domainMin[d] - 1e-6 && x <= prm.domainMax[d] + 1e-6, `particle ${i} axis ${d} = ${x}`);
    }
    maxSpeed = Math.max(maxSpeed, s.pos[4 * i + 3]); cy += s.pos[4 * i + 1];
  }
  cy /= sim.n;
  console.log(`  n=${sim.n}: after 960 steps centre-of-mass y ${cy0.toFixed(3)} -> ${cy.toFixed(3)}, max speed ${maxSpeed.toFixed(2)} m/s`);
  assert.ok(cy < cy0 - 0.05, "fluid should fall");
  assert.ok(maxSpeed < 14, "speed should stay below the numerical sound speed (~14.5 m/s)");
  sim.destroy();
});

test("interpolation pass matches the CPU decode + lerp", { skip }, async () => {
  const n = 1000;
  const mk = (id: number, shift: number) => {
    const p = new Float32Array(3 * n), s = new Float32Array(n);
    for (let i = 0; i < n; ++i) { p[3 * i] = (i % 10) / 10 + shift; p[3 * i + 1] = ((i / 10) | 0) % 10 / 14; p[3 * i + 2] = rnd() * 0.5; s[i] = rnd() * 4; }
    return encodeFrame({ frameId: id, domainMin: [0, 0, 0], domainMax: [1.2, 0.7, 0.5], simMs: 0, sortMs: 0, densityMs: 0, forceMs: 0, maxSpeed: 5 }, p, s);
  };
  const a = mk(1, 0), b = mk(2, 0.1);
  const pass = await InterpPass.create(device!);
  const enc = device!.createCommandEncoder();
  const count = pass.encode(enc, viewFrame(a), viewFrame(b), 0.25);
  device!.queue.submit([enc.finish()]);
  const out = new Float32Array(await readBuffer(device!, pass.out, 16 * count));
  const da = decodeFrame(a), db = decodeFrame(b);
  let worst = 0;
  for (let i = 0; i < count; ++i) {
    for (let d = 0; d < 3; ++d) worst = Math.max(worst, Math.abs(out[4 * i + d] - (da.positions[3 * i + d] * 0.75 + db.positions[3 * i + d] * 0.25)));
    worst = Math.max(worst, Math.abs(out[4 * i + 3] - (da.speeds![i] * 0.75 + db.speeds![i] * 0.25)));
  }
  console.log(`  worst |gpu - cpu| = ${worst.toExponential(2)}`);
  assert.equal(count, n);
  assert.ok(worst < 1e-5);
});

test("culling pass keeps exactly the points a CPU frustum test keeps", { skip }, async () => {
  const cam = new OrbitCamera();
  cam.yaw = 0.3; cam.distance = 1.0;
  const aspect = 16 / 9, n = 5000, radius = 0.01;
  const pts = new Float32Array(4 * n);
  for (let i = 0; i < n; ++i) { pts[4 * i] = rnd() * 3 - 1; pts[4 * i + 1] = rnd() * 2 - 0.5; pts[4 * i + 2] = rnd() * 3 - 1; pts[4 * i + 3] = i; }
  const planes = frustumPlanes(cam.viewProj(aspect));
  const expected = new Set<number>();
  for (let i = 0; i < n; ++i) {
    let inside = true;
    for (let k = 0; k < 6; ++k)
      if (planes[4 * k] * pts[4 * i] + planes[4 * k + 1] * pts[4 * i + 1] + planes[4 * k + 2] * pts[4 * i + 2] + planes[4 * k + 3] < -radius) inside = false;
    if (inside) expected.add(i);
  }
  const src = device!.createBuffer({ size: pts.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device!.queue.writeBuffer(src, 0, pts);
  const cull = await CullPass.create(device!);
  const enc = device!.createCommandEncoder(); cull.encode(enc, src, n, planes, radius); device!.queue.submit([enc.finish()]);
  const args = new Uint32Array(await readBuffer(device!, cull.args, 16));
  const vis = new Float32Array(await readBuffer(device!, cull.visible, 16 * n));
  console.log(`  ${args[1]} of ${n} points visible (CPU expects ${expected.size})`);
  assert.deepEqual([args[0], args[2], args[3]], [6, 0, 0]);
  assert.equal(args[1], expected.size);
  assert.ok(expected.size > 0 && expected.size < n, "test scene should cull some but not all points");
  const got = new Set<number>();
  for (let i = 0; i < args[1]; ++i) got.add(vis[4 * i + 3]);
  assert.deepEqual(got, expected);
});
