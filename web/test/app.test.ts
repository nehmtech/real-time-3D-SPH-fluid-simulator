import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { encodeFrame, parseControl, serializeControl, ProtocolError, viewFrame, decodeFrame, type ControlMessage } from "../src/net/protocol.ts";
import { encodeReplay, parseReplay, replayPosition } from "../src/net/replay.ts";
import { FrameInterpolator } from "../src/net/interpolator.ts";
import { OrbitCamera } from "../src/camera.ts";
import { frustumPlanes, lookAt, multiply, perspective, transformPoint } from "../src/math/mat4.ts";
import { formatTelemetry } from "../src/ui/telemetry.ts";
import { makeBlock } from "../src/sim/params.ts";

const frame = (id: number, n = 3) => encodeFrame(
  { frameId: id, domainMin: [0, 0, 0], domainMax: [1, 1, 1], simMs: 0, sortMs: 0, densityMs: 0, forceMs: 0, maxSpeed: 1 },
  new Float32Array(3 * n).map((_, i) => (i % 7) / 7));

test("makeBlock: exact lattice counts (same rule as the C++ make_block)", () => {
  assert.equal(makeBlock([0, 0, 0], [1, 1, 1], 0.25).length / 3, 125);
  assert.equal(makeBlock([0.1, 0.1, 0.1], [0.34, 0.34, 0.34], 0.02).length / 3, 13 ** 3); // float-rounding case
  assert.equal(makeBlock([0, 0, 0], [1, 1, 1], 0.25, 10).length / 3, 10);
  assert.equal(makeBlock([0, 0, 0], [-1, 1, 1], 0.25).length, 0);
});

test("replay round trip + validation", () => {
  const buf = encodeReplay([frame(0), frame(1), frame(2)], 30);
  const r = parseReplay(buf);
  assert.equal(r.fps, 30); assert.equal(r.frames.length, 3);
  assert.equal(r.frames[2].header.frameId, 2);
  for (const bad of [buf.slice(0, 10), buf.slice(0, buf.byteLength - 1), (() => { const b = buf.slice(0); new Uint8Array(b)[0] ^= 1; return b; })(),
                     (() => { const b = new Uint8Array(buf.byteLength + 1); b.set(new Uint8Array(buf)); return b.buffer; })()])
    assert.throws(() => parseReplay(bad), ProtocolError);
  assert.throws(() => parseReplay(encodeReplay([], 30)), /no frames/);
  assert.throws(() => parseReplay(encodeReplay([frame(0)], 0)), /fps/);
});

test("replay playback loops and blends", () => {
  const r = parseReplay(encodeReplay([frame(0), frame(1), frame(2)], 10)); // 100 ms per frame
  let p = replayPosition(r, 150);
  assert.equal(p.a.header.frameId, 1); assert.equal(p.b.header.frameId, 2); assert.ok(Math.abs(p.alpha - 0.5) < 1e-9);
  p = replayPosition(r, 250); // last frame blends back to the first
  assert.equal(p.a.header.frameId, 2); assert.equal(p.b.header.frameId, 0);
  p = replayPosition(r, 350); assert.equal(p.a.header.frameId, 0);
});

test("shipped public/replay.hydrorec is valid and consistent", () => {
  const buf = readFileSync(join(import.meta.dirname, "../public/replay.hydrorec"));
  const r = parseReplay(new Uint8Array(buf).buffer);
  assert.equal(r.frames.length, 120); assert.equal(r.fps, 30);
  const n = r.frames[0].header.particleCount;
  assert.ok(n > 1000);
  r.frames.forEach((f, i) => { assert.equal(f.header.particleCount, n); assert.equal(f.header.frameId, i); assert.ok(f.speeds); });
  const first = decodeFrame(r.frames[0].positions.buffer.slice(r.frames[0].positions.byteOffset - 60, r.frames[0].positions.byteOffset + 7 * n) as ArrayBuffer);
  const lastBuf = r.frames[119];
  const last = decodeFrame(lastBuf.positions.buffer.slice(lastBuf.positions.byteOffset - 60, lastBuf.positions.byteOffset + 7 * n) as ArrayBuffer);
  const meanY = (p: Float32Array) => { let s = 0; for (let i = 1; i < p.length; i += 3) s += p[i]; return s / (p.length / 3); };
  for (const v of last.positions) assert.ok(Number.isFinite(v));
  assert.ok(meanY(last.positions) < meanY(first.positions) - 0.05, "recorded fluid should have fallen");
});

test("interpolator: blends between frames, one interval late, never extrapolates", () => {
  const it = new FrameInterpolator<string>();
  assert.equal(it.sample(0), null);
  it.push(0, "f0");
  assert.deepEqual(it.sample(5), { a: "f0", b: "f0", alpha: 0 });
  it.push(100, "f1"); it.push(200, "f2"); // interval 100 ms
  let s = it.sample(250)!; // target = 150: halfway between f1 and f2
  assert.equal(s.a, "f1"); assert.equal(s.b, "f2"); assert.ok(Math.abs(s.alpha - 0.5) < 1e-9);
  s = it.sample(1000)!; // starved: hold newest
  assert.deepEqual(s, { a: "f2", b: "f2", alpha: 0 });
  it.push(200, "dup"); it.push(150, "old"); // out-of-order / duplicate timestamps ignored
  assert.equal(it.sample(250)!.b, "f2");
});

test("interpolator: render rate is independent of frame rate (alpha advances smoothly)", () => {
  const it = new FrameInterpolator<number>();
  [0, 1, 2, 3].forEach((i) => it.push(i * 50, i)); // 20 fps source
  const alphas: number[] = [];
  for (let t = 120; t < 200; t += 8) { const s = it.sample(t)!; alphas.push(s.a + s.alpha); } // ~120 Hz render, inside the data window
  for (let i = 1; i < alphas.length; ++i) assert.ok(alphas[i] >= alphas[i - 1], "monotonic");
  assert.ok(new Set(alphas.map((a) => a.toFixed(3))).size > 5, "many distinct blended states per source frame");
});

test("camera + frustum: visibility matches geometry", () => {
  const cam = new OrbitCamera(); cam.yaw = 0; cam.pitch = 0; cam.distance = 2; cam.target = [0, 0, 0];
  const eye = cam.eye();
  assert.ok(Math.abs(eye[2] - 2) < 1e-9 && Math.abs(eye[0]) < 1e-9);
  const vp = cam.viewProj(1);
  const ndc = transformPoint(vp, [0, 0, 0]);
  assert.ok(Math.abs(ndc[0]) < 1e-6 && Math.abs(ndc[1]) < 1e-6);
  const z = ndc[2] / ndc[3]; assert.ok(z > 0 && z < 1, "target depth inside [0,1]");
  const planes = frustumPlanes(vp);
  const inside = (p: number[]) => { for (let k = 0; k < 6; ++k) if (planes[4 * k] * p[0] + planes[4 * k + 1] * p[1] + planes[4 * k + 2] * p[2] + planes[4 * k + 3] < 0) return false; return true; };
  assert.ok(inside([0, 0, 0]));
  assert.ok(!inside([0, 0, 5]), "behind the camera");
  assert.ok(!inside([50, 0, 0]), "far to the side");
  assert.ok(!inside([0, 0, -100]), "beyond the far plane");
  const r = cam.ray(0, 0, 1); assert.ok(Math.abs(r.dir[2] + 1) < 1e-9, "centre ray looks down -z");
  // orbit limits
  cam.rotate(0, 1e6); assert.ok(cam.pitch <= 1.5); cam.zoom(-1e9); assert.ok(cam.distance >= 0.3);
  assert.ok(multiply(perspective(1, 1, 0.1, 10), lookAt([0, 0, 1], [0, 0, 0], [0, 1, 0])).length === 16);
});

test("control messages round trip through the wire form", () => {
  const msgs: ControlMessage[] = [{ type: "pause" }, { type: "reset" },
    { type: "params", viscosity: 1.5, restDensity: 900, gravity: [0, -3, 0] },
    { type: "splash", position: [0.1, 0.2, 0.3], velocity: [0, 1, 0], radius: 0.1 }];
  for (const m of msgs) assert.deepEqual(parseControl(serializeControl(m)), m);
  assert.equal(JSON.parse(serializeControl(msgs[2])).rest_density, 900);
});

test("viewFrame exposes the quantized payload without copying", () => {
  const b = frame(5, 10), v = viewFrame(b);
  assert.equal(v.positions.byteLength, 60); assert.equal(v.positions.buffer, b); assert.equal(v.speeds, null);
});

test("telemetry never invents numbers", () => {
  const t = formatTelemetry({ mode: "m", renderFps: 60, renderMs: 16.6, particles: 1000, visible: null, sourceFps: null, header: null, bytesPerSec: null, substeps: null, status: "" });
  assert.match(t, /visible n\/a/); assert.match(t, /source\s+n\/a/); assert.match(t, /network\s+n\/a/);
  assert.ok(!/server sim/.test(t));
  const h = { frameId: 1, particleCount: 1, domainMin: [0, 0, 0], domainMax: [1, 1, 1], simMs: 0, sortMs: 2.5, densityMs: 0, forceMs: 0, maxSpeed: 1, flags: 0 } as never;
  const t2 = formatTelemetry({ mode: "m", renderFps: 60, renderMs: 16.6, particles: 1000, visible: 900, sourceFps: 30, header: h, bytesPerSec: 2e6, substeps: null, status: "" });
  assert.match(t2, /culled 100/); assert.match(t2, /sim\s+n\/a/); assert.match(t2, /hash\+sort 2\.50 ms/); assert.match(t2, /2\.00 MB\/s/);
});
