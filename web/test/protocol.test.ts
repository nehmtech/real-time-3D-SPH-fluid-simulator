import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  decodeFrame, encodeFrame, frameSize, parseControl, quantizePos, dequantizePos,
  ProtocolError, HEADER_SIZE, FLAG_HAS_SPEED,
} from "../src/net/protocol.ts";

const GOLDEN = join(import.meta.dirname, "../../engine/tests/data/frame_v1.bin");

// Must match the frame built by engine/tests/test_wire_format.cpp.
function goldenFrame(): ArrayBuffer {
  return encodeFrame(
    { frameId: 7, domainMin: [0, 0, 0], domainMax: [1, 2, 4], simMs: 1.5, sortMs: 0.25, densityMs: 0.5, forceMs: 0.75, maxSpeed: 2 },
    new Float32Array([0, 0, 0, 1, 2, 4, 0.5, 1, 2, 0.25, 0.5, 1]),
    new Float32Array([0, 2, 1, 0.5]),
  );
}

test("golden frame bytes are stable (shared with the C++ test)", () => {
  const buf = Buffer.from(goldenFrame());
  if (process.env.UPDATE_GOLDEN) writeFileSync(GOLDEN, buf);
  assert.deepEqual(buf, readFileSync(GOLDEN));
  assert.equal(buf.length, 60 + 7 * 4);
});

test("golden frame decodes to the expected values", () => {
  const f = decodeFrame(new Uint8Array(readFileSync(GOLDEN)).buffer);
  assert.equal(f.header.frameId, 7);
  assert.equal(f.header.particleCount, 4);
  assert.deepEqual(f.header.domainMax, [1, 2, 4]);
  assert.equal(f.header.simMs, 1.5);
  assert.equal(f.positions[3], 1);
  assert.equal(f.positions[5], 4);
  assert.ok(f.speeds && Math.abs(f.speeds[1] - 2) < 1e-6);
});

test("round trip error is within half a quantization step", () => {
  const n = 5000;
  const lo: [number, number, number] = [-1, 0, 2], hi: [number, number, number] = [3, 0.5, 12];
  const pos = new Float32Array(3 * n);
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  for (let i = 0; i < n; ++i) for (let d = 0; d < 3; ++d) pos[3 * i + d] = lo[d] + rnd() * (hi[d] - lo[d]);
  const dec = decodeFrame(encodeFrame({ frameId: 1, domainMin: lo, domainMax: hi, simMs: 0, sortMs: 0, densityMs: 0, forceMs: 0, maxSpeed: 0 }, pos));
  assert.equal(dec.speeds, null);
  for (let i = 0; i < n; ++i) for (let d = 0; d < 3; ++d) {
    const tol = (hi[d] - lo[d]) / 131070 * 1.001 + 1e-6; // half step + float32 rounding of the output
    assert.ok(Math.abs(dec.positions[3 * i + d] - pos[3 * i + d]) <= tol, `particle ${i} axis ${d}`);
  }
});

test("quantization edge cases", () => {
  assert.equal(quantizePos(-5, 0, 1), 0);       // clamps low
  assert.equal(quantizePos(5, 0, 1), 65535);    // clamps high
  assert.equal(quantizePos(NaN, 0, 1), 0);      // NaN -> 0
  assert.equal(quantizePos(0.5, 1, 1), 0);      // degenerate axis
  assert.equal(quantizePos(0.5, 0, 1), 32768);  // half rounds up
  assert.equal(dequantizePos(65535, 0, 1), 1);
});

test("malformed frames are rejected", () => {
  const good = new Uint8Array(goldenFrame());
  const bad = (mut: (b: Uint8Array) => Uint8Array | void, re: RegExp) => {
    const b = good.slice(); const r = mut(b);
    assert.throws(() => decodeFrame((r ?? b).buffer as ArrayBuffer), (e: unknown) => e instanceof ProtocolError && re.test((e as Error).message));
  };
  bad((b) => { b[0] ^= 0xff; }, /magic/);
  bad((b) => { b[4] = 2; }, /version/);
  bad((b) => b.slice(0, b.length - 1), /length/);
  bad((b) => b.slice(0, HEADER_SIZE - 1), /shorter/);
  bad((b) => { b[12] = 5; }, /length/);                 // count disagrees with length
  bad((b) => { b[6] &= ~FLAG_HAS_SPEED; }, /length/);   // flag disagrees with length
  bad((b) => { b[15] = 0xff; }, /length/);              // absurd particle count: no giant allocation
});

test("frameSize", () => {
  assert.equal(frameSize(0, 0), 60);
  assert.equal(frameSize(10, 0), 120);
  assert.equal(frameSize(10, FLAG_HAS_SPEED), 130);
});

test("control messages: valid", () => {
  assert.deepEqual(parseControl('{"type":"pause"}'), { type: "pause" });
  assert.deepEqual(parseControl('{"type":"params","viscosity":0.1,"gravity":[0,-9.81,0]}'), { type: "params", viscosity: 0.1, gravity: [0, -9.81, 0] });
  assert.deepEqual(parseControl('{"type":"splash","position":[0.5,0.5,0.5],"velocity":[0,-3,0],"radius":0.1}'),
    { type: "splash", position: [0.5, 0.5, 0.5], velocity: [0, -3, 0], radius: 0.1 });
});

test("control messages: invalid input is rejected", () => {
  for (const s of ["", "nope", "null", "[]", '{"type":"explode"}', '{}', '{"type":"params","viscosity":"x"}',
    '{"type":"params","rest_density":0}', '{"type":"params","gravity":[1,2]}', '{"type":"splash","position":[0,0,0],"velocity":[0,0,0],"radius":0}',
    '{"type":"splash","position":[0,0,"a"],"velocity":[0,0,0],"radius":1}', '{"type":"splash","position":[0,0,0],"velocity":[0,0,0]}'])
    assert.equal(parseControl(s), null, s);
});
