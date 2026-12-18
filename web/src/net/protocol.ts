// Binary frame codec + control-message validation. Spec: docs/protocol.md.
// Mirror of engine/include/hydro/wire_format.h; arithmetic is double precision
// on purpose so both implementations agree bit-for-bit.

export const MAGIC = 0x52445948; // bytes "HYDR"
export const VERSION = 1;
export const HEADER_SIZE = 60;
export const FLAG_HAS_SPEED = 1;

export interface FrameHeader {
  frameId: number;
  particleCount: number;
  domainMin: [number, number, number];
  domainMax: [number, number, number];
  simMs: number;
  sortMs: number;
  densityMs: number;
  forceMs: number;
  maxSpeed: number;
  flags: number;
}

export interface DecodedFrame {
  header: FrameHeader;
  positions: Float32Array; // 3*N, dequantized, interleaved xyz
  speeds: Float32Array | null; // N
}

export class ProtocolError extends Error {}

export function frameSize(particleCount: number, flags: number): number {
  return HEADER_SIZE + 6 * particleCount + (flags & FLAG_HAS_SPEED ? particleCount : 0);
}

export function quantizePos(v: number, lo: number, hi: number): number {
  if (!(hi > lo) || Number.isNaN(v)) return 0;
  let t = (v - lo) / (hi - lo);
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.floor(t * 65535 + 0.5);
}

export function dequantizePos(q: number, lo: number, hi: number): number {
  return Math.fround(lo + (q / 65535) * (hi - lo));
}

export function quantizeSpeed(speed: number, maxSpeed: number): number {
  if (!(maxSpeed > 0) || Number.isNaN(speed)) return 0;
  let t = speed / maxSpeed;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.floor(t * 255 + 0.5);
}

export function dequantizeSpeed(q: number, maxSpeed: number): number {
  return Math.fround((q / 255) * maxSpeed);
}

/** Encode one frame. `speeds` is optional; the has-speed flag follows it. */
export function encodeFrame(
  h: Omit<FrameHeader, "particleCount" | "flags">,
  positions: Float32Array,
  speeds?: Float32Array,
): ArrayBuffer {
  const n = positions.length / 3;
  if (!Number.isInteger(n)) throw new ProtocolError("positions length must be a multiple of 3");
  if (speeds && speeds.length !== n) throw new ProtocolError("speeds length must equal particle count");
  const flags = speeds ? FLAG_HAS_SPEED : 0;
  const buf = new ArrayBuffer(frameSize(n, flags));
  const dv = new DataView(buf);
  dv.setUint32(0, MAGIC, true);
  dv.setUint16(4, VERSION, true);
  dv.setUint16(6, flags, true);
  dv.setUint32(8, h.frameId, true);
  dv.setUint32(12, n, true);
  const lo = h.domainMin.map(Math.fround), hi = h.domainMax.map(Math.fround);
  for (let d = 0; d < 3; ++d) {
    dv.setFloat32(16 + 4 * d, lo[d], true);
    dv.setFloat32(28 + 4 * d, hi[d], true);
  }
  dv.setFloat32(40, h.simMs, true);
  dv.setFloat32(44, h.sortMs, true);
  dv.setFloat32(48, h.densityMs, true);
  dv.setFloat32(52, h.forceMs, true);
  dv.setFloat32(56, h.maxSpeed, true);
  for (let i = 0; i < n; ++i)
    for (let d = 0; d < 3; ++d)
      dv.setUint16(HEADER_SIZE + 6 * i + 2 * d, quantizePos(positions[3 * i + d], lo[d], hi[d]), true);
  if (speeds) {
    const base = HEADER_SIZE + 6 * n;
    const ms = Math.fround(h.maxSpeed);
    for (let i = 0; i < n; ++i) dv.setUint8(base + i, quantizeSpeed(speeds[i], ms));
  }
  return buf;
}

function readHeader(buf: ArrayBuffer): FrameHeader {
  if (buf.byteLength < HEADER_SIZE) throw new ProtocolError("message shorter than header");
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== MAGIC) throw new ProtocolError("bad magic");
  if (dv.getUint16(4, true) !== VERSION) throw new ProtocolError("unsupported version");
  const flags = dv.getUint16(6, true);
  const n = dv.getUint32(12, true);
  if (buf.byteLength !== frameSize(n, flags)) throw new ProtocolError("length does not match header");
  const f = (o: number) => dv.getFloat32(o, true);
  return {
    frameId: dv.getUint32(8, true),
    particleCount: n,
    domainMin: [f(16), f(20), f(24)],
    domainMax: [f(28), f(32), f(36)],
    simMs: f(40), sortMs: f(44), densityMs: f(48), forceMs: f(52), maxSpeed: f(56),
    flags,
  };
}

/** A validated frame whose quantized payload is exposed without copying (for GPU upload). */
export interface FrameView {
  header: FrameHeader;
  positions: Uint8Array; // 6*N bytes: u16 x,y,z per particle
  speeds: Uint8Array | null; // N bytes
}

export function viewFrame(buf: ArrayBuffer): FrameView {
  const header = readHeader(buf);
  const n = header.particleCount;
  return {
    header,
    positions: new Uint8Array(buf, HEADER_SIZE, 6 * n),
    speeds: header.flags & FLAG_HAS_SPEED ? new Uint8Array(buf, HEADER_SIZE + 6 * n, n) : null,
  };
}

/** Decode and validate one frame; throws ProtocolError on any inconsistency. */
export function decodeFrame(buf: ArrayBuffer): DecodedFrame {
  const header = readHeader(buf);
  const dv = new DataView(buf);
  const n = header.particleCount;
  const positions = new Float32Array(3 * n);
  for (let i = 0; i < n; ++i)
    for (let d = 0; d < 3; ++d)
      positions[3 * i + d] = dequantizePos(
        dv.getUint16(HEADER_SIZE + 6 * i + 2 * d, true), header.domainMin[d], header.domainMax[d]);
  let speeds: Float32Array | null = null;
  if (header.flags & FLAG_HAS_SPEED) {
    speeds = new Float32Array(n);
    const base = HEADER_SIZE + 6 * n;
    for (let i = 0; i < n; ++i) speeds[i] = dequantizeSpeed(dv.getUint8(base + i), header.maxSpeed);
  }
  return { header, positions, speeds };
}

// ---- control messages (client -> server) ----

export type Vec3 = [number, number, number];
export type ControlMessage =
  | { type: "pause" }
  | { type: "resume" }
  | { type: "reset" }
  | { type: "params"; viscosity?: number; stiffness?: number; restDensity?: number; gravity?: Vec3 }
  | { type: "splash"; position: Vec3; velocity: Vec3; radius: number };

const isNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const isVec3 = (x: unknown): x is Vec3 => Array.isArray(x) && x.length === 3 && x.every(isNum);

/** Validate untrusted JSON text; returns null for anything invalid. */
export function parseControl(text: string): ControlMessage | null {
  let m: any;
  try { m = JSON.parse(text); } catch { return null; }
  if (m === null || typeof m !== "object") return null;
  switch (m.type) {
    case "pause": case "resume": case "reset":
      return { type: m.type };
    case "params": {
      const out: ControlMessage = { type: "params" };
      for (const k of ["viscosity", "stiffness"] as const) {
        if (m[k] !== undefined) { if (!isNum(m[k])) return null; out[k] = m[k]; }
      }
      if (m.rest_density !== undefined) { if (!isNum(m.rest_density) || m.rest_density <= 0) return null; out.restDensity = m.rest_density; }
      if (m.gravity !== undefined) { if (!isVec3(m.gravity)) return null; out.gravity = m.gravity; }
      return out;
    }
    case "splash":
      if (!isVec3(m.position) || !isVec3(m.velocity) || !isNum(m.radius) || m.radius <= 0) return null;
      return { type: "splash", position: m.position, velocity: m.velocity, radius: m.radius };
    default:
      return null;
  }
}

/** JSON text for the wire (snake_case, as documented in docs/protocol.md). */
export function serializeControl(m: ControlMessage): string {
  if (m.type === "params") {
    const o: Record<string, unknown> = { type: "params" };
    if (m.viscosity !== undefined) o.viscosity = m.viscosity;
    if (m.stiffness !== undefined) o.stiffness = m.stiffness;
    if (m.restDensity !== undefined) o.rest_density = m.restDensity;
    if (m.gravity !== undefined) o.gravity = m.gravity;
    return JSON.stringify(o);
  }
  return JSON.stringify(m);
}
