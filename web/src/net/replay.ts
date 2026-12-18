// Recorded-frame file (.hydrorec): lets the hosted demo run with no server.
//   u32 magic 'HREC' (0x43455248) | u32 version (1) | u32 frameCount | f32 fps
//   then per frame: u32 byteLength | <wire-format frame, see docs/protocol.md>
import { ProtocolError, viewFrame, type FrameView } from "./protocol.ts";

export const REPLAY_MAGIC = 0x43455248;
export const REPLAY_VERSION = 1;

export interface Replay { fps: number; frames: FrameView[] }

export function encodeReplay(frames: ArrayBuffer[], fps: number): ArrayBuffer {
  const total = 16 + frames.reduce((s, f) => s + 4 + f.byteLength, 0);
  const out = new ArrayBuffer(total);
  const dv = new DataView(out);
  dv.setUint32(0, REPLAY_MAGIC, true); dv.setUint32(4, REPLAY_VERSION, true);
  dv.setUint32(8, frames.length, true); dv.setFloat32(12, fps, true);
  let o = 16;
  for (const f of frames) {
    dv.setUint32(o, f.byteLength, true);
    new Uint8Array(out, o + 4, f.byteLength).set(new Uint8Array(f));
    o += 4 + f.byteLength;
  }
  return out;
}

/** Parse and validate; every frame is checked with the wire-format validator. */
export function parseReplay(buf: ArrayBuffer): Replay {
  if (buf.byteLength < 16) throw new ProtocolError("replay shorter than header");
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== REPLAY_MAGIC) throw new ProtocolError("not a replay file (bad magic)");
  if (dv.getUint32(4, true) !== REPLAY_VERSION) throw new ProtocolError("unsupported replay version");
  const count = dv.getUint32(8, true), fps = dv.getFloat32(12, true);
  if (!(fps > 0) || !Number.isFinite(fps)) throw new ProtocolError("invalid replay fps");
  if (count === 0) throw new ProtocolError("replay has no frames");
  const frames: FrameView[] = [];
  let o = 16;
  for (let i = 0; i < count; ++i) {
    if (o + 4 > buf.byteLength) throw new ProtocolError("replay truncated");
    const len = dv.getUint32(o, true);
    if (o + 4 + len > buf.byteLength) throw new ProtocolError("replay truncated");
    frames.push(viewFrame(buf.slice(o + 4, o + 4 + len)));
    o += 4 + len;
  }
  if (o !== buf.byteLength) throw new ProtocolError("trailing bytes after last frame");
  return { fps, frames };
}

/** Looping playback position: which two frames to blend and by how much. */
export function replayPosition(r: Replay, playMs: number): { a: FrameView; b: FrameView; alpha: number } {
  const pos = (playMs * r.fps) / 1000;
  const k = Math.floor(pos);
  const n = r.frames.length;
  return { a: r.frames[((k % n) + n) % n], b: r.frames[(((k + 1) % n) + n) % n], alpha: pos - k };
}
