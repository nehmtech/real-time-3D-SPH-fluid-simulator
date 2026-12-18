import type { FrameHeader } from "../net/protocol.ts";

export interface TelemetryState {
  mode: string;
  renderFps: number;
  renderMs: number;
  particles: number;
  visible: number | null;
  sourceFps: number | null;      // frames/s arriving from the server or replay
  header: FrameHeader | null;    // latest frame header (server-side kernel timings)
  bytesPerSec: number | null;
  substeps: number | null;       // browser-sim substeps per frame
  status: string;
}

const f = (v: number, d = 2) => v.toFixed(d);
const timing = (v: number) => (v > 0 ? `${f(v)} ms` : "n/a");

/** Plain-text HUD. Anything that is not measured is printed as n/a, never guessed. */
export function formatTelemetry(t: TelemetryState): string {
  const h = t.header;
  const lines = [
    `mode        ${t.mode}${t.status ? `  (${t.status})` : ""}`,
    `render      ${f(t.renderFps, 1)} FPS  (${f(t.renderMs)} ms/frame)`,
    `particles   ${t.particles.toLocaleString("en-US")}   visible ${t.visible === null ? "n/a" : t.visible.toLocaleString("en-US")}` +
      (t.visible === null ? "" : `   culled ${(t.particles - t.visible).toLocaleString("en-US")}`),
    `source      ${t.sourceFps === null ? "n/a" : f(t.sourceFps, 1) + " frames/s"}`,
  ];
  if (h) {
    lines.push(`server sim  ${timing(h.simMs)}  [hash+sort ${timing(h.sortMs)}, density ${timing(h.densityMs)}, force ${timing(h.forceMs)}]`);
  }
  lines.push(`network     ${t.bytesPerSec === null ? "n/a" : (t.bytesPerSec / 1e6).toFixed(2) + " MB/s"}`);
  if (t.substeps !== null) lines.push(`browser sim ${t.substeps} substeps/frame (GPU time not measured)`);
  return lines.join("\n");
}
