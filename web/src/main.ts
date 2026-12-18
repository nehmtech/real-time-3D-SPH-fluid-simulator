import { OrbitCamera } from "./camera.ts";
import { CullPass, InterpPass } from "./gpu/frame_pass.ts";
import { type Vec3, add, dot, frustumPlanes, scale, sub } from "./math/mat4.ts";
import { FrameInterpolator } from "./net/interpolator.ts";
import { LiveClient } from "./net/live.ts";
import type { FrameHeader, FrameView } from "./net/protocol.ts";
import { type Replay, parseReplay, replayPosition } from "./net/replay.ts";
import { PointRenderer } from "./render/points.ts";
import { defaultParams, makeBlock } from "./sim/params.ts";
import { SphGpu } from "./sim/sph_gpu.ts";
import { formatTelemetry } from "./ui/telemetry.ts";

type Mode = "replay" | "sim" | "live";
const SPRITE_RADIUS = 0.016; // world units; spacing is h/2 = 0.02, so sprites slightly overlap
const MAX_SPEED_COLOUR = 6;  // m/s mapped to the top of the colour ramp

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("view");
const hud = $<HTMLPreElement>("hud");

function fatal(text: string): void {
  const m = $("msg");
  m.textContent = text;
  m.style.display = "flex";
}

async function main(): Promise<void> {
  if (!("gpu" in navigator)) return fatal("WebGPU is not available in this browser. Use a recent desktop Chrome or Edge.");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return fatal("No suitable GPU adapter was found.");
  const device = await adapter.requestDevice();
  void device.lost.then((info) => fatal(`GPU device lost: ${info.message}`));
  const ctx = canvas.getContext("webgpu")!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });

  const [interp, cull, renderer] = await Promise.all([
    InterpPass.create(device), CullPass.create(device), PointRenderer.create(device, format)]);
  const staging = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  // ---- state ----
  let mode: Mode = "replay";
  let paused = false;
  let status = "";
  const camera = new OrbitCamera();
  camera.distance = 1.9;
  let replay: Replay | null = null;
  let playMs = 0;
  let sim: SphGpu | null = null;
  let substeps = 8;
  const interpolator = new FrameInterpolator<FrameView>();
  let header: FrameHeader | null = null;
  let live: LiveClient | null = null;
  let win = { t: performance.now(), frames: 0, bytes: 0 };
  let sourceFps: number | null = null, bytesPerSec: number | null = null;
  let visible: number | null = null, visiblePending = false;
  const [dmin, dmax] = [defaultParams.domainMin, defaultParams.domainMax];

  try {
    const res = await fetch(`${import.meta.env.BASE_URL}replay.hydrorec`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    replay = parseReplay(await res.arrayBuffer());
    status = `${replay.frames.length} recorded frames`;
  } catch (e) {
    status = `replay unavailable: ${(e as Error).message}`;
  }

  async function setMode(m: Mode): Promise<void> {
    mode = m;
    header = null; sourceFps = null; bytesPerSec = null; visible = null;
    $("urlrow").hidden = m !== "live";
    $("subrow").hidden = m !== "sim";
    live?.close(); live = null;
    if (m === "replay") {
      status = replay ? `${replay.frames.length} recorded frames` : status;
      if (replay) sourceFps = replay.fps;
    } else if (m === "sim") {
      if (!sim) {
        const positions = makeBlock([0.02, 0.02, 0.02], [0.3, 0.5, 0.46], defaultParams.h / 2);
        sim = await SphGpu.create(device, defaultParams, positions);
      }
      status = "running on this GPU";
    } else {
      win = { t: performance.now(), frames: 0, bytes: 0 };
      live = new LiveClient($<HTMLInputElement>("url").value, {
        onStatus: (s) => { status = s; },
        onFrame: (f, bytes, t) => { interpolator.push(t, f); header = f.header; win.frames++; win.bytes += bytes; },
      });
      live.connect();
    }
  }
  $<HTMLSelectElement>("mode").addEventListener("change", (e) => void setMode((e.target as HTMLSelectElement).value as Mode));
  $<HTMLInputElement>("url").addEventListener("change", () => { if (mode === "live") void setMode("live"); });
  $<HTMLInputElement>("substeps").addEventListener("input", (e) => { substeps = Number((e.target as HTMLInputElement).value); });
  $("pause").addEventListener("click", () => { paused = !paused; $("pause").textContent = paused ? "resume" : "pause"; live?.send({ type: paused ? "pause" : "resume" }); });
  $("reset").addEventListener("click", () => { playMs = 0; sim?.reset(); live?.send({ type: "reset" }); });

  // ---- mouse: orbit / zoom / splash ----
  let dragging = false, splashing = false, lastX = 0, lastY = 0, lastSplashSend = 0;
  const aspect = () => canvas.clientWidth / Math.max(1, canvas.clientHeight);
  function splashAt(ev: PointerEvent): void {
    const rect = canvas.getBoundingClientRect();
    const ndcX = ((ev.clientX - rect.left) / rect.width) * 2 - 1, ndcY = 1 - ((ev.clientY - rect.top) / rect.height) * 2;
    const { origin, dir } = camera.ray(ndcX, ndcY, aspect());
    const fwd = camera.ray(0, 0, aspect()).dir;
    const t = dot(sub(camera.target, origin), fwd) / dot(dir, fwd); // plane through the target, facing the camera
    const p = add(origin, scale(dir, t));
    const pos = p.map((v, d) => Math.min(dmax[d], Math.max(dmin[d], v))) as Vec3;
    if (mode === "sim" && sim) sim.setSplash({ position: pos, radius: 0.12, accel: scale(fwd, 80) });
    else if (mode === "live" && ev.timeStamp - lastSplashSend > 33) {
      lastSplashSend = ev.timeStamp;
      live?.send({ type: "splash", position: pos, velocity: scale(fwd, 3), radius: 0.12 });
    }
  }
  canvas.addEventListener("pointerdown", (ev) => {
    canvas.setPointerCapture(ev.pointerId);
    lastX = ev.clientX; lastY = ev.clientY;
    if (ev.shiftKey) { splashing = true; splashAt(ev); } else dragging = true;
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (dragging) { camera.rotate(ev.clientX - lastX, ev.clientY - lastY); lastX = ev.clientX; lastY = ev.clientY; }
    else if (splashing) splashAt(ev);
  });
  const endDrag = () => { dragging = false; if (splashing) { splashing = false; sim?.setSplash(null); } };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (ev) => { ev.preventDefault(); camera.zoom(ev.deltaY); }, { passive: false });

  // ---- frame loop ----
  let last = performance.now(), msEma = 16, frameNo = 0, lastHud = 0;
  function frame(now: number): void {
    const dt = Math.max(0.001, now - last);
    last = now;
    msEma = msEma * 0.95 + Math.min(dt, 250) * 0.05; // smoothed frame time; FPS is derived from it
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr)), h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

    const enc = device.createCommandEncoder();
    let points: GPUBuffer | null = null;
    let n = 0;
    if (mode === "replay" && replay) {
      if (!paused) playMs += dt;
      const p = replayPosition(replay, playMs);
      n = interp.encode(enc, p.a, p.b, p.alpha); points = interp.out; header = p.a.header;
    } else if (mode === "sim" && sim) {
      if (!paused) sim.step(enc, substeps);
      points = sim.posBuffer; n = sim.n;
    } else if (mode === "live") {
      const s = interpolator.sample(now);
      if (s) { n = interp.encode(enc, s.a, s.b, s.alpha); points = interp.out; }
    }
    const view = camera.view(), proj = camera.proj(w / h);
    if (points && n > 0) cull.encode(enc, points, n, frustumPlanes(camera.viewProj(w / h)), SPRITE_RADIUS);
    // With nothing to show, cull.args is all zeros: the draw is empty but still clears the screen.
    renderer.draw(enc, ctx.getCurrentTexture(), cull.visible, cull.args, proj, view, SPRITE_RADIUS, MAX_SPEED_COLOUR);

    const readCount = !visiblePending && frameNo % 15 === 0 && n > 0;
    if (readCount) enc.copyBufferToBuffer(cull.counter, 0, staging, 0, 4);
    device.queue.submit([enc.finish()]);
    if (readCount) {
      visiblePending = true;
      staging.mapAsync(GPUMapMode.READ).then(() => {
        visible = new Uint32Array(staging.getMappedRange().slice(0))[0];
        staging.unmap(); visiblePending = false;
      }).catch(() => { visiblePending = false; });
    }
    frameNo++;

    if (mode === "live" && now - win.t >= 1000) {
      const secs = (now - win.t) / 1000;
      sourceFps = win.frames / secs; bytesPerSec = win.bytes / secs;
      win = { t: now, frames: 0, bytes: 0 };
    }
    if (now - lastHud > 250) {
      lastHud = now;
      hud.textContent = formatTelemetry({
        mode: { replay: "replay (recorded, no server)", sim: "browser SPH (WebGPU compute)", live: "live CUDA server" }[mode],
        renderFps: 1000 / msEma, renderMs: msEma, particles: n, visible: n > 0 ? visible : null, sourceFps, header,
        bytesPerSec: mode === "live" ? bytesPerSec : null, substeps: mode === "sim" ? substeps : null, status,
      });
    }
    requestAnimationFrame(frame);
  }
  await setMode("replay");
  requestAnimationFrame(frame);
}

main().catch((e) => fatal(`Startup failed: ${(e as Error).message}`));
