// Browser smoke test: loads the built app in real (headless) Chrome with WebGPU, waits for it
// to render, and records the HUD text, console errors and screenshots for each mode.
//   npm run build && npx vite preview --port 4173 &   then:   npm run smoke
// Env: CHROME_PATH (default: standard Windows/Linux locations), SMOKE_URL, SMOKE_OUT.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const url = process.env.SMOKE_URL ?? "http://localhost:4173/";
const outDir = process.env.SMOKE_OUT ?? join(tmpdir(), "hydrogpu-smoke");
const chromePath = [process.env.CHROME_PATH, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
  .find((p) => p && existsSync(p));
if (!chromePath) { console.error("Chrome not found; set CHROME_PATH"); process.exit(2); }
mkdirSync(outDir, { recursive: true });

const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(chromePath, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "hydro-chrome-"))}`,
  "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--window-size=1280,720", "about:blank"], { stdio: "ignore" });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let failed = false;
try {
  let target: { webSocketDebuggerUrl: string } | undefined;
  for (let i = 0; i < 50 && !target; ++i) {
    try { target = ((await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()) as any[]).find((t) => t.type === "page"); } catch { await sleep(200); }
  }
  if (!target) throw new Error("could not connect to Chrome DevTools");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = () => res(null); ws.onerror = () => rej(new Error("ws error")); });
  let id = 0; const pending = new Map<number, (v: any) => void>(); const problems: string[] = [];
  ws.onmessage = (ev) => {
    const m = JSON.parse(String(ev.data));
    if (m.id && pending.has(m.id)) { pending.get(m.id)!(m.result ?? m.error); pending.delete(m.id); }
    else if (m.method === "Runtime.exceptionThrown") problems.push("exception: " + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
    else if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type)) problems.push(`console.${m.params.type}: ` + m.params.args.map((a: any) => a.value ?? a.description).join(" "));
    else if (m.method === "Log.entryAdded" && ["error", "warning"].includes(m.params.entry.level)) problems.push(`log.${m.params.entry.level}: ${m.params.entry.text}`);
  };
  const send = (method: string, params: object = {}) => new Promise<any>((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evalJs = async (expr: string) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.value;
  const shot = async (name: string) => { const r = await send("Page.captureScreenshot", { format: "png" }); writeFileSync(join(outDir, name), Buffer.from(r.data, "base64")); console.log(`  screenshot: ${join(outDir, name)}`); };
  await send("Page.enable"); await send("Runtime.enable"); await send("Log.enable");
  await send("Page.navigate", { url });

  const waitHud = async (re: RegExp, ms: number) => { for (let t = 0; t < ms; t += 500) { const h = String(await evalJs("document.getElementById('hud').textContent")); if (re.test(h)) return h; await sleep(500); } return String(await evalJs("document.getElementById('hud').textContent")); };
  const check = (cond: boolean, what: string) => { console.log(`  ${cond ? "PASS" : "FAIL"}: ${what}`); if (!cond) failed = true; };

  console.log("[replay mode]");
  let hud = await waitHud(/visible\s+[1-9]/, 20000);
  console.log(hud.split("\n").map((l) => "    " + l).join("\n"));
  check(/particles\s+3,750/.test(hud), "HUD shows the replay's 3,750 particles");
  check(/visible\s+[1-9]/.test(hud), "frustum culling reports a non-zero visible count");
  check(/source\s+30\.0 frames\/s/.test(hud), "replay source rate is shown (30 frames/s, from the file header)");
  const fps = Number((/render\s+([\d.]+) FPS/.exec(hud) ?? [])[1]), ms = Number((/\(([\d.]+) ms\/frame/.exec(hud) ?? [])[1]);
  check(Math.abs(fps - 1000 / ms) / fps < 0.02, `FPS (${fps}) is consistent with frame time (${ms} ms)`);
  await sleep(1500); await shot("replay.png");
  const px = await evalJs(`(() => { const c = document.getElementById('view'); return [c.width, c.height]; })()`);
  check(px[0] > 100 && px[1] > 100, `canvas has a real size (${px[0]}x${px[1]})`);

  console.log("[browser SPH mode]");
  await evalJs(`(() => { const s = document.getElementById('mode'); s.value = 'sim'; s.dispatchEvent(new Event('change')); })()`);
  hud = await waitHud(/browser sim\s+8 substeps/, 20000);
  await sleep(3000); hud = String(await evalJs("document.getElementById('hud').textContent"));
  console.log(hud.split("\n").map((l) => "    " + l).join("\n"));
  check(/particles\s+[1-9]/.test(hud), "browser SPH produces particles");
  await shot("sim.png");

  console.log("[console]");
  problems.forEach((p) => console.log("  ! " + p));
  check(problems.filter((p) => !/GPU stall due to ReadPixels|Automatic fallback to software/.test(p)).length === 0, "no console errors or uncaught exceptions");
  ws.close();
} catch (e) {
  console.error("smoke test error:", (e as Error).message); failed = true;
} finally {
  chrome.kill();
}
process.exit(failed ? 1 : 0);
