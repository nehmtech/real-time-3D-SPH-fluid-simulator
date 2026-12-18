// WebSocket client for the CUDA server: binary frames in, JSON control messages out.
import { serializeControl, viewFrame, type ControlMessage, type FrameView } from "./protocol.ts";

export interface LiveCallbacks {
  onFrame(frame: FrameView, bytes: number, arrivalMs: number): void;
  onStatus(text: string): void;
}

export class LiveClient {
  private ws: WebSocket | null = null;
  private url: string;
  private cb: LiveCallbacks;

  constructor(url: string, cb: LiveCallbacks) {
    this.url = url;
    this.cb = cb;
  }

  connect(): void {
    this.close();
    this.cb.onStatus(`connecting to ${this.url} ...`);
    let ws: WebSocket;
    try { ws = new WebSocket(this.url); } catch (e) { this.cb.onStatus(`invalid URL: ${String(e)}`); return; }
    ws.binaryType = "arraybuffer";
    ws.onopen = () => this.cb.onStatus("connected");
    ws.onclose = () => this.cb.onStatus("disconnected");
    ws.onerror = () => this.cb.onStatus("connection error (is the server running?)");
    ws.onmessage = (ev) => {
      if (!(ev.data instanceof ArrayBuffer)) return;
      try { this.cb.onFrame(viewFrame(ev.data), ev.data.byteLength, performance.now()); }
      catch (e) { this.cb.onStatus(`dropped bad frame: ${(e as Error).message}`); }
    };
    this.ws = ws;
  }

  send(msg: ControlMessage): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(serializeControl(msg));
  }

  close(): void { this.ws?.close(); this.ws = null; }
}
