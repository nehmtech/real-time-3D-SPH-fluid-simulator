// Decouples render rate from the server's frame rate. Frames are shown one
// frame-interval late so there is always a "next" frame to blend toward.
export interface Sample<T> { a: T; b: T; alpha: number }

export class FrameInterpolator<T> {
  private frames: { t: number; data: T }[] = [];
  private interval = 0;

  /** Record a frame that arrived at time `t` (ms, monotonic). */
  push(t: number, data: T): void {
    const last = this.frames[this.frames.length - 1];
    if (last) {
      const dt = t - last.t;
      if (dt <= 0) return; // ignore out-of-order / duplicate timestamps
      this.interval = this.interval === 0 ? dt : this.interval * 0.8 + dt * 0.2; // smoothed
    }
    this.frames.push({ t, data });
    if (this.frames.length > 4) this.frames.shift();
  }

  /** Estimated ms between frames (0 until two frames have arrived). */
  get frameIntervalMs(): number { return this.interval; }

  /** What to draw at time `now`; null if no frame has arrived yet. */
  sample(now: number): Sample<T> | null {
    const fs = this.frames;
    if (fs.length === 0) return null;
    if (fs.length === 1) return { a: fs[0].data, b: fs[0].data, alpha: 0 };
    const target = now - this.interval;
    if (target <= fs[0].t) return { a: fs[0].data, b: fs[1].data, alpha: 0 };
    for (let i = 0; i + 1 < fs.length; ++i) {
      if (target < fs[i + 1].t) {
        return { a: fs[i].data, b: fs[i + 1].data, alpha: (target - fs[i].t) / (fs[i + 1].t - fs[i].t) };
      }
    }
    const last = fs[fs.length - 1].data; // starved: hold the newest frame, never extrapolate
    return { a: last, b: last, alpha: 0 };
  }
}
