import { cullWGSL, interpWGSL } from "../shaders/frames.wgsl.ts";
import { compileCheck, createBufferWith } from "./util.ts";
import type { FrameView } from "../net/protocol.ts";

const WG = 64;
const RO = "read-only-storage" as const;

interface Slot { frame: FrameView | null; pos: GPUBuffer; spd: GPUBuffer; cap: number }

/** Dequantize + interpolate two received frames on the GPU into a vec4 point buffer. */
export class InterpPass {
  private pipeline: GPUComputePipeline;
  private bgl: GPUBindGroupLayout;
  private uniform: GPUBuffer;
  private slots: [Slot, Slot];
  out: GPUBuffer;
  private outCap = 0;
  private device: GPUDevice;

  private constructor(device: GPUDevice, module: GPUShaderModule) {
    this.device = device;
    const e = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } });
    this.bgl = device.createBindGroupLayout({ entries: [e(0, "uniform"), e(1, RO), e(2, RO), e(3, RO), e(4, RO), e(5, "storage")] });
    this.pipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.bgl] }), compute: { module, entryPoint: "k_interp" } });
    this.uniform = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const slot = (): Slot => ({ frame: null, pos: device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
      spd: device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), cap: 0 });
    this.slots = [slot(), slot()];
    this.out = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  static async create(device: GPUDevice): Promise<InterpPass> {
    return new InterpPass(device, await compileCheck(device, "interp", interpWGSL));
  }

  private upload(slot: Slot, f: FrameView): void {
    const n = f.header.particleCount;
    const posBytes = Math.ceil((6 * n) / 4) * 4, spdBytes = Math.ceil(n / 4) * 4;
    if (slot.cap < n) {
      slot.pos.destroy(); slot.spd.destroy();
      slot.pos = this.device.createBuffer({ size: Math.max(4, posBytes), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      slot.spd = this.device.createBuffer({ size: Math.max(4, spdBytes), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      slot.cap = n;
    }
    const p = new Uint8Array(posBytes); p.set(f.positions);
    this.device.queue.writeBuffer(slot.pos, 0, p);
    if (f.speeds) { const s = new Uint8Array(spdBytes); s.set(f.speeds); this.device.queue.writeBuffer(slot.spd, 0, s); }
    slot.frame = f;
  }

  /** Make slot A hold frame `a` and slot B hold frame `b`, re-uploading only what changed. */
  private ensure(a: FrameView, b: FrameView): void {
    const [sa, sb] = this.slots;
    if (sa.frame !== a) {
      if (sb.frame === a) { this.slots = [sb, sa]; } else this.upload(sa, a);
    }
    if (this.slots[1].frame !== b) this.upload(this.slots[1], b);
  }

  /** Encode interpolation; returns the number of particles written to `out`. */
  encode(encoder: GPUCommandEncoder, a: FrameView, b: FrameView, alpha: number): number {
    const n = Math.min(a.header.particleCount, b.header.particleCount);
    this.ensure(a, b);
    if (this.outCap < n) {
      this.out.destroy();
      this.out = this.device.createBuffer({ size: 16 * n, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      this.outCap = n;
    }
    const u = new ArrayBuffer(96), uu = new Uint32Array(u), uf = new Float32Array(u);
    uu[0] = n; uu[1] = a.speeds ? 1 : 0; uu[2] = b.speeds ? 1 : 0;
    uf.set(a.header.domainMin, 4); uf.set(a.header.domainMax, 8); uf.set(b.header.domainMin, 12); uf.set(b.header.domainMax, 16);
    uf[20] = alpha; uf[21] = a.header.maxSpeed; uf[22] = b.header.maxSpeed;
    this.device.queue.writeBuffer(this.uniform, 0, u);
    const bg = this.device.createBindGroup({ layout: this.bgl, entries: [
      { binding: 0, resource: { buffer: this.uniform } }, { binding: 1, resource: { buffer: this.slots[0].pos } },
      { binding: 2, resource: { buffer: this.slots[1].pos } }, { binding: 3, resource: { buffer: this.slots[0].spd } },
      { binding: 4, resource: { buffer: this.slots[1].spd } }, { binding: 5, resource: { buffer: this.out } }] });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / WG));
    pass.end();
    return n;
  }
}

/** Frustum culling into a compacted buffer, producing indirect draw arguments. */
export class CullPass {
  private pipeline: GPUComputePipeline;
  private finish: GPUComputePipeline;
  private bgl: GPUBindGroupLayout;
  private uniform: GPUBuffer;
  readonly counter: GPUBuffer;
  readonly args: GPUBuffer;       // DrawIndirect arguments (16 bytes)
  visible: GPUBuffer;
  private cap = 0;
  private device: GPUDevice;

  private constructor(device: GPUDevice, module: GPUShaderModule) {
    this.device = device;
    const e = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } });
    this.bgl = device.createBindGroupLayout({ entries: [e(0, "uniform"), e(1, RO), e(2, "storage"), e(3, "storage"), e(4, "storage")] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.pipeline = device.createComputePipeline({ layout, compute: { module, entryPoint: "k_cull" } });
    this.finish = device.createComputePipeline({ layout, compute: { module, entryPoint: "k_finish" } });
    this.uniform = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.counter = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.args = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC });
    this.visible = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  static async create(device: GPUDevice): Promise<CullPass> {
    return new CullPass(device, await compileCheck(device, "cull", cullWGSL));
  }

  encode(encoder: GPUCommandEncoder, points: GPUBuffer, n: number, planes: Float32Array, radius: number): void {
    if (this.cap < n) {
      this.visible.destroy();
      this.visible = this.device.createBuffer({ size: 16 * Math.max(1, n), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      this.cap = n;
    }
    const u = new ArrayBuffer(128), uf = new Float32Array(u), uu = new Uint32Array(u);
    uf.set(planes, 0); uu[24] = n; uf[28] = radius;
    this.device.queue.writeBuffer(this.uniform, 0, u);
    encoder.clearBuffer(this.counter);
    const bg = this.device.createBindGroup({ layout: this.bgl, entries: [
      { binding: 0, resource: { buffer: this.uniform } }, { binding: 1, resource: { buffer: points } },
      { binding: 2, resource: { buffer: this.visible } }, { binding: 3, resource: { buffer: this.counter } },
      { binding: 4, resource: { buffer: this.args } }] });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / WG));
    pass.setPipeline(this.finish); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1);
    pass.end();
  }
}
