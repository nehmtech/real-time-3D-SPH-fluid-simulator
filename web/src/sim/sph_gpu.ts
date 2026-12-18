import sphWGSL from "../shaders/sph.wgsl.ts";
import { compileCheck, createBufferWith, readBuffer } from "../gpu/util.ts";
import { type SimParams, type Splash, gridDims, packParams } from "./params.ts";

const WG = 64;

/** Browser-side SPH on the GPU. positions: interleaved xyz, all inside the domain. */
export class SphGpu {
  readonly n: number;
  readonly posBuffer: GPUBuffer;   // vec4 per particle: xyz, speed (consumed by the renderer)
  private velBuffer: GPUBuffer;
  private densBuffer: GPUBuffer;
  private accBuffer: GPUBuffer;
  private headBuffer: GPUBuffer;
  private nextBuffer: GPUBuffer;
  private uniform: GPUBuffer;
  private bindGroup: GPUBindGroup;
  private pipes: Record<"clear" | "build" | "density" | "force" | "integrate", GPUComputePipeline>;
  private cells: number;
  private initial: Float32Array;

  private device: GPUDevice;
  private params: SimParams;

  private constructor(device: GPUDevice, params: SimParams, positions: Float32Array, module: GPUShaderModule) {
    this.device = device;
    this.params = params;
    const n = (this.n = positions.length / 3);
    if (!Number.isInteger(n) || n === 0) throw new Error("positions must be a non-empty multiple of 3");
    for (let i = 0; i < positions.length; ++i) {
      const d = i % 3;
      if (!(positions[i] >= params.domainMin[d] && positions[i] <= params.domainMax[d]))
        throw new Error(`particle ${Math.floor(i / 3)} is outside the simulation domain`);
    }
    this.initial = positions.slice();
    const [nx, ny, nz] = gridDims(params);
    this.cells = nx * ny * nz;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    this.posBuffer = createBufferWith(device, S, this.vec4Positions(positions));
    this.velBuffer = createBufferWith(device, S, new Float32Array(4 * n));
    this.densBuffer = createBufferWith(device, S, new Float32Array(2 * n));
    this.accBuffer = createBufferWith(device, S, new Float32Array(4 * n));
    this.headBuffer = createBufferWith(device, S, new Int32Array(this.cells));
    this.nextBuffer = createBufferWith(device, S, new Int32Array(n));
    this.uniform = createBufferWith(device, GPUBufferUsage.UNIFORM, new Uint8Array(packParams(params, n)));

    const entry = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } });
    const bgl = device.createBindGroupLayout({
      entries: [entry(0, "uniform"), ...[1, 2, 3, 4, 5, 6].map((b) => entry(b, "storage"))],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const mk = (entryPoint: string) => device.createComputePipeline({ layout, compute: { module, entryPoint } });
    this.pipes = { clear: mk("k_clear"), build: mk("k_build"), density: mk("k_density"), force: mk("k_force"), integrate: mk("k_integrate") };
    this.bindGroup = device.createBindGroup({
      layout: bgl,
      entries: [this.uniform, this.posBuffer, this.velBuffer, this.densBuffer, this.accBuffer, this.headBuffer, this.nextBuffer]
        .map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  static async create(device: GPUDevice, params: SimParams, positions: Float32Array): Promise<SphGpu> {
    return new SphGpu(device, params, positions, await compileCheck(device, "sph.wgsl", sphWGSL));
  }

  private vec4Positions(p: Float32Array) {
    const out = new Float32Array(4 * this.n);
    for (let i = 0; i < this.n; ++i) out.set(p.subarray(3 * i, 3 * i + 3), 4 * i);
    return out;
  }

  private encodeFields(pass: GPUComputePassEncoder): void {
    const groups = Math.ceil(this.n / WG);
    const run = (p: GPUComputePipeline, count: number) => {
      pass.setPipeline(p); pass.setBindGroup(0, this.bindGroup); pass.dispatchWorkgroups(count);
    };
    run(this.pipes.clear, Math.ceil(this.cells / WG));
    run(this.pipes.build, groups);
    run(this.pipes.density, groups);
    run(this.pipes.force, groups);
  }

  /** Density, pressure and accelerations at the current state (no integration). */
  evaluate(encoder: GPUCommandEncoder): void {
    const pass = encoder.beginComputePass();
    this.encodeFields(pass);
    pass.end();
  }

  /** Advance `substeps` timesteps (one compute pass). */
  step(encoder: GPUCommandEncoder, substeps: number): void {
    const pass = encoder.beginComputePass();
    const groups = Math.ceil(this.n / WG);
    for (let s = 0; s < substeps; ++s) {
      this.encodeFields(pass);
      pass.setPipeline(this.pipes.integrate); pass.setBindGroup(0, this.bindGroup); pass.dispatchWorkgroups(groups);
    }
    pass.end();
  }

  /** Set (or clear with null) the interaction impulse used by the next steps. */
  setSplash(splash: Splash | null): void {
    this.device.queue.writeBuffer(this.uniform, 0, packParams(this.params, this.n, splash));
  }

  reset(): void {
    const q = this.device.queue;
    q.writeBuffer(this.posBuffer, 0, this.vec4Positions(this.initial));
    q.writeBuffer(this.velBuffer, 0, new Float32Array(4 * this.n));
    this.setSplash(null);
  }

  /** Overwrite velocities (xyz interleaved); used by tests to exercise viscosity. */
  setVelocities(v: Float32Array): void {
    const out = new Float32Array(4 * this.n);
    for (let i = 0; i < this.n; ++i) out.set(v.subarray(3 * i, 3 * i + 3), 4 * i);
    this.device.queue.writeBuffer(this.velBuffer, 0, out);
  }

  async readState() {
    const n = this.n;
    const pos = await readBuffer(this.device, this.posBuffer, 16 * n);
    const vel = await readBuffer(this.device, this.velBuffer, 16 * n);
    const dens = await readBuffer(this.device, this.densBuffer, 8 * n);
    const acc = await readBuffer(this.device, this.accBuffer, 16 * n);
    return { pos: new Float32Array(pos), vel: new Float32Array(vel), dens: new Float32Array(dens), acc: new Float32Array(acc) };
  }

  destroy(): void {
    for (const b of [this.posBuffer, this.velBuffer, this.densBuffer, this.accBuffer, this.headBuffer, this.nextBuffer, this.uniform]) b.destroy();
  }
}
