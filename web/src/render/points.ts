import pointsWGSL from "../shaders/points.wgsl.ts";
import { compileCheck } from "../gpu/util.ts";

/** Point-sprite debug renderer; draws the culled buffer with an indirect draw. */
export class PointRenderer {
  private pipeline: GPURenderPipeline;
  private uniform: GPUBuffer;
  private depth: GPUTexture | null = null;
  private device: GPUDevice;

  private constructor(device: GPUDevice, format: GPUTextureFormat, module: GPUShaderModule) {
    this.device = device;
    this.pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
    this.uniform = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  static async create(device: GPUDevice, format: GPUTextureFormat): Promise<PointRenderer> {
    return new PointRenderer(device, format, await compileCheck(device, "points", pointsWGSL));
  }

  private depthView(w: number, h: number): GPUTextureView {
    if (!this.depth || this.depth.width !== w || this.depth.height !== h) {
      this.depth?.destroy();
      this.depth = this.device.createTexture({ size: [w, h], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    return this.depth.createView();
  }

  draw(encoder: GPUCommandEncoder, target: GPUTexture, points: GPUBuffer, args: GPUBuffer,
       proj: Float32Array, view: Float32Array, spriteRadius: number, maxSpeed: number): void {
    const u = new Float32Array(36);
    u.set(proj, 0); u.set(view, 16); u.set([spriteRadius, maxSpeed, 0, 0], 32);
    this.device.queue.writeBuffer(this.uniform, 0, u);
    const bg = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.uniform } }, { binding: 1, resource: { buffer: points } }] });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.createView(), clearValue: { r: 0.04, g: 0.05, b: 0.07, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: this.depthView(target.width, target.height), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, bg); pass.drawIndirect(args, 0);
    pass.end();
  }
}
