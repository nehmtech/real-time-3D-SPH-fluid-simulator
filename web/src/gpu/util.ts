/** Read a GPU buffer back to the CPU (tests, replay recording, telemetry). */
export async function readBuffer(device: GPUDevice, src: GPUBuffer, byteLength: number): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange().slice(0);
  staging.unmap();
  staging.destroy();
  return copy;
}

/**
 * Create a buffer initialised from `data` (size rounded up to a multiple of 4, min 4).
 * Uses mappedAtCreation rather than queue.writeBuffer: it is equally valid in browsers and avoids a
 * native crash seen in Dawn's Node bindings when writeBuffer is given short-lived typed arrays.
 */
export function createBufferWith(device: GPUDevice, usage: GPUBufferUsageFlags, data: ArrayBufferView): GPUBuffer {
  const size = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
  new Uint8Array(buf.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  buf.unmap();
  return buf;
}

export async function compileCheck(device: GPUDevice, label: string, code: string): Promise<GPUShaderModule> {
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length) {
    throw new Error(`WGSL compile error in ${label}:\n` + errors.map((m) => `  line ${m.lineNum}: ${m.message}`).join("\n"));
  }
  return module;
}
