// Real WebGPU from Node (Dawn bindings). Tests skip cleanly if no adapter exists.
//
// The Dawn instance and adapter MUST stay referenced for as long as the device is used: if the
// JS wrappers are garbage-collected, the native instance is released and the process dies with an
// access violation the next time a GC runs during a buffer map (found by bisecting; it
// disappeared when GC was suppressed with --min-semi-space-size).
const keepAlive: unknown[] = [];

export async function getDevice(): Promise<GPUDevice | null> {
  try {
    const { create, globals } = await import("webgpu");
    Object.assign(globalThis, globals);
    const gpu = create([]);
    const adapter = await gpu.requestAdapter();
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    keepAlive.push(gpu, adapter, device);
    return device as unknown as GPUDevice;
  } catch {
    return null;
  }
}
