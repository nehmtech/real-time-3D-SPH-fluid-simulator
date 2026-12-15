// Milestone 1 placeholder: real WebGPU client lands in Milestone 5.
export async function hasWebGPU(): Promise<boolean> {
  return "gpu" in navigator && (await navigator.gpu.requestAdapter()) !== null;
}
