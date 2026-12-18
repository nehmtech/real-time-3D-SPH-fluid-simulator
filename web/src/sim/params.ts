import type { Vec3 } from "../math/mat4.ts";

export interface SimParams {
  h: number;            // smoothing radius (m)
  restDensity: number;  // kg/m^3
  stiffness: number;    // Tait B (Pa)
  gamma: number;
  viscosity: number;
  dt: number;
  gravity: Vec3;
  domainMin: Vec3;
  domainMax: Vec3;
}

// Browser/replay defaults. stiffness is chosen so the numerical sound speed
// c0 = sqrt(gamma*B/rho0) is ~14.5 m/s, about 10x the expected flow speed, and
// dt satisfies CFL: dt <= 0.25*h/c0 ~ 6.9e-4 (we use 5e-4). The engine's
// default stiffness (50) is for the static-lattice tests and is far too soft for
// a dam break under gravity.
export const defaultParams: SimParams = {
  h: 0.04, restDensity: 1000, stiffness: 30000, gamma: 7, viscosity: 2, dt: 0.0005,
  gravity: [0, -9.81, 0], domainMin: [0, 0, 0], domainMax: [1, 0.7, 0.5],
};

export const particleMass = (p: SimParams) => p.restDensity * (p.h / 2) ** 3;

export function gridDims(p: SimParams): [number, number, number] {
  return [0, 1, 2].map((d) => Math.max(1, Math.ceil((p.domainMax[d] - p.domainMin[d]) / p.h))) as [number, number, number];
}

export interface Splash { position: Vec3; radius: number; accel: Vec3 }

/** Uniform block, 9 x vec4 = 144 bytes; layout must match `Params` in sph.wgsl. */
export function packParams(p: SimParams, n: number, splash?: Splash | null): ArrayBuffer {
  const buf = new ArrayBuffer(144);
  const u = new Uint32Array(buf), f = new Float32Array(buf);
  const [nx, ny, nz] = gridDims(p);
  u[0] = nx; u[1] = ny; u[2] = nz; u[3] = n;
  f.set(p.domainMin, 4); f.set(p.domainMax, 8); f.set(p.gravity, 12);
  const h = p.h;
  f.set([h, h * h, 315 / (64 * Math.PI * h ** 9), -45 / (Math.PI * h ** 6)], 16);
  f.set([45 / (Math.PI * h ** 6), particleMass(p), p.restDensity, p.stiffness], 20);
  f.set([p.gamma, p.viscosity, p.dt, 1 / h], 24);
  if (splash) { f.set(splash.position, 28); f[31] = splash.radius; f.set(splash.accel, 32); }
  return buf;
}

/** Regular lattice filling [lo, hi] inclusive: lo + i*spacing, x fastest (matches the C++ make_block). */
export function makeBlock(lo: Vec3, hi: Vec3, spacing: number, maxCount = Infinity): Float32Array {
  const dims = [0, 1, 2].map((d) => {
    const span = hi[d] - lo[d];
    return span < 0 ? 0 : Math.floor(span / spacing + 1e-3) + 1;
  });
  const n = Math.min(dims[0] * dims[1] * dims[2], maxCount);
  const out = new Float32Array(3 * n);
  for (let k = 0; k < n; ++k) {
    out[3 * k] = lo[0] + (k % dims[0]) * spacing;
    out[3 * k + 1] = lo[1] + (Math.floor(k / dims[0]) % dims[1]) * spacing;
    out[3 * k + 2] = lo[2] + Math.floor(k / (dims[0] * dims[1])) * spacing;
  }
  return out;
}
