// O(n^2) CPU reference for the WGSL simulation (same formulas, double precision).
// Used by tests only; not part of the app bundle.
import { type SimParams, particleMass } from "./params.ts";

export interface Fields { rho: Float64Array; p: Float64Array; acc: Float64Array }

export function evaluateFields(prm: SimParams, pos: Float32Array, vel: Float32Array): Fields {
  const n = pos.length / 3, h = prm.h, h2 = h * h, m = particleMass(prm);
  const poly6 = 315 / (64 * Math.PI * h ** 9), spiky = -45 / (Math.PI * h ** 6), visc = 45 / (Math.PI * h ** 6);
  const rho = new Float64Array(n), p = new Float64Array(n), acc = new Float64Array(3 * n);
  for (let i = 0; i < n; ++i) {
    let r = 0;
    for (let j = 0; j < n; ++j) {
      const dx = pos[3 * i] - pos[3 * j], dy = pos[3 * i + 1] - pos[3 * j + 1], dz = pos[3 * i + 2] - pos[3 * j + 2];
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < h2) r += m * poly6 * (h2 - r2) ** 3;
    }
    rho[i] = r;
    p[i] = Math.max(0, prm.stiffness * ((r / prm.restDensity) ** prm.gamma - 1));
  }
  for (let i = 0; i < n; ++i) {
    let fx = 0, fy = 0, fz = 0;
    for (let j = 0; j < n; ++j) {
      if (j === i) continue;
      const dx = pos[3 * i] - pos[3 * j], dy = pos[3 * i + 1] - pos[3 * j + 1], dz = pos[3 * i + 2] - pos[3 * j + 2];
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= h2 || r2 < 1e-12) continue;
      const r = Math.sqrt(r2), hr = h - r, invRhoJ = 1 / rho[j];
      const pc = (-m * (p[i] + p[j]) * 0.5 * invRhoJ * (spiky * hr * hr)) / r;
      const vc = prm.viscosity * m * invRhoJ * visc * hr;
      fx += pc * dx + vc * (vel[3 * j] - vel[3 * i]);
      fy += pc * dy + vc * (vel[3 * j + 1] - vel[3 * i + 1]);
      fz += pc * dz + vc * (vel[3 * j + 2] - vel[3 * i + 2]);
    }
    acc[3 * i] = fx / rho[i] + prm.gravity[0];
    acc[3 * i + 1] = fy / rho[i] + prm.gravity[1];
    acc[3 * i + 2] = fz / rho[i] + prm.gravity[2];
  }
  return { rho, p, acc };
}
