// Browser-side SPH (WGSL compute). Neighbour search: uniform grid with per-cell
// linked lists built by atomics (clear -> build -> density -> force -> integrate).
// Same formulas as engine/include/hydro/sph_kernels.h. Uniform layout: see
// packParams() in src/sim/params.ts.
export default /* wgsl */ `
struct Params {
  dims: vec4<u32>,        // nx, ny, nz, particle count
  dmin: vec4<f32>,
  dmax: vec4<f32>,
  grav: vec4<f32>,
  kern: vec4<f32>,        // h, h^2, poly6, spiky
  kern2: vec4<f32>,       // visc laplacian, mass, rest density, B
  kern3: vec4<f32>,       // gamma, mu, dt, 1/h
  splash_pos: vec4<f32>,  // xyz, radius (0 = off)
  splash_acc: vec4<f32>,  // xyz acceleration at the centre
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;   // xyz, speed
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dens: array<vec2<f32>>;  // rho, pressure
@group(0) @binding(4) var<storage, read_write> acc: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> head: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> next: array<i32>;

fn cell_of(p: vec3<f32>) -> vec3<i32> {
  let maxc = vec3<i32>(i32(P.dims.x) - 1, i32(P.dims.y) - 1, i32(P.dims.z) - 1);
  let c = vec3<i32>(floor((p - P.dmin.xyz) * P.kern3.w));
  return clamp(c, vec3<i32>(0, 0, 0), maxc);
}

fn cell_index(c: vec3<i32>) -> i32 {
  return (c.z * i32(P.dims.y) + c.y) * i32(P.dims.x) + c.x;
}

fn in_grid(c: vec3<i32>) -> bool {
  return c.x >= 0 && c.y >= 0 && c.z >= 0 &&
         c.x < i32(P.dims.x) && c.y < i32(P.dims.y) && c.z < i32(P.dims.z);
}

@compute @workgroup_size(64)
fn k_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < P.dims.x * P.dims.y * P.dims.z) {
    atomicStore(&head[gid.x], -1);
  }
}

@compute @workgroup_size(64)
fn k_build(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.dims.w) { return; }
  let c = cell_index(cell_of(pos[i].xyz));
  next[i] = atomicExchange(&head[c], i32(i));
}

@compute @workgroup_size(64)
fn k_density(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.dims.w) { return; }
  let xi = pos[i].xyz;
  let c = cell_of(xi);
  let h2 = P.kern.y;
  let poly6 = P.kern.z;
  let m = P.kern2.y;
  var rho = 0.0;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let nc = c + vec3<i32>(dx, dy, dz);
        if (!in_grid(nc)) { continue; }
        var j = atomicLoad(&head[cell_index(nc)]);
        loop {
          if (j < 0) { break; }
          let d = xi - pos[j].xyz;
          let r2 = dot(d, d);
          if (r2 < h2) {
            let t = h2 - r2;
            rho += m * poly6 * t * t * t;
          }
          j = next[j];
        }
      }
    }
  }
  let p = max(0.0, P.kern2.w * (pow(rho / P.kern2.z, P.kern3.x) - 1.0));
  dens[i] = vec2<f32>(rho, p);
}

@compute @workgroup_size(64)
fn k_force(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.dims.w) { return; }
  let xi = pos[i].xyz;
  let vi = vel[i].xyz;
  let di = dens[i];
  let c = cell_of(xi);
  let h = P.kern.x;
  let h2 = P.kern.y;
  let spiky = P.kern.w;
  let visc = P.kern2.x;
  let m = P.kern2.y;
  let mu = P.kern3.y;
  var f = vec3<f32>(0.0, 0.0, 0.0);
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let nc = c + vec3<i32>(dx, dy, dz);
        if (!in_grid(nc)) { continue; }
        var j = atomicLoad(&head[cell_index(nc)]);
        loop {
          if (j < 0) { break; }
          if (u32(j) != i) {
            let d = xi - pos[j].xyz;
            let r2 = dot(d, d);
            if (r2 < h2 && r2 > 1e-12) {
              let r = sqrt(r2);
              let hr = h - r;
              let dj = dens[j];
              let inv_rho_j = 1.0 / dj.x;
              let pc = -m * (di.y + dj.y) * 0.5 * inv_rho_j * (spiky * hr * hr) / r;
              f += pc * d;
              f += (mu * m * inv_rho_j * visc * hr) * (vel[j].xyz - vi);
            }
          }
          j = next[j];
        }
      }
    }
  }
  var a = f / di.x + P.grav.xyz;
  let sr = P.splash_pos.w;
  if (sr > 0.0) {
    let ds = xi - P.splash_pos.xyz;
    let dist = length(ds);
    if (dist < sr) { a += P.splash_acc.xyz * (1.0 - dist / sr); }
  }
  acc[i] = vec4<f32>(a, 0.0);
}

@compute @workgroup_size(64)
fn k_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.dims.w) { return; }
  let dt = P.kern3.z;
  var v = vel[i].xyz + acc[i].xyz * dt;
  var x = pos[i].xyz + v * dt;
  let lo = P.dmin.xyz;
  let hi = P.dmax.xyz;
  let below = x < lo;
  let above = x > hi;
  x = select(x, lo, below);
  x = select(x, hi, above);
  v = select(v, v * -0.3, below | above);
  pos[i] = vec4<f32>(x, length(v));
  vel[i] = vec4<f32>(v, 0.0);
}
`;
