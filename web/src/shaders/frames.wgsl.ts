// Frame pipeline: (1) dequantize two received frames and interpolate between
// them, (2) frustum-cull into a compacted buffer + indirect draw arguments.
export const interpWGSL = /* wgsl */ `
struct IU {
  counts: vec4<u32>,   // n, hasSpeedA, hasSpeedB, 0
  min_a: vec4<f32>,
  max_a: vec4<f32>,
  min_b: vec4<f32>,
  max_b: vec4<f32>,
  misc: vec4<f32>,     // alpha, maxSpeedA, maxSpeedB, 0
};
@group(0) @binding(0) var<uniform> U: IU;
@group(0) @binding(1) var<storage, read> pos_a: array<u32>;   // packed u16 xyz, 6 bytes/particle
@group(0) @binding(2) var<storage, read> pos_b: array<u32>;
@group(0) @binding(3) var<storage, read> spd_a: array<u32>;    // packed u8 speeds
@group(0) @binding(4) var<storage, read> spd_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_pts: array<vec4<f32>>;

fn u16_at(buf_a: bool, byte_off: u32) -> f32 {
  var w: u32;
  if (buf_a) { w = pos_a[byte_off >> 2u]; } else { w = pos_b[byte_off >> 2u]; }
  return f32((w >> ((byte_off & 2u) * 8u)) & 0xFFFFu);
}

fn u8_at(buf_a: bool, byte_off: u32) -> f32 {
  var w: u32;
  if (buf_a) { w = spd_a[byte_off >> 2u]; } else { w = spd_b[byte_off >> 2u]; }
  return f32((w >> ((byte_off & 3u) * 8u)) & 0xFFu);
}

@compute @workgroup_size(64)
fn k_interp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= U.counts.x) { return; }
  let o = i * 6u;
  let qa = vec3<f32>(u16_at(true, o), u16_at(true, o + 2u), u16_at(true, o + 4u)) / 65535.0;
  let qb = vec3<f32>(u16_at(false, o), u16_at(false, o + 2u), u16_at(false, o + 4u)) / 65535.0;
  let pa = U.min_a.xyz + qa * (U.max_a.xyz - U.min_a.xyz);
  let pb = U.min_b.xyz + qb * (U.max_b.xyz - U.min_b.xyz);
  var sa = 0.0;
  var sb = 0.0;
  if (U.counts.y != 0u) { sa = u8_at(true, i) / 255.0 * U.misc.y; }
  if (U.counts.z != 0u) { sb = u8_at(false, i) / 255.0 * U.misc.z; }
  let t = U.misc.x;
  out_pts[i] = vec4<f32>(mix(pa, pb, t), mix(sa, sb, t));
}
`;

export const cullWGSL = /* wgsl */ `
struct CU {
  planes: array<vec4<f32>, 6>,
  info: vec4<u32>,       // n, 0, 0, 0
  radius: vec4<f32>,     // world-space sphere radius used for the test
};
@group(0) @binding(0) var<uniform> U: CU;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> counter: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(64)
fn k_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= U.info.x) { return; }
  let p = src[i];
  for (var k = 0u; k < 6u; k++) {
    let pl = U.planes[k];
    if (dot(pl.xyz, p.xyz) + pl.w < -U.radius.x) { return; }
  }
  let idx = atomicAdd(&counter[0], 1u);
  dst[idx] = p;
}

// DrawIndirect arguments: vertexCount, instanceCount, firstVertex, firstInstance.
@compute @workgroup_size(1)
fn k_finish() {
  args[0] = 6u;
  args[1] = atomicLoad(&counter[0]);
  args[2] = 0u;
  args[3] = 0u;
}
`;
