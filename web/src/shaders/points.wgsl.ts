// Point-sprite debug renderer: camera-facing quads shaded as lit spheres,
// coloured by speed. Instance data comes from the culled buffer.
export default /* wgsl */ `
struct RU {
  proj: mat4x4<f32>,
  view: mat4x4<f32>,
  params: vec4<f32>,   // sprite radius (world), max speed for colouring, 0, 0
};
@group(0) @binding(0) var<uniform> U: RU;
@group(0) @binding(1) var<storage, read> pts: array<vec4<f32>>;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) speed: f32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
  let p = pts[ii];
  let c = corners[vi];
  let vpos = U.view * vec4<f32>(p.xyz, 1.0);
  var out: VOut;
  out.pos = U.proj * (vpos + vec4<f32>(c * U.params.x, 0.0, 0.0));
  out.uv = c;
  out.speed = p.w;
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  let n = vec3<f32>(in.uv, sqrt(1.0 - r2));
  let light = normalize(vec3<f32>(0.4, 0.7, 0.6));
  let diff = max(dot(n, light), 0.0) * 0.7 + 0.3;
  let t = clamp(in.speed / max(U.params.y, 1e-3), 0.0, 1.0);
  let deep = vec3<f32>(0.05, 0.25, 0.8);
  let foam = vec3<f32>(0.85, 0.95, 1.0);
  return vec4<f32>(mix(deep, foam, t) * diff, 1.0);
}
`;
