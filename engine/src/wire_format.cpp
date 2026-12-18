#include "hydro/wire_format.h"

#include <cmath>
#include <cstring>

namespace hydro::wire {
namespace {

void put_u16(std::uint8_t* p, std::uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
void put_u32(std::uint8_t* p, std::uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (v >> (8 * i)) & 0xFF; }
void put_f32(std::uint8_t* p, float f) { std::uint32_t u; std::memcpy(&u, &f, 4); put_u32(p, u); }
std::uint16_t get_u16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
std::uint32_t get_u32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
float get_f32(const std::uint8_t* p) { const std::uint32_t u = get_u32(p); float f; std::memcpy(&f, &u, 4); return f; }

bool fail(std::string* e, const char* msg) { if (e) *e = msg; return false; }

}  // namespace

std::size_t frame_size(std::uint32_t n, std::uint16_t flags) {
  return kHeaderSize + 6u * static_cast<std::size_t>(n) + ((flags & kFlagHasSpeed) ? n : 0u);
}

// Double-precision arithmetic on purpose: identical results in C++ and TypeScript.
std::uint16_t quantize_pos(float v, float lo, float hi) {
  const double l = lo, h = hi;
  if (!(h > l) || std::isnan(v)) return 0;
  double t = (static_cast<double>(v) - l) / (h - l);
  t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
  return static_cast<std::uint16_t>(std::floor(t * 65535.0 + 0.5));
}

float dequantize_pos(std::uint16_t q, float lo, float hi) {
  const double l = lo, h = hi;
  return static_cast<float>(l + (static_cast<double>(q) / 65535.0) * (h - l));
}

std::uint8_t quantize_speed(float speed, float max_speed) {
  if (!(max_speed > 0.0f) || std::isnan(speed)) return 0;
  double t = static_cast<double>(speed) / static_cast<double>(max_speed);
  t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
  return static_cast<std::uint8_t>(std::floor(t * 255.0 + 0.5));
}

float dequantize_speed(std::uint8_t q, float max_speed) {
  return static_cast<float>(static_cast<double>(q) / 255.0 * static_cast<double>(max_speed));
}

void encode_frame(FrameHeader h, const float* xyz, const float* speed, std::vector<std::uint8_t>& out) {
  h.flags = speed ? static_cast<std::uint16_t>(h.flags | kFlagHasSpeed) : static_cast<std::uint16_t>(h.flags & ~kFlagHasSpeed);
  const std::uint32_t n = h.particle_count;
  out.assign(frame_size(n, h.flags), 0);
  std::uint8_t* p = out.data();
  put_u32(p + 0, kMagic);
  put_u16(p + 4, kVersion);
  put_u16(p + 6, h.flags);
  put_u32(p + 8, h.frame_id);
  put_u32(p + 12, n);
  for (int d = 0; d < 3; ++d) { put_f32(p + 16 + 4 * d, h.domain_min[d]); put_f32(p + 28 + 4 * d, h.domain_max[d]); }
  put_f32(p + 40, h.sim_ms); put_f32(p + 44, h.sort_ms); put_f32(p + 48, h.density_ms);
  put_f32(p + 52, h.force_ms); put_f32(p + 56, h.max_speed);
  std::uint8_t* pos = p + kHeaderSize;
  for (std::uint32_t i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d)
      put_u16(pos + 6 * static_cast<std::size_t>(i) + 2 * d, quantize_pos(xyz[3 * static_cast<std::size_t>(i) + d], h.domain_min[d], h.domain_max[d]));
  if (speed) {
    std::uint8_t* sp = pos + 6 * static_cast<std::size_t>(n);
    for (std::uint32_t i = 0; i < n; ++i) sp[i] = quantize_speed(speed[i], h.max_speed);
  }
}

bool decode_frame(const std::uint8_t* data, std::size_t size, DecodedFrame& out, std::string* error) {
  if (size < kHeaderSize) return fail(error, "message shorter than header");
  if (get_u32(data) != kMagic) return fail(error, "bad magic");
  if (get_u16(data + 4) != kVersion) return fail(error, "unsupported version");
  FrameHeader h;
  h.flags = get_u16(data + 6);
  h.frame_id = get_u32(data + 8);
  h.particle_count = get_u32(data + 12);
  for (int d = 0; d < 3; ++d) { h.domain_min[d] = get_f32(data + 16 + 4 * d); h.domain_max[d] = get_f32(data + 28 + 4 * d); }
  h.sim_ms = get_f32(data + 40); h.sort_ms = get_f32(data + 44); h.density_ms = get_f32(data + 48);
  h.force_ms = get_f32(data + 52); h.max_speed = get_f32(data + 56);
  if (size != frame_size(h.particle_count, h.flags)) return fail(error, "length does not match header");
  const std::uint32_t n = h.particle_count;
  out.header = h;
  out.xyz.assign(3 * static_cast<std::size_t>(n), 0.0f);
  const std::uint8_t* pos = data + kHeaderSize;
  for (std::uint32_t i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d)
      out.xyz[3 * static_cast<std::size_t>(i) + d] = dequantize_pos(get_u16(pos + 6 * static_cast<std::size_t>(i) + 2 * d), h.domain_min[d], h.domain_max[d]);
  out.speed.clear();
  if (h.flags & kFlagHasSpeed) {
    const std::uint8_t* sp = pos + 6 * static_cast<std::size_t>(n);
    out.speed.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) out.speed[i] = dequantize_speed(sp[i], h.max_speed);
  }
  return true;
}

}  // namespace hydro::wire
