#pragma once
// Binary frame format, version 1. Specification: docs/protocol.md.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hydro::wire {

constexpr std::uint32_t kMagic = 0x52445948u;  // bytes "HYDR" (little-endian)
constexpr std::uint16_t kVersion = 1;
constexpr std::size_t kHeaderSize = 60;
constexpr std::uint16_t kFlagHasSpeed = 1;

struct FrameHeader {
  std::uint32_t frame_id = 0;
  std::uint32_t particle_count = 0;
  float domain_min[3] = {0, 0, 0};
  float domain_max[3] = {1, 1, 1};
  float sim_ms = 0, sort_ms = 0, density_ms = 0, force_ms = 0;  // 0 = not measured
  float max_speed = 0;  // scale for the u8 speed array
  std::uint16_t flags = 0;
};

struct DecodedFrame {
  FrameHeader header;
  std::vector<float> xyz;    // 3 * N, dequantized, interleaved
  std::vector<float> speed;  // N (empty unless kFlagHasSpeed)
};

std::size_t frame_size(std::uint32_t particle_count, std::uint16_t flags);

std::uint16_t quantize_pos(float v, float lo, float hi);
float dequantize_pos(std::uint16_t q, float lo, float hi);
std::uint8_t quantize_speed(float speed, float max_speed);
float dequantize_speed(std::uint8_t q, float max_speed);

// `xyz`: 3*N interleaved floats. `speed`: N floats, or nullptr (then the
// has-speed flag is cleared). header.particle_count and header.flags are
// overwritten from the arguments.
void encode_frame(FrameHeader header, const float* xyz, const float* speed, std::vector<std::uint8_t>& out);

// Returns false (and fills *error if given) on bad magic/version/length.
bool decode_frame(const std::uint8_t* data, std::size_t size, DecodedFrame& out, std::string* error = nullptr);

}  // namespace hydro::wire
