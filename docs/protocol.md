# Wire protocol (version 1)

Server → client: one **binary** WebSocket message per frame. Client → server:
**text** (JSON) control messages. All binary fields are **little-endian**.

## Frame message

| Offset | Size | Type | Field |
|---:|---:|---|---|
| 0 | 4 | u32 | magic `0x52445948` (bytes `48 59 44 52` = ASCII `HYDR`) |
| 4 | 2 | u16 | version (`1`) |
| 6 | 2 | u16 | flags (bit 0: velocity-magnitude array present) |
| 8 | 4 | u32 | frame id (increments by 1 per simulated frame) |
| 12 | 4 | u32 | particle count N |
| 16 | 12 | f32×3 | domain min (x, y, z) |
| 28 | 12 | f32×3 | domain max (x, y, z) |
| 40 | 4 | f32 | simulation time for this frame, ms (all kernels, CUDA events) |
| 44 | 4 | f32 | hash + sort + reorder + cell table, ms |
| 48 | 4 | f32 | density kernel, ms |
| 52 | 4 | f32 | force kernel, ms |
| 56 | 4 | f32 | max speed used to scale the speed array (m/s) |
| 60 | 6·N | u16×3 | positions, interleaved x,y,z |
| 60+6N | N | u8 | speed magnitude (only if flags bit 0) |

Total size: `60 + 6·N` bytes, or `60 + 7·N` with speeds. A receiver must reject a
message whose length differs from this, a wrong magic, or an unknown version
(a newer minor field set will bump the version, never reuse an offset).

Timings that the server did not measure are sent as `0`.

## Quantization

Position, per axis, with `lo = domain min`, `hi = domain max`:

```
q   = round( clamp((v - lo) / (hi - lo), 0, 1) * 65535 )        // u16
v'  = lo + (q / 65535) * (hi - lo)
```
Maximum error is `(hi - lo) / 131070` per axis (about 7.6 µm for a 1 m domain).
NaN encodes as `0`. A degenerate axis (`hi <= lo`) encodes as `0`.
Speed: `q = round(clamp(speed / max_speed, 0, 1) * 255)` (u8), `0` if `max_speed <= 0`.
Rounding is half-up on non-negative values. Both reference implementations
(C++ and TypeScript) do the arithmetic in double precision so they agree bit-for-bit;
`engine/tests/data/frame_v1.bin` is decoded by both test suites.

## Control messages (client → server, JSON text)

| `type` | Fields | Effect |
|---|---|---|
| `pause` / `resume` | none | stop / continue stepping (frames keep streaming) |
| `reset` | none | re-initialise the particle block |
| `params` | any of `viscosity`, `stiffness`, `rest_density`, `gravity: [x,y,z]` (numbers) | change simulation parameters |
| `splash` | `position: [x,y,z]`, `velocity: [x,y,z]`, `radius` (number > 0) | impulse to particles within `radius` of `position` |

Unknown `type`, non-finite numbers, wrong array lengths or `radius <= 0` are
rejected (`parseControl` in `web/src/net/protocol.ts`); the server must apply the
same checks and ignore invalid messages.

## Reference implementations
- C++: `engine/include/hydro/wire_format.h` (`hydro::wire`)
- TypeScript: `web/src/net/protocol.ts`
