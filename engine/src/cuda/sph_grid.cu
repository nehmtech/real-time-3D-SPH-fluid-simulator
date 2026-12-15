// Grid-accelerated SPH. Particles are physically re-ordered by cell every
// evaluation, so a cell's particles are contiguous in memory: neighbour loops
// read consecutive addresses (coalesced/cached) instead of scattered ones.
// The sort uses Thrust's radix sort (CUB under the hood); a custom sort is a
// stretch goal. Known cost: thrust allocates temp storage per call (see
// docs/optimization-log.md when profiled in Milestone 8).
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include "cuda_check.h"
#include "hydro/grid.h"
#include "hydro/sph_grid.h"
#include "hydro/sph_kernels.h"


namespace hydro::cuda {
namespace {

struct Buf { float *x, *y, *z, *vx, *vy, *vz; int* id; };       // sorted-order state
struct Fields { float *rho, *p, *ax, *ay, *az; };               // per sorted slot

__global__ void hash_kernel(const Buf b, GridParams g, int n, unsigned* keys, int* idx) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int cx = cell_coord(b.x[i], g.origin[0], g.inv_cell, g.dim[0]);
  const int cy = cell_coord(b.y[i], g.origin[1], g.inv_cell, g.dim[1]);
  const int cz = cell_coord(b.z[i], g.origin[2], g.inv_cell, g.dim[2]);
  keys[i] = static_cast<unsigned>(cell_index(cx, cy, cz, g.dim));
  idx[i] = i;
}

__global__ void gather_kernel(const Buf in, Buf out, const int* idx, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int s = idx[i];
  out.x[i] = in.x[s]; out.y[i] = in.y[s]; out.z[i] = in.z[s];
  out.vx[i] = in.vx[s]; out.vy[i] = in.vy[s]; out.vz[i] = in.vz[s];
  out.id[i] = in.id[s];
}

// start[c] = first sorted slot of cell c (-1 if empty), end[c] = one past last.
__global__ void cell_range_kernel(const unsigned* keys, int n, int* start, int* end) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned c = keys[i];
  if (i == 0 || keys[i - 1] != c) start[c] = i;
  if (i == n - 1 || keys[i + 1] != c) end[c] = i + 1;
}

__global__ void density_kernel(const Buf b, Fields f, const int* start, const int* end, GridParams g,
                               int n, KernelCoeffs k, float m, float rho0, float B, float gamma) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float xi = b.x[i], yi = b.y[i], zi = b.z[i];
  const int cx = cell_coord(xi, g.origin[0], g.inv_cell, g.dim[0]);
  const int cy = cell_coord(yi, g.origin[1], g.inv_cell, g.dim[1]);
  const int cz = cell_coord(zi, g.origin[2], g.inv_cell, g.dim[2]);
  float rho = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const int nz = cz + dz; if (nz < 0 || nz >= g.dim[2]) continue;
    for (int dy = -1; dy <= 1; ++dy) {
      const int ny = cy + dy; if (ny < 0 || ny >= g.dim[1]) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        const int nx = cx + dx; if (nx < 0 || nx >= g.dim[0]) continue;
        const int c = cell_index(nx, ny, nz, g.dim);
        const int s = start[c]; if (s < 0) continue;
        for (int j = s, e = end[c]; j < e; ++j) {
          const float ddx = xi - b.x[j], ddy = yi - b.y[j], ddz = zi - b.z[j];
          const float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (r2 < k.h2) rho += m * w_poly6(k, r2);
        }
      }
    }
  }
  f.rho[i] = rho;
  f.p[i] = tait_pressure(rho, rho0, B, gamma);
}

__global__ void force_kernel(const Buf b, Fields f, const int* start, const int* end, GridParams g,
                             int n, KernelCoeffs k, float m, float mu, float3 grav) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float xi = b.x[i], yi = b.y[i], zi = b.z[i];
  const float vxi = b.vx[i], vyi = b.vy[i], vzi = b.vz[i], pi_ = f.p[i];
  const int cx = cell_coord(xi, g.origin[0], g.inv_cell, g.dim[0]);
  const int cy = cell_coord(yi, g.origin[1], g.inv_cell, g.dim[1]);
  const int cz = cell_coord(zi, g.origin[2], g.inv_cell, g.dim[2]);
  float fx = 0, fy = 0, fz = 0;
  for (int dz = -1; dz <= 1; ++dz) {
    const int nz = cz + dz; if (nz < 0 || nz >= g.dim[2]) continue;
    for (int dy = -1; dy <= 1; ++dy) {
      const int ny = cy + dy; if (ny < 0 || ny >= g.dim[1]) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        const int nx = cx + dx; if (nx < 0 || nx >= g.dim[0]) continue;
        const int c = cell_index(nx, ny, nz, g.dim);
        const int s = start[c]; if (s < 0) continue;
        for (int j = s, e = end[c]; j < e; ++j) {
          if (j == i) continue;
          const float ddx = xi - b.x[j], ddy = yi - b.y[j], ddz = zi - b.z[j];
          const float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (r2 >= k.h2 || r2 < 1e-12f) continue;
          const float r = sqrtf(r2);
          const float inv_rho_j = 1.0f / f.rho[j];
          const float pc = -m * (pi_ + f.p[j]) * 0.5f * inv_rho_j * spiky_scale(k, r) / r;
          fx += pc * ddx; fy += pc * ddy; fz += pc * ddz;
          const float vc = mu * m * inv_rho_j * visc_laplacian(k, r);
          fx += vc * (b.vx[j] - vxi); fy += vc * (b.vy[j] - vyi); fz += vc * (b.vz[j] - vzi);
        }
      }
    }
  }
  const float inv_rho = 1.0f / f.rho[i];
  f.ax[i] = fx * inv_rho + grav.x; f.ay[i] = fy * inv_rho + grav.y; f.az[i] = fz * inv_rho + grav.z;
}

__global__ void integrate_kernel(Buf b, const Fields f, int n, float dt, float3 lo, float3 hi) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  constexpr float kDamp = 0.3f;
  float pos[3] = {b.x[i], b.y[i], b.z[i]};
  float vel[3] = {b.vx[i], b.vy[i], b.vz[i]};
  const float acc[3] = {f.ax[i], f.ay[i], f.az[i]};
  const float l[3] = {lo.x, lo.y, lo.z}, u[3] = {hi.x, hi.y, hi.z};
  for (int c = 0; c < 3; ++c) {
    vel[c] += acc[c] * dt;
    pos[c] += vel[c] * dt;
    if (pos[c] < l[c]) { pos[c] = l[c]; vel[c] *= -kDamp; }
    if (pos[c] > u[c]) { pos[c] = u[c]; vel[c] *= -kDamp; }
  }
  b.x[i] = pos[0]; b.y[i] = pos[1]; b.z[i] = pos[2];
  b.vx[i] = vel[0]; b.vy[i] = vel[1]; b.vz[i] = vel[2];
}

constexpr int kBlock = 128;
inline int blocks(int n) { return (n + kBlock - 1) / kBlock; }

}  // namespace

struct GridSolver::Impl {
  SimConfig cfg;
  GridParams grid;
  int n = 0;
  Buf cur{}, alt{};          // double buffer: cur is the live sorted state
  Fields f{};
  unsigned* keys = nullptr;
  int *idx = nullptr, *start = nullptr, *end = nullptr;
  cudaEvent_t ev[8] = {};

  static void alloc_buf(Buf& b, int n) {
    float** p[6] = {&b.x, &b.y, &b.z, &b.vx, &b.vy, &b.vz};
    for (auto q : p) CUDA_CHECK(cudaMalloc(q, sizeof(float) * n));
    CUDA_CHECK(cudaMalloc(&b.id, sizeof(int) * n));
  }
  static void free_buf(Buf& b) {
    for (float* q : {b.x, b.y, b.z, b.vx, b.vy, b.vz}) cudaFree(q);
    cudaFree(b.id);
    b = Buf{};
  }
  // Null-safe, idempotent: used by the destructor and by a failed constructor.
  void release() {
    free_buf(cur); free_buf(alt);
    for (float* q : {f.rho, f.p, f.ax, f.ay, f.az}) cudaFree(q);
    f = Fields{};
    cudaFree(keys); cudaFree(idx); cudaFree(start); cudaFree(end);
    keys = nullptr; idx = start = end = nullptr;
    for (auto& e : ev) { if (e) cudaEventDestroy(e); e = nullptr; }
  }
};

GridSolver::GridSolver(const SimConfig& cfg, const Particles& init) : impl_(new Impl) {
  try {
  // Particles outside the domain would be clamped into edge cells and silently
  // miss neighbours, so they are rejected up front.
  validate_inputs(cfg, init, /*require_inside_domain=*/true);
  Impl& s = *impl_;
  s.cfg = cfg;
  s.grid = make_grid(cfg);
  if (s.grid.num_cells() > (1LL << 26))  // 64M cells = 512 MB of start/end tables
    throw std::invalid_argument("hydro: grid has too many cells (domain too large for h)");
  s.n = static_cast<int>(init.size());
  const int n = s.n;
  Impl::alloc_buf(s.cur, n);
  Impl::alloc_buf(s.alt, n);
  for (float** q : {&s.f.rho, &s.f.p, &s.f.ax, &s.f.ay, &s.f.az}) CUDA_CHECK(cudaMalloc(q, sizeof(float) * n));
  CUDA_CHECK(cudaMalloc(&s.keys, sizeof(unsigned) * n));
  CUDA_CHECK(cudaMalloc(&s.idx, sizeof(int) * n));
  const size_t cells = static_cast<size_t>(s.grid.num_cells());
  CUDA_CHECK(cudaMalloc(&s.start, sizeof(int) * cells));
  CUDA_CHECK(cudaMalloc(&s.end, sizeof(int) * cells));

  const size_t bytes = sizeof(float) * n;
  CUDA_CHECK(cudaMemcpy(s.cur.x, init.x.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s.cur.y, init.y.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s.cur.z, init.z.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s.cur.vx, init.vx.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s.cur.vy, init.vy.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(s.cur.vz, init.vz.data(), bytes, cudaMemcpyHostToDevice));
  std::vector<int> ids(n);
  for (int i = 0; i < n; ++i) ids[i] = i;
  CUDA_CHECK(cudaMemcpy(s.cur.id, ids.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
  for (auto& e : s.ev) CUDA_CHECK(cudaEventCreate(&e));
  } catch (...) {  // no leak if validation or any allocation fails
    impl_->release();
    delete impl_;
    throw;
  }
}

GridSolver::~GridSolver() {
  impl_->release();
  delete impl_;
}

GridTimings GridSolver::compute_fields() {
  Impl& s = *impl_;
  const SimConfig& c = s.cfg;
  const int n = s.n;
  const KernelCoeffs k = make_kernel_coeffs(c.h);
  const float m = c.particle_mass();
  const size_t cells = static_cast<size_t>(s.grid.num_cells());

  CUDA_CHECK(cudaEventRecord(s.ev[0]));
  hash_kernel<<<blocks(n), kBlock>>>(s.cur, s.grid, n, s.keys, s.idx);
  CUDA_CHECK(cudaEventRecord(s.ev[1]));
  thrust::sort_by_key(thrust::device_pointer_cast(s.keys), thrust::device_pointer_cast(s.keys) + n,
                      thrust::device_pointer_cast(s.idx));
  CUDA_CHECK(cudaEventRecord(s.ev[2]));
  gather_kernel<<<blocks(n), kBlock>>>(s.cur, s.alt, s.idx, n);
  std::swap(s.cur, s.alt);  // alt now holds the stale pre-sort copy
  CUDA_CHECK(cudaEventRecord(s.ev[3]));
  CUDA_CHECK(cudaMemset(s.start, 0xFF, sizeof(int) * cells));  // -1 = empty cell
  CUDA_CHECK(cudaMemset(s.end, 0, sizeof(int) * cells));
  cell_range_kernel<<<blocks(n), kBlock>>>(s.keys, n, s.start, s.end);
  CUDA_CHECK(cudaEventRecord(s.ev[4]));
  density_kernel<<<blocks(n), kBlock>>>(s.cur, s.f, s.start, s.end, s.grid, n, k, m,
                                        c.rest_density, c.stiffness, c.gamma);
  CUDA_CHECK(cudaEventRecord(s.ev[5]));
  force_kernel<<<blocks(n), kBlock>>>(s.cur, s.f, s.start, s.end, s.grid, n, k, m, c.viscosity,
                                      make_float3(c.gravity[0], c.gravity[1], c.gravity[2]));
  CUDA_CHECK(cudaEventRecord(s.ev[6]));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(s.ev[6]));

  GridTimings t;
  CUDA_CHECK(cudaEventElapsedTime(&t.hash_ms, s.ev[0], s.ev[1]));
  CUDA_CHECK(cudaEventElapsedTime(&t.sort_ms, s.ev[1], s.ev[2]));
  CUDA_CHECK(cudaEventElapsedTime(&t.reorder_ms, s.ev[2], s.ev[3]));
  CUDA_CHECK(cudaEventElapsedTime(&t.cells_ms, s.ev[3], s.ev[4]));
  CUDA_CHECK(cudaEventElapsedTime(&t.density_ms, s.ev[4], s.ev[5]));
  CUDA_CHECK(cudaEventElapsedTime(&t.force_ms, s.ev[5], s.ev[6]));
  return t;
}

GridTimings GridSolver::step() {
  GridTimings t = compute_fields();
  Impl& s = *impl_;
  const SimConfig& c = s.cfg;
  CUDA_CHECK(cudaEventRecord(s.ev[6]));
  integrate_kernel<<<blocks(s.n), kBlock>>>(s.cur, s.f, s.n, c.dt,
      make_float3(c.domain_min[0], c.domain_min[1], c.domain_min[2]),
      make_float3(c.domain_max[0], c.domain_max[1], c.domain_max[2]));
  CUDA_CHECK(cudaEventRecord(s.ev[7]));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(s.ev[7]));
  CUDA_CHECK(cudaEventElapsedTime(&t.integrate_ms, s.ev[6], s.ev[7]));
  return t;
}

void GridSolver::download(Particles& out) const {
  const Impl& s = *impl_;
  const int n = s.n;
  out.resize(static_cast<size_t>(n));
  std::vector<int> id(n);
  CUDA_CHECK(cudaMemcpy(id.data(), s.cur.id, sizeof(int) * n, cudaMemcpyDeviceToHost));
  std::vector<float> tmp(n);
  auto scatter = [&](const float* dev, std::vector<float>& dst) {
    CUDA_CHECK(cudaMemcpy(tmp.data(), dev, sizeof(float) * n, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) dst[id[i]] = tmp[i];
  };
  scatter(s.cur.x, out.x); scatter(s.cur.y, out.y); scatter(s.cur.z, out.z);
  scatter(s.cur.vx, out.vx); scatter(s.cur.vy, out.vy); scatter(s.cur.vz, out.vz);
  scatter(s.f.rho, out.rho); scatter(s.f.p, out.p);
  scatter(s.f.ax, out.ax); scatter(s.f.ay, out.ay); scatter(s.f.az, out.az);
}

}  // namespace hydro::cuda
