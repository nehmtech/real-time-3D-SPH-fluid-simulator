// Naive O(n^2) SPH kernels. One thread per particle, SoA buffers so that
// reads of x[j] across a warp are coalesced (all threads read the same j in
// lock-step, so these are actually broadcasts; tiling in shared memory is an
// Milestone 8 optimisation candidate).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "hydro/sph_cuda.h"
#include "hydro/sph_kernels.h"

#define CUDA_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t e_ = (call);                                                      \
    if (e_ != cudaSuccess) {                                                      \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::abort();                                                               \
    }                                                                             \
  } while (0)

namespace hydro::cuda {
namespace {

struct DevSoA {
  float *x, *y, *z, *vx, *vy, *vz, *rho, *p, *ax, *ay, *az;
};

__global__ void density_kernel(DevSoA d, int n, KernelCoeffs k, float m, float rho0, float B, float gamma) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float xi = d.x[i], yi = d.y[i], zi = d.z[i];
  float rho = 0.0f;
  for (int j = 0; j < n; ++j) {
    const float dx = xi - d.x[j], dy = yi - d.y[j], dz = zi - d.z[j];
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < k.h2) rho += m * w_poly6(k, r2);
  }
  d.rho[i] = rho;
  d.p[i] = tait_pressure(rho, rho0, B, gamma);
}

__global__ void force_kernel(DevSoA d, int n, KernelCoeffs k, float m, float mu, float3 g) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float xi = d.x[i], yi = d.y[i], zi = d.z[i];
  const float vxi = d.vx[i], vyi = d.vy[i], vzi = d.vz[i], pi_ = d.p[i];
  float fx = 0, fy = 0, fz = 0;
  for (int j = 0; j < n; ++j) {
    if (j == i) continue;
    const float dx = xi - d.x[j], dy = yi - d.y[j], dz = zi - d.z[j];
    const float r2 = dx * dx + dy * dy + dz * dz;
    if (r2 >= k.h2 || r2 < 1e-12f) continue;
    const float r = sqrtf(r2);
    const float inv_rho_j = 1.0f / d.rho[j];
    const float pc = -m * (pi_ + d.p[j]) * 0.5f * inv_rho_j * spiky_scale(k, r) / r;
    fx += pc * dx; fy += pc * dy; fz += pc * dz;
    const float vc = mu * m * inv_rho_j * visc_laplacian(k, r);
    fx += vc * (d.vx[j] - vxi); fy += vc * (d.vy[j] - vyi); fz += vc * (d.vz[j] - vzi);
  }
  const float inv_rho = 1.0f / d.rho[i];
  d.ax[i] = fx * inv_rho + g.x; d.ay[i] = fy * inv_rho + g.y; d.az[i] = fz * inv_rho + g.z;
}

__global__ void integrate_kernel(DevSoA d, int n, float dt, float3 lo, float3 hi) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  constexpr float kDamp = 0.3f;
  float pos[3] = {d.x[i], d.y[i], d.z[i]};
  float vel[3] = {d.vx[i], d.vy[i], d.vz[i]};
  const float acc[3] = {d.ax[i], d.ay[i], d.az[i]};
  const float l[3] = {lo.x, lo.y, lo.z}, u[3] = {hi.x, hi.y, hi.z};
  for (int c = 0; c < 3; ++c) {
    vel[c] += acc[c] * dt;
    pos[c] += vel[c] * dt;
    if (pos[c] < l[c]) { pos[c] = l[c]; vel[c] *= -kDamp; }
    if (pos[c] > u[c]) { pos[c] = u[c]; vel[c] *= -kDamp; }
  }
  d.x[i] = pos[0]; d.y[i] = pos[1]; d.z[i] = pos[2];
  d.vx[i] = vel[0]; d.vy[i] = vel[1]; d.vz[i] = vel[2];
}

}  // namespace

struct NaiveSolver::Impl {
  SimConfig cfg;
  int n = 0;
  DevSoA d{};
  cudaEvent_t e0, e1, e2, e3;
  float** ptrs() { return reinterpret_cast<float**>(&d); }
  static constexpr int kNum = 11;
};

NaiveSolver::NaiveSolver(const SimConfig& cfg, const Particles& init) : impl_(new Impl) {
  impl_->cfg = cfg;
  impl_->n = static_cast<int>(init.size());
  const size_t bytes = sizeof(float) * init.size();
  float** p = impl_->ptrs();
  for (int i = 0; i < Impl::kNum; ++i) CUDA_CHECK(cudaMalloc(&p[i], bytes));
  const std::vector<float>* src[Impl::kNum] = {&init.x, &init.y, &init.z, &init.vx, &init.vy, &init.vz,
                                               &init.rho, &init.p, &init.ax, &init.ay, &init.az};
  for (int i = 0; i < Impl::kNum; ++i) CUDA_CHECK(cudaMemcpy(p[i], src[i]->data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaEventCreate(&impl_->e0)); CUDA_CHECK(cudaEventCreate(&impl_->e1));
  CUDA_CHECK(cudaEventCreate(&impl_->e2)); CUDA_CHECK(cudaEventCreate(&impl_->e3));
}

NaiveSolver::~NaiveSolver() {
  float** p = impl_->ptrs();
  for (int i = 0; i < Impl::kNum; ++i) cudaFree(p[i]);
  cudaEventDestroy(impl_->e0); cudaEventDestroy(impl_->e1);
  cudaEventDestroy(impl_->e2); cudaEventDestroy(impl_->e3);
  delete impl_;
}

KernelTimings NaiveSolver::compute_fields() {
  const SimConfig& c = impl_->cfg;
  const int n = impl_->n, block = 128, grid = (n + block - 1) / block;
  const KernelCoeffs k = make_kernel_coeffs(c.h);
  const float m = c.particle_mass();
  CUDA_CHECK(cudaEventRecord(impl_->e0));
  density_kernel<<<grid, block>>>(impl_->d, n, k, m, c.rest_density, c.stiffness, c.gamma);
  CUDA_CHECK(cudaEventRecord(impl_->e1));
  force_kernel<<<grid, block>>>(impl_->d, n, k, m, c.viscosity, make_float3(c.gravity[0], c.gravity[1], c.gravity[2]));
  CUDA_CHECK(cudaEventRecord(impl_->e2));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(impl_->e2));
  KernelTimings t;
  CUDA_CHECK(cudaEventElapsedTime(&t.density_ms, impl_->e0, impl_->e1));
  CUDA_CHECK(cudaEventElapsedTime(&t.force_ms, impl_->e1, impl_->e2));
  return t;
}

KernelTimings NaiveSolver::step() {
  KernelTimings t = compute_fields();
  const SimConfig& c = impl_->cfg;
  const int n = impl_->n, block = 128, grid = (n + block - 1) / block;
  CUDA_CHECK(cudaEventRecord(impl_->e2));
  integrate_kernel<<<grid, block>>>(impl_->d, n, c.dt,
      make_float3(c.domain_min[0], c.domain_min[1], c.domain_min[2]),
      make_float3(c.domain_max[0], c.domain_max[1], c.domain_max[2]));
  CUDA_CHECK(cudaEventRecord(impl_->e3));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(impl_->e3));
  CUDA_CHECK(cudaEventElapsedTime(&t.integrate_ms, impl_->e2, impl_->e3));
  return t;
}

void NaiveSolver::download(Particles& out) const {
  out.resize(static_cast<size_t>(impl_->n));
  const size_t bytes = sizeof(float) * impl_->n;
  float** p = impl_->ptrs();
  std::vector<float>* dst[Impl::kNum] = {&out.x, &out.y, &out.z, &out.vx, &out.vy, &out.vz,
                                         &out.rho, &out.p, &out.ax, &out.ay, &out.az};
  for (int i = 0; i < Impl::kNum; ++i) CUDA_CHECK(cudaMemcpy(dst[i]->data(), p[i], bytes, cudaMemcpyDeviceToHost));
}

}  // namespace hydro::cuda
