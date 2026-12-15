#pragma once
// Smoothing kernels, shared by the CPU reference and CUDA kernels so both
// evaluate exactly the same formulas. HYDRO_HD marks them host+device.
#include <cmath>
#ifdef __CUDACC__
#define HYDRO_HD __host__ __device__ __forceinline__
#else
#define HYDRO_HD inline
#endif

namespace hydro {

constexpr float kPi = 3.14159265358979323846f;

struct KernelCoeffs {
  float h, h2, poly6, spiky_grad, visc_lap;
};

HYDRO_HD KernelCoeffs make_kernel_coeffs(float h) {
  KernelCoeffs k;
  k.h = h;
  k.h2 = h * h;
  k.poly6 = 315.0f / (64.0f * kPi * std::pow(h, 9.0f));
  k.spiky_grad = -45.0f / (kPi * std::pow(h, 6.0f));  // times (h-r)^2 * r_hat
  k.visc_lap = 45.0f / (kPi * std::pow(h, 6.0f));     // times (h-r)
  return k;
}

// Poly6 W(r) given r^2 (r2 < h^2). Used for density.
HYDRO_HD float w_poly6(const KernelCoeffs& k, float r2) {
  const float d = k.h2 - r2;
  return k.poly6 * d * d * d;
}
// Spiky gradient magnitude factor: grad W = spiky_scale(r) * (r_vec / r).
HYDRO_HD float spiky_scale(const KernelCoeffs& k, float r) {
  const float d = k.h - r;
  return k.spiky_grad * d * d;
}
// Viscosity kernel Laplacian.
HYDRO_HD float visc_laplacian(const KernelCoeffs& k, float r) { return k.visc_lap * (k.h - r); }

// Tait equation of state: p = B * ((rho/rho0)^gamma - 1), clamped >= 0 to
// avoid tensile instability at free surfaces.
HYDRO_HD float tait_pressure(float rho, float rho0, float B, float gamma) {
  const float p = B * (std::pow(rho / rho0, gamma) - 1.0f);
  return p > 0.0f ? p : 0.0f;
}

}  // namespace hydro
