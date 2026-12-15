#pragma once
// Tolerance helper for GPU-vs-reference tests.
//
// A pure relative error |a-b|/(|b|+eps) is unfair where the reference is ~0:
// interior particles have near-cancelling pressure/viscosity forces, so ax/az
// are ~0 and float rounding noise (~1e-8..1e-7 m/s^2 after summing ~50 terms of
// magnitude ~4e-2) divided by a 1e-3 floor looks like a 1e-4..1e-5 "relative"
// error that says nothing about correctness. We use the numpy.isclose form
//     |a - b| <= atol + rtol * |b|
// with rtol = 1e-3 (kept at the original per-element tolerance) plus a small
// absolute floor sized from the float noise estimate above (1e-4 m/s^2 is
// ~0.25% of a single neighbour term and >=1000x the expected noise).
// score() returns |a-b| / (atol + rtol*|b|); the test passes if every score < 1.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

struct Tol { float rtol, atol; };

inline float score(float a, float b, Tol t) { return std::fabs(a - b) / (t.atol + t.rtol * std::fabs(b)); }

// Returns worst score (INFINITY if any NaN, so fmax() can't hide it); prints the offending element so a failure is diagnosable.
inline float worst_score(const char* name, const std::vector<float>& got, const std::vector<float>& ref, Tol t) {
  float worst = 0; std::size_t wi = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const float s = score(got[i], ref[i], t);
    if (std::isnan(s)) { worst = INFINITY; wi = i; break; }  // NaN must fail, never be masked
    if (s > worst) { worst = s; wi = i; }
  }
  std::printf("  %-4s worst score %.3e at i=%zu (got %.9g ref %.9g; rtol %.0e atol %.0e)\n", name, worst, wi,
              ref.empty() ? 0.f : got[wi], ref.empty() ? 0.f : ref[wi], t.rtol, t.atol);
  return worst;
}

constexpr Tol kRhoTol{1e-3f, 1e-2f};  // rho ~ 1e3 kg/m^3: atol is ~1e-5 relative
constexpr Tol kAccTol{1e-3f, 1e-4f};  // m/s^2
