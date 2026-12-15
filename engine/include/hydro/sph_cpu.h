#pragma once
#include "hydro/config.h"
#include "hydro/particles.h"

namespace hydro::cpu {

// Naive O(n^2) reference implementations. Correctness baseline for the CUDA
// kernels; deliberately simple.
void compute_density_pressure(const SimConfig& cfg, Particles& ps);
// Needs rho/p filled in. Writes ax/ay/az (pressure + viscosity + gravity).
void compute_forces(const SimConfig& cfg, Particles& ps);
// Symplectic Euler (v += a dt; x += v dt) plus reflective box boundary.
void integrate(const SimConfig& cfg, Particles& ps);
void step(const SimConfig& cfg, Particles& ps);

}  // namespace hydro::cpu
