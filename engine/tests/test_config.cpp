#include <cstdio>
#include "hydro/config.h"
#include "hydro/particles.h"

int main() {
  hydro::SimConfig c;
  if (!c.valid()) { std::puts("default config invalid"); return 1; }
  if (!(c.particle_mass() > 0.0f)) { std::puts("bad mass"); return 1; }
  c.h = -1.0f;
  if (c.valid()) { std::puts("negative h accepted"); return 1; }

  // make_block must size every array even when max_count stops it early.
  const float lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
  const hydro::Particles ps = hydro::make_block(lo, hi, 0.25f, 10);
  if (ps.size() != 10) { std::puts("make_block ignored max_count"); return 1; }
  for (const auto* v : {&ps.y, &ps.z, &ps.vx, &ps.vy, &ps.vz, &ps.rho, &ps.p, &ps.ax, &ps.ay, &ps.az})
    if (v->size() != ps.size()) { std::puts("make_block left an array unsized"); return 1; }
  return 0;
}
