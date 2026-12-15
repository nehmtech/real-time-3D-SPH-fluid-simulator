#include <cmath>
#include <cstdio>
#include <stdexcept>
#include "hydro/config.h"
#include "hydro/particles.h"

int main() {
  hydro::SimConfig c;
  if (!c.valid()) { std::puts("default config invalid"); return 1; }
  if (!(c.particle_mass() > 0.0f)) { std::puts("bad mass"); return 1; }
  c.h = -1.0f;
  if (c.valid()) { std::puts("negative h accepted"); return 1; }

  // make_block: exact lattice counts, independent of float rounding.
  {
    const float lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    const hydro::Particles full = hydro::make_block(lo, hi, 0.25f, 1000);
    if (full.size() != 125 || !full.consistent()) { std::puts("make_block: expected 5^3 = 125"); return 1; }
    if (full.x[0] != 0.0f || full.x[1] != 0.25f || full.z[124] != 1.0f) { std::puts("make_block: bad positions"); return 1; }
    const float hi2[3] = {0.24f, 0.24f, 0.24f};  // 0.24/0.02 is 11.999999 in float: must still give 13 points
    const hydro::Particles fine = hydro::make_block(lo, hi2, 0.02f, 100000);
    if (fine.size() != 13u * 13u * 13u) { std::puts("make_block: float rounding changed the count"); return 1; }
  }
  // ... and must size every array even when max_count stops it early (regression:
  // an early return once left all arrays but x/y/z empty).
  {
    const float lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
    const hydro::Particles ps = hydro::make_block(lo, hi, 0.25f, 10);
    if (ps.size() != 10 || !ps.consistent()) { std::puts("make_block: max_count not honoured / arrays unsized"); return 1; }
    for (const auto* v : {&ps.y, &ps.z, &ps.vx, &ps.vy, &ps.vz, &ps.rho, &ps.p, &ps.ax, &ps.ay, &ps.az})
      if (v->size() != ps.size()) { std::puts("make_block left an array unsized"); return 1; }
    if (hydro::make_block(lo, hi, 0.0f, 10).size() != 0) { std::puts("make_block: zero spacing must give empty"); return 1; }
    if (hydro::make_block(lo, hi, -1.0f, 10).size() != 0) { std::puts("make_block: negative spacing must give empty"); return 1; }
    if (hydro::make_block(lo, hi, 0.25f, 0).size() != 0) { std::puts("make_block: max_count 0 must give empty"); return 1; }
    const float bad_hi[3] = {-1, 1, 1};
    if (hydro::make_block(lo, bad_hi, 0.25f, 10).size() != 0) { std::puts("make_block: hi<lo must give empty"); return 1; }
  }

  // validate_inputs: the checks the CUDA solvers rely on.
  {
    hydro::SimConfig cfg;  // domain [0,1]^3
    const float lo[3] = {0.1f, 0.1f, 0.1f}, hi[3] = {0.3f, 0.3f, 0.3f};
    hydro::Particles ok = hydro::make_block(lo, hi, 0.05f, 1000);
    auto throws = [&](const hydro::SimConfig& c, const hydro::Particles& p, bool inside) {
      try { hydro::validate_inputs(c, p, inside); } catch (const std::invalid_argument&) { return true; }
      return false;
    };
    if (throws(cfg, ok, true)) { std::puts("validate: rejected valid input"); return 1; }
    hydro::Particles empty;
    if (!throws(cfg, empty, false)) { std::puts("validate: accepted empty particles"); return 1; }
    hydro::Particles ragged = ok; ragged.vx.pop_back();
    if (!throws(cfg, ragged, false)) { std::puts("validate: accepted inconsistent arrays"); return 1; }
    hydro::Particles outside = ok; outside.x[0] = 5.0f;
    if (!throws(cfg, outside, true)) { std::puts("validate: accepted particle outside domain"); return 1; }
    if (throws(cfg, outside, false)) { std::puts("validate: domain check should be optional"); return 1; }
    hydro::Particles nan = ok; nan.y[0] = std::nanf("");
    if (!throws(cfg, nan, true)) { std::puts("validate: accepted NaN position"); return 1; }
    hydro::SimConfig badcfg = cfg; badcfg.h = 0.0f;
    if (!throws(badcfg, ok, false)) { std::puts("validate: accepted invalid config"); return 1; }
  }
  return 0;
}
