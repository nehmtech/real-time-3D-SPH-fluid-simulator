#include <cstdio>
#include "hydro/config.h"

int main() {
  hydro::SimConfig c;
  if (!c.valid()) { std::puts("default config invalid"); return 1; }
  if (!(c.particle_mass() > 0.0f)) { std::puts("bad mass"); return 1; }
  c.h = -1.0f;
  if (c.valid()) { std::puts("negative h accepted"); return 1; }
  return 0;
}
