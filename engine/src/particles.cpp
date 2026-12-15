#include "hydro/particles.h"

namespace hydro {

void Particles::resize(std::size_t n) {
  for (auto* v : {&x, &y, &z, &vx, &vy, &vz, &rho, &p, &ax, &ay, &az}) v->assign(n, 0.0f);
}

Particles make_block(const float lo[3], const float hi[3], float spacing, std::size_t max_count) {
  Particles ps;
  for (float zz = lo[2]; zz <= hi[2]; zz += spacing)
    for (float yy = lo[1]; yy <= hi[1]; yy += spacing)
      for (float xx = lo[0]; xx <= hi[0]; xx += spacing) {
        if (ps.size() >= max_count) return ps;
        ps.x.push_back(xx); ps.y.push_back(yy); ps.z.push_back(zz);
      }
  const std::size_t n = ps.size();
  for (auto* v : {&ps.vx, &ps.vy, &ps.vz, &ps.rho, &ps.p, &ps.ax, &ps.ay, &ps.az}) v->assign(n, 0.0f);
  return ps;
}

}  // namespace hydro
