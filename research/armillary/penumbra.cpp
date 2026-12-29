// Penumbra. Integrate pocket surface patches that a query shields from solvent.
// Receptor geometry and its accessible rays are computed once for all poses.
#include "../../docking/tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
using namespace rill;
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int rays = 28, bands = 10, faces = 14, groups = 8, extra = 24;
constexpr int pairs = bands * faces + extra,
              width = pairs + groups * groups * 4;
constexpr double probe = 1.40;
constexpr int roles[] = {0, 1, 2, 2, 3, 4, 5, 4, 6, 7, 0, 2, 0, 0, 5, 3, 4};
static_assert(sizeof(roles) / sizeof(int) == Count);
Vec pos(const double *p) { return {p[0], p[1], p[2]}; }
int type(double k) {
  require(k >= 0 && k < Count && k == std::floor(k), "Unknown type");
  return int(k);
}
double step(double x) {
  x = clip(x, 0., 1.);
  return x * x * (3. - 2. * x);
}
double bell(double x) { return std::exp(-.5 * x * x); }
double angular(double x) { return step((x + .12) / .96); }

struct Site {
  Vec p, axis;
  double radius, q;
  int kind;
  bool don, acc, oil, main, het;
  explicit Site(int k, Vec point)
      : p(point), axis{}, radius(info[k].radius), q(info[k].q), kind(k),
        don(info[k].donor), acc(info[k].acceptor), oil(info[k].nonpolar),
        main(false), het(false) {}
  bool pol() const { return don || acc; }
};
struct Patch {
  Vec normal, point;
  double area, align;
  bool wet;
};
struct Wall {
  Site atom;
  vector<Patch> exposed;
  double depth;
};
struct Frame {
  Vec e{}, f{}, g{};
  void add(Vec x) {
    if (e.norm2() < .1) {
      if (x.norm2() > .01)
        e = x.unit();
      return;
    }
    Vec u = x - e * e.dot(x);
    if (f.norm2() < .1 && u.norm2() > .001) {
      f = u.unit();
      g = e.cross(f);
    }
  }
  Vec rotate(Vec d) const { return e * d.x + f * d.y + g * d.z; }
};

vector<Wall> prepare(const Input &data, const Input &box) {
  vector<Site> atoms;
  Vec center = pos(box.data()), extent = pos(box.data() + 3) * .5;
  for (int i = 0; i < data.shape(0); ++i) {
    auto r = data.data() + 8 * i;
    Site t(type(r[3]), pos(r));
    t.main = r[5] != 0;
    t.het = r[7] != 0;
    atoms.push_back(t);
  }
  vector<Vec> sphere;
  for (int i = 0; i < rays; ++i) {
    double z = (2. * i + 1.) / rays - 1., h = std::sqrt(1. - z * z),
           phi = i * pi * (3. - std::sqrt(5.));
    sphere.push_back({h * std::cos(phi), h * std::sin(phi), z});
  }
  vector<Wall> wall;
  for (int i = 0; i < int(atoms.size()); ++i) {
    Site a = atoms[i];
    Vec x = a.p - center;
    if (std::abs(x.x) > extent.x + 7.5 || std::abs(x.y) > extent.y + 7.5 ||
        std::abs(x.z) > extent.z + 7.5)
      continue;
    vector<std::pair<double, int>> near;
    Vec outward{};
    double depth = 0.;
    for (int j = 0; j < int(atoms.size()); ++j)
      if (i != j) {
        Vec d = atoms[j].p - a.p;
        double d2 = d.norm2();
        if (d2 >= sq(8.))
          continue;
        if (d2 < sq(1.92) && d2 > .5 && a.kind != M && atoms[j].kind != M)
          outward -= d.unit();
        depth += step((7.2 - std::sqrt(d2)) / 3.);
        near.emplace_back(d2, j);
      }
    std::sort(near.begin(), near.end());
    Frame frame;
    for (auto j : near) {
      frame.add(atoms[j.second].p - a.p);
      if (frame.g.norm2() > .8)
        break;
    }
    if (frame.g.norm2() < .8) {
      for (const auto &b : atoms)
        frame.add(b.p - a.p);
      if (frame.g.norm2() < .8)
        continue;
    }
    a.axis = outward.unit();
    Wall target{a, {}, 1. - std::exp(-.022 * depth)};
    for (auto ray : sphere) {
      Vec u = frame.rotate(ray);
      for (int wet = 0; wet < 2; ++wet) {
        double r = wet ? probe : 0., radius = a.radius + r;
        Vec mark = a.p + u * radius;
        double access = 1.;
        for (auto j : near) {
          if (j.first > sq(radius + r + 2.22))
            break;
          const auto &b = atoms[j.second];
          double d2 = (mark - b.p).norm2();
          if (d2 > sq(b.radius + r + .18))
            continue;
          access = std::min(access,
                            step((std::sqrt(d2) - b.radius - r + .18) / .36));
          if (access <= 0.)
            break;
        }
        if (access <= 0.)
          continue;
        double align = a.axis.norm2() > .25 ? angular(u.dot(a.axis)) : .75;
        if (a.kind == OH || a.kind == NHx)
          align = bell((u.dot(a.axis) - .50) / .43);
        target.exposed.push_back({u, mark,
                                  access * 4. * pi * radius * radius / rays,
                                  align, wet != 0});
      }
    }
    if (!target.exposed.empty())
      wall.push_back(std::move(target));
  }
  return wall;
}

struct Pair {
  const Site &a;
  const Site &b;
  bool donor, acceptor, hb;
  Pair(const Site &rec, const Site &lig)
      : a(rec), b(lig), donor(b.don && a.acc),
        acceptor(b.acc && (a.don || a.kind == M)), hb(donor || acceptor) {}
  void deposit(double *result, int band, double w) const {
    if (w <= 0.)
      return;
    auto p = result + band * faces;
    p[0] += w;
    p[1] += w * (a.oil && b.oil);
    p[2] += w * a.oil;
    p[3] += w * b.oil;
    p[4] += w * (a.kind == Ar && b.kind == Ar);
    p[5] += w * donor;
    p[6] += w * acceptor;
    p[7] += w * (a.pol() && !hb);
    p[8] += w * (a.pol() && b.pol() && !hb);
    p[9] -= w * (a.q * b.q);
    p[10] += w * (a.kind == M);
    p[11] += w * a.main;
    p[12] += w * a.het;
    p[13] += w * (a.oil && b.pol());
  }
  void joint(double *result, int band, double w) const {
    result[pairs + (roles[a.kind] * groups + roles[b.kind]) * 4 + band] += w;
  }
};

void measure_one(const vector<Wall> &wall, vector<Site> &ligand,
                 const Graph &edges, const double *coords, float *dest) {
  Points points;
  for (int j = 0; j < int(ligand.size()); ++j) {
    ligand[j].p = pos(coords + 3 * j);
    points.push_back(ligand[j].p);
  }
  for (int j = 0; j < int(ligand.size()); ++j)
    ligand[j].axis = outward(points, j, edges[j]);
  double sum[width] = {};
  auto patch = sum + bands * faces;
  Ids close;
  for (const auto &section : wall) {
    const Site &a = section.atom;
    close.clear();
    for (int j = 0; j < int(ligand.size()); ++j) {
      if ((ligand[j].p - a.p).norm2() < sq(7.65))
        close.push_back(j);
    }
    if (close.empty())
      continue;
    double dry = 0, water = 0, cover = 0, crush = 0, match = 0, polarArea = 0,
           inter = 0, bridges = 0;
    Vec normal{}, aligned{};
    for (const auto &ray : section.exposed) {
      int index = -1;
      double r = ray.wet ? probe : 0.;
      double gap = ray.wet ? 1.25 : 2.45;
      for (int j : close) {
        const auto &b = ligand[j];
        double d = (b.p - ray.point).norm2();
        if (d >= sq(b.radius + r + gap))
          continue;
        gap = std::sqrt(d) - b.radius - r;
        index = j;
      }
      if (ray.wet)
        water += ray.area;
      else
        dry += ray.area;
      if (index < 0)
        continue;
      const auto &b = ligand[index];
      Pair link(a, b);
      Vec u = (b.p - ray.point).unit();
      double face = positive(u.dot(ray.normal));
      double l = b.axis.norm2() > .2 ? angular(-b.axis.dot(u)) : .75;
      if (b.kind == OH || b.kind == NHx)
        l = bell((-b.axis.dot(u) - .52) / .46);
      if (ray.wet) {
        double w = ray.area * step((.26 - gap) / .52);
        double blocked = w * step((-.12 - gap) / .88);
        link.deposit(sum, 5, blocked);
        link.deposit(sum, 6, w - blocked);
        link.deposit(sum, 7, ray.area * bell(gap / .4));
        link.joint(sum, 2, w);
        cover += w;
        normal += ray.normal * w;
        if (a.pol() && b.pol()) {
          double angle = bell((u.dot(ray.normal) - 1. / 3.) / .32);
          double ideal = bell(((b.p - ray.point).norm() - 2.87) / .36);
          double bridge = ray.area * step((gap + .52) / .45) * angle * ideal *
                          std::sqrt(ray.align * l);
          bridges += bridge;
          link.deposit(sum, 8, bridge);
        }
      } else {
        link.deposit(sum, 0, ray.area * bell((gap - .1) / .5) * face);
        double delta = gap;
        if (link.hb)
          delta += a.radius + b.radius - (a.kind == M ? 2.23 : 2.88);
        double w = ray.area * bell((delta - .12) / .44);
        double press = ray.area * sq(positive(-delta - .15));
        double near = ray.area * bell((delta - .83) / .63);
        double v = w * face * std::sqrt(l * ray.align);
        link.deposit(sum, 1, w);
        link.deposit(sum, 2, press);
        link.deposit(sum, 3, near);
        link.deposit(sum, 4, v);
        link.deposit(sum, 9, w * section.depth);
        link.joint(sum, 0, w);
        link.joint(sum, 1, near);
        link.joint(sum, 3, v);
        inter += w;
        crush += press;
        aligned += ray.normal * w;
        if (link.hb) {
          match += v;
          polarArea += w;
        }
      }
    }
    double seal = cover / (water + 2.);
    double bad = a.pol() ? cover * std::exp(-.65 * match) : 0.;
    double pressure = crush / (dry + 1.);
    double openness = 1. - section.depth;
    double satisfied = 1. - std::exp(-.7 * match);
    const double v[] = {cover,
                        seal,
                        cover * seal,
                        cover * (water - cover) / (2. + water),
                        normal.norm(),
                        inter,
                        crush,
                        inter * inter / (dry + 2.),
                        aligned.norm(),
                        section.depth * cover,
                        section.depth * inter,
                        pressure,
                        bad,
                        bad * section.depth,
                        polarArea,
                        satisfied,
                        seal * satisfied,
                        match,
                        openness * match,
                        inter / (dry + 1.),
                        bridges};
    static_assert(sizeof(v) / sizeof(double) == extra - 3);
    for (int j = 0; j < extra - 3; ++j)
      patch[j] += v[j];
    patch[21] = std::max(patch[21], pressure);
    patch[22] = std::max(patch[22], bad);
    patch[23] = std::max(patch[23], bridges);
  }
  std::copy(sum, sum + width, dest);
}

py::array_t<float> measure(Input protein, Input box, Input types,
                           const Graph &edges, Input xyz) {
  require(protein.ndim() == 2 && protein.shape(1) == 8 &&
              protein.shape(0) > 0 && box.ndim() == 2 && box.shape(0) == 2 &&
              box.shape(1) == 3 && types.ndim() == 2 && types.shape(1) == 5 &&
              types.shape(0) >= 3 && types.shape(0) <= 160 && xyz.ndim() == 3 &&
              xyz.shape(1) == types.shape(0) && xyz.shape(0) > 0 &&
              xyz.shape(0) <= 4096 && xyz.shape(2) == 3 &&
              edges.size() == size_t(types.shape(0)),
          "Bad surface table");
  for (auto p : {&protein, &box, &types, &xyz})
    require(std::all_of(p->data(), p->data() + p->size(),
                        [](double x) { return std::isfinite(x); }),
            "Nonfinite input");
  const int n = int(types.shape(0)), m = int(xyz.shape(0));
  vector<Site> ligand;
  for (int i = 0; i < n; ++i) {
    for (int j : edges[i])
      require(j >= 0 && j < n && j != i, "Invalid covalent neighbor");
    auto row = types.data() + 5 * i;
    Site a(type(row[0]), {});
    a.q = row[4];
    a.don = row[2] != 0;
    a.acc = row[3] != 0;
    ligand.push_back(a);
  }
  auto wall = prepare(protein, box);
  py::array_t<float> v({m, width});
  for (int i = 0; i < m; ++i)
    measure_one(wall, ligand, edges, xyz.data() + i * n * 3,
                v.mutable_data() + i * width);
  return v;
}
} // namespace
PYBIND11_MODULE(_penumbra, m) { m.def("measure", &measure); }
