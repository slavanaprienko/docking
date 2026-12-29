// Sundog. Paired aromatic and carbonyl planes and atom positions in their
// frames.
#include "../../docking/tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
namespace {
using namespace rill;
using Mat = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int channels = 16, atoms = 10, shell = 6;
constexpr int planes = 9 * channels, per = atoms * shell;
constexpr int width = planes + 4 * per;
constexpr int type[] = {0, 1, 2, 3, 3, 4, 5, 4, 6, 7, 8, 2, 8, 8, 9, 3, 8};
static_assert(sizeof(type) / sizeof(int) == Count);

Vec point(const double *p) {
  require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
          "Invalid point");
  return {p[0], p[1], p[2]};
}
int role(double t) {
  require(t >= 0 && t < Count && t == std::floor(t), "Unknown chemical type");
  return type[int(t)];
}
double bell(double x) { return std::exp(-.5 * x * x); }
double radial(double x, double mu, double sigma) {
  return bell((x - mu) / sigma);
}
struct Frame {
  int k;
  Vec center, normal, dipole;
};
using Frames = vector<Frame>;

void validate(const Graph &planeset, int n) {
  for (const auto &r : planeset) {
    require(r.size() >= 4 && r.size() <= 18 && r[0] >= 0 && r[0] <= 2 &&
                (r[0] != 2 || r.size() <= 5),
            "Invalid plane");
    for (int j = 1; j < int(r.size()); j++) {
      require(r[j] >= 0 && r[j] < n, "No such atom");
      for (int h = 1; h < j; h++)
        require(r[j] != r[h], "Repeated atom in plane");
    }
  }
}

Frames placed(const Graph &planeset, const Points &xyz) {
  Frames result;
  for (const auto &r : planeset) {
    Frame a{r[0], {}, {}, {}};
    if (a.k == 2) {
      Vec c = xyz[r[1]], b = xyz[r[2]], u = xyz[r[3]];
      a.center = (c + b) * .5;
      // Swapping the substituents can only change the sign of this normal.
      a.normal = (b - c).cross(u - (r.size() == 5 ? xyz[r[4]] : c));
      a.dipole = (b - c).unit();
    } else {
      for (size_t i = 1; i < r.size(); i++)
        a.center += xyz[r[i]];
      a.center = a.center * (1. / (r.size() - 1));
      // Sum the projections on the normal of every triangle through the center.
      // The dominant direction is independent of the order around the ring.
      Vec dirs[3] = {};
      double best = 0;
      for (size_t i = 1; i < r.size(); i++)
        for (size_t j = 1; j < i; j++) {
          auto cross = (xyz[r[i]] - a.center).cross(xyz[r[j]] - a.center);
          dirs[0] += cross * cross.x;
          dirs[1] += cross * cross.y;
          dirs[2] += cross * cross.z;
          if (cross.norm2() > best) {
            best = cross.norm2();
            a.normal = cross;
          }
        }
      if (best > .01)
        for (int i = 0; i < 5; i++) {
          auto v = a.normal;
          a.normal = (dirs[0] * v.x + dirs[1] * v.y + dirs[2] * v.z).unit();
        }
    }
    if (a.normal.norm2() < .01)
      continue;
    a.normal = a.normal.unit();
    result.push_back(a);
  }
  return result;
}

void compare(double *x, const Frame &a, const Frame &b) {
  Vec v = b.center - a.center;
  if (v.norm2() >= sq(8.))
    return;
  double r = std::max(.01, v.norm());
  Vec d = v * (1. / r);
  double parallel = sq(a.normal.dot(b.normal));
  double h = std::abs(a.normal.dot(v)), k = std::abs(b.normal.dot(v));
  double off = std::sqrt(positive(sq(r) - sq(h)));
  double other = std::sqrt(positive(sq(r) - sq(k)));
  auto add = [&](double z, double distance) {
    return radial(z, 3.55, .53) * radial(distance, 1.5, 1.2);
  };
  auto edge = [&](double z, double ht) {
    return (1. - parallel) * radial(z, 4.93, .77) * bell(ht / 1.65);
  };
  auto f = x + channels * (3 * a.k + b.k);
  double narrow = radial(r, 3.65, .60);
  double medium = radial(r, 5.00, .75);
  double broad = radial(r, 6.28, .82);
  double strength = narrow + medium;
  f[0] += narrow;
  f[1] += medium;
  f[2] += broad;
  f[3] += narrow * parallel;
  f[4] += medium * parallel;
  f[5] += .5 * parallel * (add(h, off) + add(k, other));
  f[6] += edge(h, k);
  f[7] += edge(k, h);
  f[8] += strength * sq(h / r);
  f[9] += strength * sq(k / r);
  f[10] += strength * sq(sq(h / r) - sq(k / r));
  f[11] +=
      strength * parallel * (radial(off, 2.5, 1.) + radial(other, 2.5, 1.));
  if (a.k == 2 && b.k == 2) {
    double axial = a.dipole.dot(d) * b.dipole.dot(d);
    f[12] += strength * a.dipole.dot(b.dipole);
    f[13] += strength * axial;
    f[14] += narrow * (a.dipole.dot(b.dipole) - 3. * axial);
    f[15] += strength * (a.dipole.dot(d) - b.dipole.dot(d));
  } else if (a.k == 2 || b.k == 2) {
    Vec axis = a.k == 2 ? a.dipole : b.dipole;
    double signedness = (a.k == 2 ? 1. : -1.) * axis.dot(d);
    f[12] += strength * signedness;
    f[13] += strength * sq(signedness);
    f[14] += strength * sq(axis.dot(a.k == 2 ? b.normal : a.normal));
    f[15] += narrow * signedness;
  } else {
    f[12] += strength * sq(parallel);
    f[13] += strength * sq(h * k / (r * r));
    f[14] += strength * bell(off / .8) * parallel;
    f[15] += strength * bell(other / .8) * parallel;
  }
}

void around(double *x, const Frame &p, const Points &q, const Ids &kind) {
  const bool carbonyl = p.k == 2;
  x += carbonyl ? per : 0;
  for (int j = 0; j < int(q.size()); j++) {
    Vec v = q[j] - p.center;
    if (v.norm2() >= sq(6.8))
      continue;
    auto f = x + kind[j] * shell;
    double r = std::max(.01, v.norm());
    double h = std::abs(v.dot(p.normal));
    double off = std::sqrt(positive(sq(r) - sq(h)));
    double near = radial(r, 3.6, .61), rim = radial(r, 4.9, .72);
    f[0] += near;
    f[1] += rim;
    f[2] += near * sq(h / r);
    f[3] += rim * sq(h / r);
    if (carbonyl) {
      double mu = v.dot(p.dipole) / r;
      f[4] += near * mu;
      f[5] += near * sq(mu);
    } else {
      f[4] += radial(h, 3.49, .48) * bell(off / 1.32);
      f[5] += radial(off, 4.72, .66) * bell(h / 1.31);
    }
  }
}

py::array_t<float> measure(const Mat &protein, const Mat &ligand,
                           const Graph &a, const Graph &b, const Mat &poses) {
  require(protein.ndim() == 2 && protein.shape(1) == 8 &&
              protein.shape(0) > 0 && ligand.ndim() == 2 &&
              ligand.shape(1) == 4 && ligand.shape(0) > 0 &&
              poses.ndim() == 3 && poses.shape(1) == ligand.shape(0) &&
              poses.shape(2) == 3,
          "Expected receptor, query and candidate geometries");
  const auto nr = protein.shape(0), nl = ligand.shape(0), n = poses.shape(0);
  validate(a, int(nr));
  validate(b, int(nl));
  Points receptor(nr), molecule(nl);
  Ids pro(nr), lig(nl);
  for (int i = 0; i < nr; i++) {
    auto row = protein.data() + 8 * i;
    receptor[i] = point(row);
    pro[i] = role(row[3]);
  }
  for (int i = 0; i < nl; i++)
    lig[i] = role(ligand.data()[i * 4 + 3]);
  auto groups = placed(a, receptor);
  py::array_t<float> out({n, py::ssize_t(width)});
  auto data = out.mutable_data();
  auto xyz = poses.data();
  {
    py::gil_scoped_release unlock;
    for (py::ssize_t i = 0; i < n; i++) {
      for (int j = 0; j < nl; j++)
        molecule[j] = point(xyz + 3 * (i * nl + j));
      auto rings = placed(b, molecule);
      double x[width] = {};
      for (const auto &p : rings) {
        around(x + planes, p, receptor, pro);
        for (const auto &s : groups)
          compare(x, p, s);
      }
      for (const auto &p : groups)
        around(x + planes + 2 * per, p, molecule, lig);
      std::copy(x, x + width, data + i * width);
    }
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_sundog, m) { m.def("measure", &measure); }
