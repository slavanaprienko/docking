// Oriel. The protein describes one untyped position at a time.
// No query atoms, query graph, pose rank, starting box or list of labels.
#include "../../docking/tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using namespace rill;
using Mat = py::array_t<double, py::array::c_style | py::array::forcecast>;
static constexpr int kinds = 15, per = 10, width = kinds * per + 10;
static constexpr double cutoff = 7.5;
static constexpr int lookup[] = {0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 2, 9, 9, 10, 4, 9};
static_assert(sizeof(lookup) / sizeof(int) == Count);

Vec position(const double *p) {
  require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
          "Invalid receptor frame");
  return {p[0], p[1], p[2]};
}

struct Site {
  Vec xyz, axis;
  int type, group;
};
vector<Site> sites(const Mat &protein) {
  vector<Site> a;
  for (int i = 0; i < protein.shape(0); i++) {
    auto r = protein.data() + 8 * i;
    require(r[3] >= 0 && r[3] < Count && r[3] == std::floor(r[3]) &&
                (r[5] == 0 || r[5] == 1),
            "Unrecognized receptor site");
    int t = int(r[3]), g = lookup[t];
    if (r[5]) {
      if (t == C)
        g = 11;
      else if (t == Cp)
        g = 12;
      else if (t == N || t == NH)
        g = 13;
      else if (t == O || t == Om)
        g = 14;
    }
    a.push_back({position(r), {}, t, g});
  }
  std::sort(a.begin(), a.end(), [](const Site &s, const Site &t) {
    return s.xyz.x < t.xyz.x;
  });
  for (auto &atom : a) {
    if (atom.type == M)
      continue;
    auto j = std::lower_bound(a.begin(), a.end(), atom.xyz.x - 2.1,
                              [](const Site &v, double x) { return v.xyz.x < x; });
    for (; j != a.end() && j->xyz.x <= atom.xyz.x + 2.1; ++j) {
      if (j->type == M)
        continue;
      Vec delta = atom.xyz - j->xyz;
      double limit = atom.type == S || j->type == S ? 2.1 : 1.85;
      if (delta.norm2() > .6 && delta.norm2() < sq(limit))
        atom.axis += delta.unit();
    }
    atom.axis = atom.axis * (1.0 / std::max(.28, atom.axis.norm()));
  }
  return a;
}

double bell(double z) { return std::exp(-.5 * z * z); }

void inspect(const vector<Site> &atoms, Vec p, float *out) {
  double x[width] = {};
  auto rest = x + kinds * per;
  Vec approach, pressure;
  double best = cutoff, q = 0., count = 0.;
  auto j = std::lower_bound(atoms.begin(), atoms.end(), p.x - cutoff,
                            [](const Site &v, double c) { return v.xyz.x < c; });
  for (; j != atoms.end() && j->xyz.x < p.x + cutoff; ++j) {
    const Site &s = *j;
    Vec d = p - s.xyz;
    if (d.norm2() >= sq(cutoff))
      continue;
    double r = std::sqrt(std::max(.01, d.norm2()));
    double fade = clip(cutoff - r, 0., 1.);
    fade = fade * fade * (3. - 2. * fade);
    double contact = r - info[s.type].radius;
    Vec u = d * (1. / r);
    double a = clip(.15 + .85 * u.dot(s.axis), 0., 1.);
    double *f = x + per * s.group;
    f[0] += sq(positive(1.22 - contact));
    f[1] += bell((contact - 1.24) / .29);
    f[2] += bell((contact - 1.72) / .31);
    f[3] += bell((contact - 2.16) / .42);
    f[4] += bell((contact - 2.95) / .57) * fade;
    f[5] += bell((contact - 4.05) / .94) * fade;
    double close = bell((contact - 1.34) / .40);
    double ring = bell((contact - 1.95) / .52);
    f[6] += close * a;
    f[7] += ring * a;
    f[8] += bell((contact - 3.15) / .72) * fade * a;
    f[9] = std::max(f[9], (close + .4 * ring) * a * a);
    best = std::min(best, contact);
    q += info[s.type].q * fade / r;
    count += fade;
    approach += u * (ring + close);
    pressure += u * (fade / sq(r));
    if (polar(s.type)) {
      rest[6] += close * a;
      rest[7] += close * (1. - a);
    } else {
      rest[8] += ring;
      rest[9] += close;
    }
  }
  rest[0] = clip(best, 0., 3.);
  rest[1] = sq(positive(1.2 - best));
  rest[2] = std::log1p(count);
  rest[3] = q;
  rest[4] = approach.norm();
  rest[5] = pressure.norm();
  std::copy(x, x + width, out);
}

py::array_t<float> measure(const Mat &protein, const Mat &points) {
  require(protein.ndim() == 2 && protein.shape(1) == 8 && protein.shape(0) > 0
              && points.ndim() == 2 && points.shape(1) == 3,
          "Expected receptor atoms and untyped positions");
  py::array_t<float> output({points.shape(0), py::ssize_t(width)});
  auto values = output.mutable_data();
  auto xyz = points.data();
  auto n = points.shape(0);
  {
    py::gil_scoped_release unlock;
    auto a = sites(protein);
    for (py::ssize_t i = 0; i < n; ++i)
      inspect(a, position(xyz + 3 * i), values + i * width);
  }
  return output;
}
} // namespace
PYBIND11_MODULE(_oriel, m) { m.def("measure", &measure); }
