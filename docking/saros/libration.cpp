// Libration. Bounded cumulative contact terms and their Cartesian derivatives.
// An angular term depends on the positions of the ligand atom's neighbours.
// Its derivative therefore acts on both the contact atom and its neighbours.
#include "../tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
namespace {
using namespace rill;
using D = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int nr = 13, nl = 12, shared = 6, radial = 8, per = 12;
constexpr int width = (nl * nr + shared) * per;
constexpr int qclass[] = {0, 1, 2, 11, 3, 4, 5, 6, 7, 8, 9, 2, 9, 10, 9, 3, 9};
constexpr int pclass[] = {0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 2, 9, 9, 10, 4, 9};
static_assert(sizeof(qclass) / sizeof(int) == Count &&
              sizeof(pclass) / sizeof(int) == Count);
constexpr double center[] = {2.35, 2.75, 3.15, 3.60, 4.10, 4.70, 5.4, 6.3};
constexpr double scale[] = {1.30, .56, .53, .58, .70, .87, 1., 1.15};
constexpr double cutoff = 7.5;
int kind(double d) {
  require(std::isfinite(d) && d >= 0 && d < Count && std::floor(d) == d,
          "Bad element class");
  return int(d);
}
Vec coord(const double *p) {
  require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
          "Nonfinite point");
  return {p[0], p[1], p[2]};
}
struct Fixed {
  Vec p, axis;
  int k, cl;
};
int chemistry_group(int a, int b) {
  if (b == M)
    return 5;
  if (hydrogen(a, b))
    return 1;
  if (polar(a) && polar(b))
    return 2;
  if (info[a].nonpolar && info[b].nonpolar)
    return 3;
  return 4;
}
void add(double *x, int atom, int col, Vec v) {
  auto t = x + 3 * atom * width + col;
  t[0] += v.x;
  t[width] += v.y;
  t[2 * width] += v.z;
}
class Contact {
  vector<Fixed> rec;
  Ids label;
  Graph edge;

public:
  Contact(const D &protein, const D &ligand, const Graph &edges) : edge(edges) {
    require(protein.ndim() == 2 && protein.shape(1) == 8 &&
                protein.shape(0) > 0,
            "Wrong protein");
    require(ligand.ndim() == 2 && ligand.shape(1) == 4 &&
                ligand.shape(0) >= 3 && ligand.shape(0) <= 160 &&
                int(edge.size()) == ligand.shape(0),
            "Wrong ligand");
    for (int i = 0; i < ligand.shape(0); ++i) {
      label.push_back(kind(ligand.data()[4 * i + 3]));
      require(!edge[i].empty(), "Isolated atom");
      Ids seen(edge.size());
      for (int j : edge[i]) {
        require(j >= 0 && j < int(edge.size()) && j != i && !seen[j]++,
                "Invalid bonded atom");
        require(std::find(edge[j].begin(), edge[j].end(), i) != edge[j].end(),
                "Asymmetric bond");
      }
    }
    for (int i = 0; i < protein.shape(0); ++i) {
      const double *a = protein.data() + 8 * i;
      int k = kind(a[3]), cl = pclass[k];
      require(a[5] == 0 || a[5] == 1, "Bad backbone indicator");
      if (a[5] && (k == NH || k == N))
        cl = 11;
      if (a[5] && (k == O || k == Om))
        cl = 12;
      rec.push_back({coord(a), {}, k, cl});
    }
    std::sort(rec.begin(), rec.end(),
              [](auto &a, auto &b) { return a.p.x < b.p.x; });
    for (Fixed &s : rec) {
      if (s.k == M)
        continue;
      auto it =
          std::lower_bound(rec.begin(), rec.end(), s.p.x - 2.10,
                           [](const Fixed &x, double z) { return x.p.x < z; });
      int n = 0;
      for (; it != rec.end() && it->p.x <= s.p.x + 2.10; ++it) {
        Vec v = s.p - it->p;
        if (it->k != M && v.norm2() > .6 &&
            v.norm2() < sq(s.k == S || it->k == S ? 2.10 : 1.85)) {
          s.axis += v;
          n++;
        }
      }
      s.axis = s.axis * (1. / std::sqrt(s.axis.norm2() + sq(.35 * n) + 1.e-12));
    }
  }
  void calc(const Points &x, double *phi, double *jac) const {
    for (int i = 0; i < int(label.size()); i++) {
      int a = label[i];
      const Vec p = x[i];
      double inv = 1. / edge[i].size();
      Vec v;
      for (int j : edge[i])
        v += (p - x[j]) * inv;
      double length = std::sqrt(v.norm2() + sq(.35));
      Vec q = v * (1. / length);
      auto it =
          std::lower_bound(rec.begin(), rec.end(), p.x - cutoff,
                           [](const Fixed &s, double z) { return s.p.x < z; });
      for (; it != rec.end() && it->p.x <= p.x + cutoff; ++it) {
        const Fixed &s = *it;
        Vec dp = p - s.p;
        if (dp.norm2() >= sq(cutoff))
          continue;
        double r = std::sqrt(dp.norm2() + 1.e-6);
        Vec u = dp * (1. / r);
        double ca = u.dot(s.axis), cb = -u.dot(q);
        Vec da = (s.axis - u * ca) * (1. / r);
        Vec db = (q + u * cb) * (-1. / r);
        Vec axis = (u + q * cb) * (-1. / length);
        int f1 = chemistry_group(a, s.k), f2 = shared + qclass[a] * nr + s.cl;
        for (int j = 0; j < radial; ++j) {
          // Integral of the compact, unit-area parabolic radial kernel.
          double z = (r - center[j]) / scale[j];
          if (z >= 1.)
            continue;
          double h = z <= -1. ? 1. : .5 - .75 * z + .25 * z * z * z;
          double dh = z <= -1. ? 0. : -.75 * (1. - z * z) / scale[j];
          int side = j == 3 ? 8 : (j == 5 ? 10 : -1);
          for (int block : {0, f1, f2}) {
            int off = per * block;
            phi[off + j] += h;
            if (jac && dh != 0.)
              add(jac, i, off + j, u * dh);
            if (side < 0)
              continue;
            int l = off + side;
            phi[l] += ca * h;
            phi[l + 1] += cb * h;
            if (jac) {
              add(jac, i, l, u * (ca * dh) + da * h);
              add(jac, i, l + 1, u * (cb * dh) + (db + axis) * h);
              for (int m : edge[i])
                add(jac, m, l + 1, axis * (-h * inv));
            }
          }
        }
      }
    }
  }
  py::tuple evaluate(const D &poses, bool diff) const {
    require(poses.ndim() == 3 && poses.shape(0) > 0 &&
                poses.shape(1) == int(label.size()) && poses.shape(2) == 3,
            "Invalid poses");
    py::ssize_t n = poses.shape(0), m = poses.shape(1);
    require(!diff || n <= 100000000 / (3 * m * width),
            "Batch too large for a full gradient");
    py::array_t<double> value({n, py::ssize_t(width)});
    py::array_t<double> gradient(
        {diff ? n : py::ssize_t(0), 3 * m, py::ssize_t(width)});
    const double *src = poses.data();
    double *result = value.mutable_data();
    double *change = gradient.mutable_data();
    {
      py::gil_scoped_release idle;
      std::fill(result, result + n * width, 0.);
      if (diff)
        std::fill(change, change + n * 3 * m * width, 0.);
      Points x(m);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j)
          x[j] = coord(src + 3 * (i * m + j));
        calc(x, result + i * width,
             diff ? change + i * 3 * m * width : nullptr);
      }
    }
    return py::make_tuple(value, gradient);
  }
};
} // namespace
PYBIND11_MODULE(_libration, m) {
  m.attr("width") = width;
  m.attr("group") = per;
  m.attr("radial") = radial;
  py::class_<Contact>(m, "Contact", py::module_local())
      .def(py::init<const D &, const D &, const Graph &>())
      .def("evaluate", &Contact::evaluate);
}
