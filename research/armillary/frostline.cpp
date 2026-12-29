// Frostline. Each protein atom gets at most one vote in each contact class.
// Local density gains use exactly the same cutoff functions as the independent
// receptor-only regression. The ligand contributes no displacement parameter.
#include "../../docking/tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
namespace {
using namespace rill;
using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int nchannel = 8, ndata = 13, fixed = 7,
              width = ndata * nchannel + fixed;
constexpr double shells[3] = {4.5, 6.3, 9.0};
struct Site {
  Vec v;
  int kind;
  bool side;
  int id;
};
struct Vote {
  double type[nchannel] = {};
  double d[3] = {};
};
Vec point(const double *p) {
  require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
          "Bad coordinate");
  return {p[0], p[1], p[2]};
}
int atom(double d) {
  require(std::isfinite(d) && d >= 0 && d < Count && d == std::floor(d),
          "Unknown atom class");
  return int(d);
}
// Observations: three protein densities, availability, standardized value,
// within residue, outside residue, fitted residual, two density weights for
// each shell are supplied separately via beta.
py::array_t<float> measure(const Matrix &rec, const Matrix &ligand,
                           const Matrix &positions, const Matrix &fields,
                           const Matrix &beta) {
  require(rec.ndim() == 2 && rec.shape(1) == 8 && rec.shape(0) > 0 &&
              ligand.ndim() == 2 && ligand.shape(1) == 4 &&
              ligand.shape(0) >= 3,
          "Bad system");
  require(positions.ndim() == 3 && positions.shape(1) == ligand.shape(0) &&
              positions.shape(2) == 3,
          "Bad query placement");
  require(fields.ndim() == 2 && fields.shape(0) == rec.shape(0) &&
              fields.shape(1) == 8 && beta.ndim() == 1 && beta.shape(0) == 6,
          "Bad site measurements");
  vector<Site> sites;
  for (int i = 0; i < rec.shape(0); ++i) {
    auto p = rec.data() + 8 * i;
    if (p[7] != 0.)
      continue;
    auto v = fields.data() + 8 * i;
    for (int j = 0; j < 8; j++)
      require(std::isfinite(v[j]) && (j >= 3 || v[j] >= 0),
              "Bad displacement data");
    sites.push_back({point(p), atom(p[3]), p[5] == 0, i});
  }
  std::sort(sites.begin(), sites.end(),
            [](auto &a, auto &b) { return a.v.x < b.v.x; });
  Ids types;
  for (int i = 0; i < ligand.shape(0); ++i)
    types.push_back(atom(ligand.data()[4 * i + 3]));
  const double *w = beta.data();
  for (int i = 0; i < 6; ++i)
    require(std::isfinite(w[i]), "Nonfinite regression");
  py::array_t<float> result({positions.shape(0), py::ssize_t(width)});
  for (int m = 0; m < positions.shape(0); ++m) {
    vector<Vote> votes(sites.size());
    for (int j = 0; j < int(types.size()); ++j) {
      Vec p = point(positions.data() + 3 * (m * types.size() + j));
      int a = types[j];
      auto it =
          std::lower_bound(sites.begin(), sites.end(), p.x - shells[2],
                           [](const Site &s, double x) { return s.v.x < x; });
      for (; it != sites.end() && it->v.x <= p.x + shells[2]; it++) {
        double d2 = (it->v - p).norm2();
        if (d2 >= sq(shells[2]))
          continue;
        Vote &v = votes[it - sites.begin()];
        for (int l = 0; l < 3; l++)
          v.d[l] += sq(positive(1. - d2 / sq(shells[l])));
        if (d2 > 36.)
          continue;
        int b = it->kind;
        double gap = std::sqrt(d2) - opt(a, b);
        double quality = std::exp(-.5 * sq((gap - .10) / .55));
        auto cast = [&](int k, double signal) {
          v.type[k] = std::max(v.type[k], signal);
        };
        cast(0, quality);
        cast(1, clip(-gap - .15, 0., 1.4));
        if (hydrogen(a, b))
          cast(2, quality);
        if (info[a].nonpolar && info[b].nonpolar)
          cast(3, quality);
        if (!hydrogen(a, b) && (polar(a) || polar(b)))
          cast(4, quality);
        cast(it->side ? 5 : 6, quality);
        cast(7, std::exp(-.5 * sq((gap - 1.35) / .65)));
      }
    }
    double sums[width] = {};
    for (int j = 0; j < int(sites.size()); ++j) {
      auto &v = votes[j];
      if (v.d[2] == 0.)
        continue;
      const double *f = fields.data() + 8 * sites[j].id;
      double delta = 0., total = 0.;
      for (int l = 0; l < 3; l++) {
        double gain = std::log1p(v.d[l] / (1. + f[l]));
        delta += w[l] * v.d[l] + w[3 + l] * gain;
        total += gain;
      }
      delta = clip(delta, -3., 3.) * f[3];
      double gain = 2. * delta * f[7] - sq(delta);
      double y[ndata] = {1.,
                         std::log1p(f[0]),
                         std::log1p(f[2]),
                         total,
                         f[4],
                         std::abs(f[4]),
                         f[5],
                         f[6],
                         f[7],
                         std::abs(f[7]),
                         delta,
                         gain,
                         f[7] * (1. - std::exp(-total))};
      for (int l = 0; l < nchannel; l++) {
        double a = v.type[l];
        if (a != 0.)
          for (int i = 0; i < ndata; ++i)
            sums[nchannel * i + l] += a * y[i];
      }
      auto e = sums + nchannel * ndata;
      e[0] += delta;
      e[1] += sq(delta);
      e[2] += gain;
      e[3] += positive(gain);
      e[4] += positive(-gain);
      e[5] = std::max(e[5], gain);
      e[6] = std::max(e[6], -gain);
    }
    for (int k = 0; k < width; ++k)
      result.mutable_data()[m * width + k] = float(sums[k]);
  }
  return result;
}
} // namespace
PYBIND11_MODULE(_frostline, m) {
  m.def("measure", &measure);
  m.attr("width") = width;
}
