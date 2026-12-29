// Meridian. Continuous type-pair distances, local desolvation and agreement.
// All maps are made within one receptor, query and numerical box.
#include "../../docking/tributary/native/chemistry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Maps = py::array_t<int, py::array::c_style | py::array::forcecast>;
constexpr int nl = 13, nr = 12, knots = 9;
constexpr int fine = nl * nr * knots, local = nl * 16;
constexpr int lgroup[] = {0, 1,  2, 3,  4,  5, 6, 7, 8,
                          9, 10, 2, 11, 12, 6, 4, 10};
constexpr int rgroup[] = {0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 2, 9, 9, 10, 4, 9};
static_assert(sizeof(lgroup) / sizeof(int) == rill::Count);
static_assert(sizeof(rgroup) / sizeof(int) == rill::Count);

double square(double a) { return a * a; }
double dist2(const double *a, const double *b) {
  return square(a[0] - b[0]) + square(a[1] - b[1]) + square(a[2] - b[2]);
}
int atom(double type) {
  if (!(type >= 0 && type < rill::Count) || type != std::floor(type))
    throw std::invalid_argument("Unknown atom type");
  return int(type);
}
int rec_group(int type, const double *a) {
  if (type == rill::O && a[5])
    return 11; // backbone carbonyl
  if (type == rill::NH && a[5])
    return 3; // backbone nitrogen
  return rgroup[type];
}

// Spline knots are distances in Angstroms from the contact optimum.
void deposit(float *p, double d) {
  constexpr double x[knots] = {-.95, -.48, -.14, .15, .48,
                               .92,  1.55, 2.35, 3.20};
  if (d <= x[0]) {
    p[0] += 1;
    return;
  }
  if (d >= x[knots - 1]) {
    p[knots - 1] += float(std::max(0., (4.0 - d) / .80));
    return;
  }
  int i = 0;
  while (x[i + 1] < d)
    ++i;
  double t = (d - x[i]) / (x[i + 1] - x[i]);
  p[i] += float(1. - t);
  p[i + 1] += float(t);
}

py::tuple describe(Input protein, Input ligand, Input positions, Maps maps) {
  if (protein.ndim() != 2 || protein.shape(1) != 8 || ligand.ndim() != 2 ||
      ligand.shape(1) != 4 || positions.ndim() != 3 ||
      positions.shape(1) != ligand.shape(0) || positions.shape(2) != 3 ||
      maps.ndim() != 2 || maps.shape(1) != ligand.shape(0) ||
      maps.shape(0) < 1 || ligand.shape(0) < 1 || protein.shape(0) < 1 ||
      positions.shape(0) < 1 || positions.shape(0) > 64)
    throw std::invalid_argument("Inconsistent chemical inputs");
  const int m = int(positions.shape(0)), n = int(ligand.shape(0)),
            nrp = int(protein.shape(0));
  const auto *x = positions.data(), *r = protein.data();
  const auto *map = maps.data();
  for (const auto *buf : {&protein, &ligand, &positions})
    if (!std::all_of(buf->data(), buf->data() + buf->size(),
                     [](double a) { return std::isfinite(a); }))
      throw std::invalid_argument("Non-finite coordinates");
  std::vector<int> rec(nrp), lig(n);
  for (int i = 0; i < nrp; ++i)
    rec[i] = atom(r[8 * i + 3]);
  for (int i = 0; i < n; ++i)
    lig[i] = atom(ligand.data()[4 * i + 3]);
  for (int a = 0; a < maps.shape(0); ++a) {
    std::vector<bool> used(n, false);
    for (int j = 0; j < n; ++j) {
      int u = map[a * n + j];
      if (u < 0 || u >= n || used[u] || lig[u] != lig[j])
        throw std::invalid_argument("Invalid chemical permutation");
      used[u] = true;
    }
  }
  py::array_t<float> histogram({m, fine});
  py::array_t<float> shell({m, local});
  py::array_t<float> pair({m, m, 5});
  auto *h = histogram.mutable_data(), *s = shell.mutable_data(),
       *q = pair.mutable_data();
  std::fill(h, h + m * fine, 0.f);
  std::fill(s, s + m * local, 0.f);
  // Use one contact strength per receptor atom and query chemical class.
  // The sentinel zero block tracks untyped spatial overlap separately.
  const int step = nl + 1;
  std::vector<float> contacts(size_t(m) * nrp * step);
  std::vector<double> norms(m * 3);
  std::vector<std::array<double, 3>> centers(m);
  std::vector<std::vector<int>> active(m);
  for (int a = 0; a < m; ++a) {
    auto *c = contacts.data() + size_t(a) * nrp * step;
    for (int i = 0; i < n; ++i) {
      const auto *p = x + (a * n + i) * 3;
      for (int d = 0; d < 3; ++d)
        centers[a][d] += p[d] / n;
      int l = lig[i], g = lgroup[l];
      double best = 10., buried = 0., hydration = 0., match = 0., partner = 0.,
             clash = 0.;
      double contacts1 = 0., oil = 0., ionic = 0., backbone = 0., hetero = 0.;
      double shape[3] = {}, force[3] = {};
      for (int j = 0; j < nrp; ++j) {
        const auto *t = r + 8 * j;
        double dd = dist2(p, t);
        if (dd > 64)
          continue;
        const int k = rec[j];
        double dist = std::sqrt(std::max(1.e-8, dd));
        double d = dist - rill::opt(l, k);
        if (d > 4.)
          continue;
        deposit(h + (a * nl * nr + g * nr + rec_group(k, t)) * knots, d);
        double w = std::exp(-.5 * square(d / 0.65));
        best = std::min(d, best);
        clash += square(std::min(0., d + .20));
        buried += std::max(0., 1. - dist / 6.0);
        hydration += std::max(0., 1. - dist / 5.0) * rill::polar(k);
        contacts1 += w;
        if (rill::hydrogen(l, k) || (k == rill::M && rill::info[l].acceptor)) {
          double polar = std::exp(-.5 * square(d / .4));
          match = std::max(match, polar);
          partner += polar;
        }
        oil += w * rill::info[k].nonpolar;
        ionic -= rill::info[l].q * rill::info[k].q / (.1 + dd);
        backbone += w * t[5];
        hetero += w * t[7];
        for (int b = 0; b < 3; b++) {
          double v = (t[b] - p[b]) / dist;
          shape[b] += v * w;
          force[b] += v * w * d;
        }
        if (w < .02)
          continue;
        int col = j * step;
        if (c[col] == 0)
          active[a].push_back(col);
        c[col] = std::max(c[col], float(w));
        c[col + 1 + g] = std::max(c[col + 1 + g], float(w));
      }
      double burial = 1. - std::exp(-.28 * buried);
      double angle =
          std::sqrt(square(shape[0]) + square(shape[1]) + square(shape[2]));
      double stress =
          std::sqrt(square(force[0]) + square(force[1]) + square(force[2]));
      double fields[16] = {std::min(2., best),
                           clash,
                           contacts1,
                           std::log1p(contacts1),
                           burial,
                           burial * burial,
                           std::log1p(hydration),
                           match,
                           partner - match,
                           (1. - match) * burial,
                           oil,
                           ionic,
                           backbone,
                           hetero,
                           contacts1 - angle,
                           stress};
      for (int k = 0; k < 16; ++k)
        s[(a * nl + g) * 16 + k] += float(fields[k]);
    }
    for (int col : active[a]) {
      norms[a * 3] += square(c[col]);
      for (int g = 0; g < nl; ++g) {
        double v = square(c[col + 1 + g]);
        norms[a * 3 + 1] += v;
        if (g >= 3 && g < 10)
          norms[a * 3 + 2] += v;
      }
    }
  }
  for (int a = 0; a < m; ++a)
    for (int b = 0; b <= a; ++b) {
      double best = 1.e30;
      for (int k = 0; k < maps.shape(0); ++k) {
        double d = 0;
        for (int j = 0; j < n; ++j) {
          d += dist2(x + 3 * (a * n + j), x + 3 * (b * n + map[k * n + j]));
          if (d >= best)
            break;
        }
        best = std::min(best, d);
      }
      auto *target = q + 5 * (a * m + b);
      target[0] = float(best / n);
      target[1] = float(dist2(centers[a].data(), centers[b].data()));
      const auto *u = contacts.data() + size_t(a) * nrp * step,
                 *v = contacts.data() + size_t(b) * nrp * step;
      double dots[3] = {};
      for (int col : active[a])
        if (v[col] > 0) {
          dots[0] += u[col] * v[col];
          for (int g = 0; g < nl; ++g) {
            double z = u[col + g + 1] * v[col + g + 1];
            dots[1] += z;
            if (g >= 3 && g < 10)
              dots[2] += z;
          }
        }
      for (int j = 0; j < 3; ++j) {
        double norm = norms[a * 3 + j] + norms[b * 3 + j] - dots[j];
        target[2 + j] =
            float(norm > 1.e-8 ? std::clamp(dots[j] / norm, 0., 1.) : 0.);
      }
      if (a != b)
        std::copy(target, target + 5, q + 5 * (b * m + a));
    }
  return py::make_tuple(histogram, shell, pair);
}
} // namespace
PYBIND11_MODULE(_meridian, m) { m.def("describe", &describe); }
