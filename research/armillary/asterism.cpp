// Asterism. Vote for a rigid fragment only when one witness can place it whole.
// Resolve symmetry over the complete graph before attributing any part of a
// vote.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int, py::array::c_style | py::array::forcecast>;
constexpr int metrics = 8;
double sumsq(const double *a, const double *b) {
  double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
  return x * x + y * y + z * z;
}

py::array_t<float> evidence(Input x, Input candidates, Index origins,
                            Input relative, Index identity, Index body,
                            Index ring, Index polar, Index forms) {
  if (forms.ndim() != 1 || forms.size() != 6)
    throw std::invalid_argument("Expected six starting forms");
  const auto *sources = forms.data();
  int shapes = 0;
  for (int j = 0; j < 6; ++j) {
    if (sources[j] < 0 || sources[j] > shapes)
      throw std::invalid_argument("Nonconsecutive shape classes");
    shapes = std::max(shapes, sources[j] + 1);
  }
  if (x.ndim() != 3 || candidates.ndim() != 3 || x.shape(2) != 3 ||
      candidates.shape(2) != 3 || x.shape(1) != candidates.shape(1) ||
      x.shape(1) < 1 || x.shape(1) > 1024 || identity.ndim() != 2 ||
      identity.shape(0) < 1 || identity.shape(1) != x.shape(1) ||
      origins.ndim() != 1 || relative.ndim() != 1 ||
      origins.size() != candidates.shape(0) ||
      relative.size() != origins.size() || x.shape(0) < 1 ||
      candidates.shape(0) < 1)
    throw std::invalid_argument("Invalid witness table");
  for (auto v : {&body, &ring, &polar})
    if (v->ndim() != 1 || v->size() != x.shape(1))
      throw std::invalid_argument("Invalid substructure");
  for (auto v : {&x, &candidates, &relative})
    if (!std::all_of(v->data(), v->data() + v->size(),
                     [](double d) { return std::isfinite(d); }))
      throw std::invalid_argument("Nonfinite input");
  const int ns = int(x.shape(0)), nw = int(origins.size()),
            n = int(body.size());
  const int *b = body.data(), *r = ring.data(), *p = polar.data();
  int nb = 0, nr = 0, np = 0;
  for (int j = 0; j < n; ++j) {
    if (b[j] < 0 || b[j] >= n || r[j] < 0 || r[j] > 1 || p[j] < 0 || p[j] > 1)
      throw std::invalid_argument("Invalid ligand groups");
    nb = std::max(nb, 1 + b[j]);
    nr += r[j];
    np += p[j];
  }
  std::vector<int> width(nb, 0);
  for (int j = 0; j < n; ++j)
    ++width[b[j]];
  if (std::find(width.begin(), width.end(), 0) != width.end())
    throw std::invalid_argument("Group indices must be contiguous");
  const int biggest = *std::max_element(width.begin(), width.end());
  for (int j = 0; j < identity.shape(0); ++j) {
    std::vector<int> used(n, 0);
    const int *map = identity.data() + j * n;
    for (int a = 0; a < n; ++a) {
      int k = map[a];
      if (k < 0 || k >= n || used[k]++ || r[k] != r[a] || p[k] != p[a])
        throw std::invalid_argument("Invalid chemical symmetry");
    }
  }
  std::array<int, 6> seen{};
  for (int j = 0; j < nw; ++j) {
    int k = origins.data()[j];
    if (k < 0 || k >= 6 || relative.data()[j] > 1e-6)
      throw std::invalid_argument("Incorrect energy or origin");
    ++seen[k];
  }
  if (*std::min_element(seen.begin(), seen.end()) == 0)
    throw std::invalid_argument("Missing search");
  // Four combinations of distance and energy decay. For each, the nearest
  // observation within each of six searches or four starting conformers.
  // Each category reports the mean, weakest and second strongest source.
  py::array_t<float> out({ns, 4, 2, metrics, 3});
  auto q = out.mutable_unchecked<5>();
  const int nf = 1 + n + nb;
  std::vector<double> best(4 * 6 * nf), distance(nf);
  const double inv[4] = {.5 / (.85 * .85), .5 / (1.65 * 1.65), .5 / (.85 * .85),
                         .5 / (1.65 * 1.65)};
  for (int i = 0; i < ns; ++i) {
    const auto *a = x.data() + i * n * 3;
    std::fill(best.begin(), best.end(), -1e40);
    for (int w = 0; w < nw; ++w) {
      const auto *u = candidates.data() + w * n * 3;
      const int *choice = nullptr;
      double d0 = std::numeric_limits<double>::infinity();
      for (int j = 0; j < identity.shape(0); ++j) {
        const auto *m = identity.data() + n * j;
        double d = 0;
        for (int l = 0; l < n; ++l) {
          d += sumsq(a + 3 * l, u + 3 * m[l]);
          if (d >= d0)
            break;
        }
        if (d < d0) {
          d0 = d;
          choice = m;
        }
      }
      if (!choice)
        throw std::invalid_argument("Coordinate range");
      std::fill(distance.begin(), distance.end(), 0.);
      distance[0] = d0 / n;
      for (int l = 0; l < n; ++l) {
        double d = sumsq(a + 3 * l, u + 3 * choice[l]);
        distance[1 + l] = d;
        distance[1 + n + b[l]] += d;
      }
      for (int h = 0; h < nb; ++h)
        distance[1 + n + h] /= width[h];
      for (int c = 0; c < 4; ++c) {
        double *v = best.data() + (6 * c + origins.data()[w]) * nf;
        double adj = c >= 2 ? 1.8 * relative.data()[w] : 0.;
        for (int l = 0; l < nf; ++l)
          v[l] = std::max(v[l], adj - inv[c] * distance[l]);
      }
    }
    for (int c = 0; c < 4; ++c)
      for (int mode = 0; mode < 2; ++mode) {
        int groups = mode ? shapes : 6;
        std::array<std::array<double, 6>, metrics> values{};
        for (int k = 0; k < groups; ++k) {
          std::fill(distance.begin(), distance.end(), -1e40);
          for (int j = 0; j < 6; ++j)
            if ((mode ? sources[j] : j) == k) {
              const double *v = best.data() + (6 * c + j) * nf;
              for (int l = 0; l < nf; ++l)
                distance[l] = std::max(distance[l], v[l]);
            }
          for (auto &z : distance)
            z = std::exp(std::max(-80., z));
          values[0][k] = distance[0];
          double atom = 0, fragment = 0, core = 0, cycle = 0, tail = 0, ion = 0,
                 weak = 1;
          int ncore = 0;
          for (int j = 0; j < n; ++j) {
            double support = distance[1 + j],
                   body_vote = distance[1 + n + b[j]];
            atom += support;
            fragment += body_vote;
            if (width[b[j]] == biggest) {
              core += body_vote;
              ++ncore;
            }
            if (r[j])
              cycle += body_vote;
            else
              tail += support;
            if (p[j])
              ion += support;
            if (width[b[j]] >= 3)
              weak = std::min(weak, body_vote);
          }
          values[1][k] = atom / n;
          values[2][k] = fragment / n;
          values[3][k] = core / ncore;
          values[4][k] = nr ? cycle / nr : fragment / n;
          values[5][k] = nr < n ? tail / (n - nr) : atom / n;
          values[6][k] = np ? ion / np : atom / n;
          values[7][k] = biggest >= 3 ? weak : fragment / n;
        }
        for (int m = 0; m < metrics; ++m) {
          double avg = 0, low = 2, high = -1, second = -1;
          for (int j = 0; j < groups; ++j) {
            double v = values[m][j];
            avg += v;
            low = std::min(low, v);
            if (v > high) {
              second = high;
              high = v;
            } else
              second = std::max(v, second);
          }
          q(i, c, mode, m, 0) = float(avg / groups);
          q(i, c, mode, m, 1) = float(low);
          q(i, c, mode, m, 2) = float(groups > 1 ? second : high);
        }
      }
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_asterism, m) { m.def("evidence", &evidence); }
