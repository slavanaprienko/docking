// Gimbal. Quantile-binned, shallow symmetric trees for a conditional
// decision. Fit on one training partition. Export only the chosen split
// boundaries and the leaves. There is no training matrix at inference.
#include "../../docking/tributary/native/geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
namespace {
using rill::require;
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int Bins = 16;
struct Stat {
  double grad = 0., curv = 0.;
  Stat operator-(Stat b) const { return {grad - b.grad, curv - b.curv}; }
  void add(Stat b) {
    grad += b.grad;
    curv += b.curv;
  }
  double gain(double penalty) const { return grad * grad / (penalty + curv); }
};

py::array_t<double> forest(Input train, Input labels, Input weight, int depth,
                           int steps, double eta, double reg) {
  require(train.ndim() == 2 && train.shape(0) > 0 && train.shape(1) > 0 &&
              labels.ndim() == 1 && weight.ndim() == 1 &&
              train.shape(0) == labels.shape(0) &&
              labels.shape(0) == weight.shape(0),
          "Inconsistent fit");
  require(depth >= 1 && depth <= 3 && steps >= 1 && steps <= 200 && eta > 0 &&
              eta <= 1. && reg > 0 && std::isfinite(reg),
          "Bad tree settings");
  int n = int(train.shape(0)), d = int(train.shape(1)), size = 1 << depth;
  require(n < 1000000 && d < 2000, "Unexpected problem size");
  std::vector<std::array<double, Bins - 1>> cuts(d);
  std::vector<unsigned char> code(n * d);
  std::vector<double> values(n);
  const auto *x = train.data(), *y = labels.data(), *w = weight.data();
  for (int i = 0; i < n; ++i)
    require((y[i] == 0. || y[i] == 1.) && w[i] > 0 && std::isfinite(w[i]),
            "Need binary labels and positive weights");
  for (int k = 0; k < d; ++k) {
    for (int i = 0; i < n; i++) {
      values[i] = x[i * d + k];
      require(std::isfinite(values[i]), "Nonfinite feature");
    }
    std::sort(values.begin(), values.end());
    auto &q = cuts[k];
    for (int j = 1; j < Bins; ++j)
      q[j - 1] = values[(j * n - 1) / Bins];
    for (int i = 0; i < n; ++i)
      code[n * k + i] = static_cast<unsigned char>(
          std::lower_bound(q.begin(), q.end(), x[i * d + k]) - q.begin());
  }
  py::array_t<double> out({steps, depth * 2 + size});
  auto *model = out.mutable_data();
  std::vector<double> z(n, 0.);
  std::vector<Stat> delta(n);
  std::vector<int> node(n);
  for (int iter = 0; iter < steps; ++iter) {
    auto *tree = model + iter * (depth * 2 + size);
    for (int i = 0; i < n; ++i) {
      double p = 1. / (1. + std::exp(-z[i]));
      delta[i] = {w[i] * (y[i] - p), w[i] * p * (1. - p)};
      node[i] = 0;
    }
    // An oblivious tree applies the same question to every branch at a
    // given depth. Shallow models can express a few local interactions.
    for (int level = 0; level < depth; ++level) {
      int nodes = 1 << level, best_k = 0, best_j = 0;
      std::array<Stat, 8> total{};
      for (int i = 0; i < n; ++i)
        total[node[i]].add(delta[i]);
      double best = -1.;
      for (int k = 0; k < d; ++k) {
        std::array<std::array<Stat, 8>, Bins> hist{};
        const unsigned char *v = code.data() + n * k;
        for (int i = 0; i < n; ++i)
          hist[v[i]][node[i]].add(delta[i]);
        std::array<Stat, 8> left{};
        for (int j = 0; j < Bins - 1; ++j) {
          double gain = 0., below = 0., above = 0.;
          for (int h = 0; h < nodes; ++h) {
            left[h].add(hist[j][h]);
            auto right = total[h] - left[h];
            gain += left[h].gain(reg) + right.gain(reg);
            below += left[h].curv;
            above += right.curv;
          }
          if (gain > best && below > 1. && above > 1.) {
            best = gain;
            best_k = k;
            best_j = j;
          }
        }
      }
      tree[level * 2] = best_k;
      tree[level * 2 + 1] = cuts[best_k][best_j];
      for (int i = 0; i < n; ++i)
        node[i] = 2 * node[i] + int(code[best_k * n + i] > best_j);
    }
    std::array<Stat, 8> leaves{};
    for (int i = 0; i < n; ++i)
      leaves[node[i]].add(delta[i]);
    for (int j = 0; j < size; ++j)
      tree[2 * depth + j] = eta * leaves[j].grad / (reg + leaves[j].curv);
    for (int i = 0; i < n; ++i)
      z[i] += tree[2 * depth + node[i]];
  }
  return out;
}
} // namespace
PYBIND11_MODULE(_gimbal, m) { m.def("forest", &forest); }
