// Sextant. Derive preferred positions from the empty receptor.
// No query, pose, reference molecule or fitted weights enter this step.
#include "../../docking/tributary/native/chemistry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>

namespace py = pybind11;
namespace {
using namespace rill;
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
enum Probe {
  Volume,
  Apolar,
  Aromatic,
  Donor,
  Acceptor,
  Cation,
  Anion,
  Chelator,
  Probes
};
constexpr int width = 10;
struct Peak {
  Vec pt;
  int category;
  double strength, burial, matched, anchored, electrostatic;
};

int kind(double v) {
  require(v >= 0 && v < Count && std::floor(v) == v, "Bad type");
  return int(v);
}
Vec vec(const double *v) { return {v[0], v[1], v[2]}; }
void valid(Input a) {
  require(std::all_of(a.data(), a.data() + a.size(),
                      [](double x) { return std::isfinite(x); }),
          "Nonfinite array");
}

struct Center {
  Vec pt, out{};
  int type;
  bool main;
  int bonds = 0;
};
struct Frame {
  Vec center, half;
  bool inside(Vec p, double margin = 0) const {
    auto q = p - center;
    return std::abs(q.x) <= half.x + margin &&
           std::abs(q.y) <= half.y + margin && std::abs(q.z) <= half.z + margin;
  }
};

// Only atoms with a covalent-length neighbor contribute a directional
// preference. The axis is estimated from heavy atoms. An unobserved proton
// is never constructed from the position of a docked molecule.
void direction(Center &a, const std::vector<Center> &all) {
  if (!polar(a.type))
    return;
  Vec total{};
  for (auto &b : all) {
    if (b.type == M)
      continue;
    auto d = a.pt - b.pt;
    if (d.norm2() > 0.65 && d.norm2() < sq(1.91)) {
      total += d.unit();
      ++a.bonds;
    }
  }
  if (total.norm2() > 0.04)
    a.out = total.unit();
}
double preference(const Center &a, Vec dir) {
  if (a.out.norm2() < 0.1)
    return 1.;
  auto z = a.out.dot(dir);
  if (a.type == OH || a.type == Np)
    return clip(0.7 + z, 0., 1.);
  return clip((z + 0.13) * (a.bonds > 1 ? 1.15 : 1.7), 0., 1.);
}
std::vector<Vec> shell() {
  std::vector<Vec> v;
  for (int i = 0; i < 32; ++i) {
    double z = (i + 0.5) / 16. - 1., r = std::sqrt(1. - z * z),
           a = 2.399963229728653 * i;
    v.push_back({r * std::cos(a), r * std::sin(a), z});
  }
  return v;
}

// Compare steric accommodation to compatible chemistry. cap[i] is a bounded
// directional contact sum. Pair count saturates to avoid paying repeatedly
// for the two oxygens of one carboxylate.
void probe(std::vector<Peak> &all, const std::vector<Center> &near, Vec p,
           bool polar_only) {
  double fill = 0., wall = 0., hyd = 0., pi0 = 0., field = 0., salt = 0.;
  double cap[Probes] = {}, back[Probes] = {};
  Vec bias{};
  for (const auto &b : near) {
    auto u = p - b.pt;
    auto d2 = u.norm2();
    if (d2 > sq(7.2))
      continue;
    const int t = b.type;
    if (d2 < sq(t == M ? 1.77 : (polar(t) ? 2.32 : 2.79)))
      return;
    double d = std::sqrt(d2);
    const auto &type = info[t];
    auto v = u * (1. / d);
    const double gap = d - type.radius;
    if (type.q != 0.)
      field += type.q * positive(1. - d / 7.2) / d;
    if (d > 6.2)
      continue;
    const double occ = clip(1. - 0.31 * (d - 3.1), 0., 1.);
    fill += occ;
    bias += v * occ;
    double soft = positive((polar(t) ? 1.07 : 1.39) - gap);
    if (t == M)
      soft = positive(1.94 - d);
    wall += sq(soft);
    if (d > 4.8)
      continue;
    auto hit = [&](int label, double weight) {
      cap[label] += weight;
      if (b.main)
        back[label] += weight;
    };
    double pack = positive(1. - sq((gap - 2.05) / 1.16));
    hit(Volume, pack);
    if (type.nonpolar)
      hyd += pack;
    if (t == Ar)
      pi0 += pack;
    if (polar(t)) {
      auto h = positive(1. - sq((d - 2.92) / .82)) * preference(b, v);
      if (type.acceptor)
        hit(Donor, h);
      if (type.donor)
        hit(Acceptor, h);
      if (t == Om || t == Np) {
        auto e = positive(1. - sq((d - 3.12) / 1.19));
        hit(t == Om ? Cation : Anion, e);
        salt += e;
      }
    }
    if (t == M)
      hit(Chelator, positive(1. - sq((d - 2.27) / .65)));
  }
  if (fill < .5)
    return;
  const double enclosure = 1. - clip(bias.norm() / fill, 0., 1.);
  const double burial = std::min(1., fill / 12.) * (.32 + .68 * enclosure);
  const double quality = std::exp(-4. * wall) * (.36 + .64 * burial);
  auto push = [&](int tag, double s, double m, double a = 0.) {
    if (s * quality > .12)
      all.push_back({p, tag, s * quality, burial, m, a, field});
  };
  if (!polar_only) {
    double packing = std::min(1., cap[Volume] / 6.);
    push(Volume, packing, packing);
    push(Apolar, std::min(1., hyd / 4.) / (1. + .65 * salt), hyd);
    push(Aromatic, std::min(1., pi0 / 2.) * (.5 + .5 * packing), pi0);
  }
  for (int i = Donor; i < Probes; ++i) {
    if (cap[i] < .28)
      continue;
    double v = 1. - std::exp(-1.6 * cap[i]);
    double sign = i == Cation ? -1. : (i == Anion ? 1. : 0.);
    push(i, v * clip(1. + sign * field, .5, 1.45), cap[i], back[i]);
  }
}

py::array_t<double> scan(Input protein, Input box) {
  require(protein.ndim() == 2 && protein.shape(1) == 8 &&
              protein.shape(0) > 0 && box.ndim() == 2 && box.shape(0) == 2 &&
              box.shape(1) == 3,
          "Expected receptor and box");
  valid(protein);
  valid(box);
  Frame frame{vec(box.data()), vec(box.data() + 3) * .5};
  for (int j = 3; j < 6; j++)
    require(box.data()[j] > 0 && box.data()[j] <= 60, "Invalid box");
  std::vector<Center> neighborhood;
  for (int i = 0; i < protein.shape(0); ++i) {
    const double *x = protein.data() + 8 * i;
    int t = kind(x[3]);
    if (frame.inside(vec(x), 7.25))
      neighborhood.push_back({vec(x), {}, t, x[5] != 0});
  }
  const auto directions = shell();
  std::vector<Peak> list;
  {
    py::gil_scoped_release release;
    for (auto &a : neighborhood)
      direction(a, neighborhood);
    for (auto &a : neighborhood) {
      if (!frame.inside(a.pt, 4.2))
        continue;
      bool h = polar(a.type) || a.type == M;
      double radius =
          h ? (a.type == M ? 2.27 : 2.91) : info[a.type].radius + 1.94;
      std::vector<Center> near;
      for (const auto &b : neighborhood)
        if ((a.pt - b.pt).norm2() < sq(radius + 7.21))
          near.push_back(b);
      auto test = [&](Vec dir) {
        if (h && preference(a, dir) < .15)
          return;
        auto pt = a.pt + dir * radius;
        if (frame.inside(pt))
          probe(list, near, pt, h);
      };
      if (a.out.norm2() > .5)
        test(a.out);
      for (auto dir : directions)
        test(dir);
    }
    std::sort(list.begin(), list.end(), [](const auto &a, const auto &b) {
      if (a.strength != b.strength)
        return a.strength > b.strength;
      if (a.category != b.category)
        return a.category < b.category;
      if (a.pt.x != b.pt.x)
        return a.pt.x < b.pt.x;
      if (a.pt.y != b.pt.y)
        return a.pt.y < b.pt.y;
      return a.pt.z < b.pt.z;
    });
  }
  // Different chemistry can be favorable at the same site. Suppression is
  // within a probe type, never between chemically different probes.
  std::array<std::vector<Vec>, Probes> used;
  std::vector<double> result;
  for (const auto &p : list) {
    auto &sites = used[p.category];
    if (sites.size() >= 48 ||
        std::any_of(sites.begin(), sites.end(), [&](Vec v) {
          return (p.pt - v).norm2() < sq(p.category <= Aromatic ? 2.4 : 1.95);
        }))
      continue;
    sites.push_back(p.pt);
    result.insert(result.end(),
                  {p.pt.x, p.pt.y, p.pt.z, double(p.category), p.strength,
                   p.burial, p.matched, p.anchored, p.electrostatic});
  }
  py::array_t<double> out({int(result.size() / 9), 9});
  std::copy(result.begin(), result.end(), out.mutable_data());
  return out;
}

bool fits(int role, int t) {
  switch (role) {
  case Volume:
    return true;
  case Apolar:
    return info[t].nonpolar;
  case Aromatic:
    return t == Ar;
  case Donor:
    return info[t].donor;
  case Acceptor:
    return info[t].acceptor;
  case Cation:
    return t == Np;
  case Anion:
    return t == Om;
  case Chelator:
    return info[t].acceptor;
  default:
    return false;
  }
}

// Each site gets at most one credit even if several query atoms match.
// A competing orientation may occupy precisely the same volume while
// bringing the wrong atom into a favorable polar site.
py::tuple match(Input sites, Input ligand, Input positions) {
  require(sites.ndim() == 2 && sites.shape(1) == 9 &&
              sites.shape(0) <= 48 * Probes && ligand.ndim() == 2 &&
              ligand.shape(1) == 4 && ligand.shape(0) >= 1 &&
              positions.ndim() == 3 && positions.shape(1) == ligand.shape(0) &&
              positions.shape(2) == 3 && positions.shape(0) >= 1,
          "Inconsistent pose array");
  valid(sites);
  valid(ligand);
  valid(positions);
  int n = int(ligand.shape(0)), m = int(positions.shape(0)),
      l = int(sites.shape(0));
  std::vector<int> atoms;
  for (int j = 0; j < n; j++)
    atoms.push_back(kind(ligand.data()[4 * j + 3]));
  py::array_t<float> output({m, Probes * width});
  py::array_t<float> contact({m, l});
  auto *data = output.mutable_data(), *prob = contact.mutable_data();
  std::fill_n(data, m * Probes * width, 0.f);
  for (int c = 0; c < l; ++c) {
    const double *a = sites.data() + 9 * c;
    int role = kind(a[3]);
    require(role < Probes && a[4] >= 0 && a[5] >= 0 && a[5] <= 1. && a[6] >= 0,
            "Bad site");
    double w = a[4];
    double scale = role <= Aromatic ? 1.16 : .88;
    Vec center = vec(a);
    for (int i = 0; i < m; i++) {
      double full = 36, compatible = 36;
      for (int j = 0; j < n; j++) {
        double d = (vec(positions.data() + 3 * (i * n + j)) - center).norm2();
        if (d < full)
          full = d;
        if (d < compatible && fits(role, atoms[j]))
          compatible = d;
      }
      if (full >= sq(4.8)) {
        prob[i * l + c] = 0;
        continue;
      }
      const double occ = std::exp(-.5 * full / sq(scale));
      const double f = std::exp(-.5 * compatible / sq(scale));
      const double deficit = occ - f;
      double tight = f * f, coverage = w * f;
      prob[i * l + c] = float(f);
      auto *b = data + (i * Probes + role) * width;
      b[0] += float(w * occ);
      b[1] += float(coverage);
      b[2] += float(w * tight);
      b[3] += float(coverage * a[5]);
      b[4] += float(w * deficit * a[5]);
      b[5] += float(w * std::min(1., a[7]) * f);
      b[6] += float(coverage * std::min(2., a[6]));
      b[7] += float(coverage * clip(a[8], -1., 1.));
      b[8] = std::max(b[8], float(coverage));
      b[9] = std::max(b[9], float(w * deficit));
    }
  }
  return py::make_tuple(output, contact);
}
} // namespace
PYBIND11_MODULE(_sextant, m) {
  m.def("scan", &scan);
  m.def("match", &match);
}
