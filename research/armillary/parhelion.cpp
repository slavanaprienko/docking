// Parhelion. Local contact observations for one atom at a time.
// This function measures placements, and has no access to the target.
#include "../../docking/tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
namespace {
using namespace rill;
using Mat = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int width = 128;
constexpr int partners[] = {0, 1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 2, 9, 9, 10, 4, 9};
static_assert(sizeof(partners) / sizeof(int) == Count);

int kind(double v) {
  require(v >= 0 && v < Count && v == std::floor(v), "Nonchemical type");
  return int(v);
}
Vec point(const double *p) { return {p[0], p[1], p[2]}; }
double bell(double d, double scale) { return std::exp(-0.5 * sq(d / scale)); }
double smooth(double c) { return clip((c + .1) / .95, 0., 1.); }

struct Neighbor {
  Vec xyz, dir;
  int type, role;
  double backbone, hetero;
};

vector<Neighbor> environment(const Mat &protein) {
  vector<Neighbor> atoms;
  for (int i = 0; i < protein.shape(0); ++i) {
    auto p = protein.data() + 8 * i;
    int t = kind(p[3]), r = partners[t];
    if (t == O && p[5])
      r = 11;
    if (t == NH && p[5])
      r = 3;
    require((p[5] == 0 || p[5] == 1) && (p[7] == 0 || p[7] == 1),
            "Bad protein flags");
    atoms.push_back({point(p), {}, t, r, p[5], p[7]});
  }
  // A local outward direction is a proxy for polar geometry. Use a single
  // residue for the neighbor estimate to avoid counting nearby waters or ions.
  for (size_t i = 0; i < atoms.size(); ++i) {
    auto &a = atoms[i];
    if (!polar(a.type))
      continue;
    for (size_t j = 0; j < atoms.size(); ++j) {
      if (i == j || protein.data()[8 * i + 6] != protein.data()[8 * j + 6] ||
          atoms[j].type == M)
        continue;
      Vec axis = a.xyz - atoms[j].xyz;
      if (axis.norm2() > sq(.75) && axis.norm2() < sq(1.88))
        a.dir += axis.unit();
    }
    a.dir = a.dir.unit();
  }
  return atoms;
}

struct PolarCompetition {
  int owner = -1;
  double best = 0, second = 0;
  void put(int index, double strength) {
    if (strength > best) {
      second = best;
      best = strength;
      owner = index;
    } else
      second = std::max(strength, second);
  }
  double other(int index) const { return owner == index ? second : best; }
};
struct Bonds {
  int atom, partner;
  double value, alignment;
};

void one(float *dst, const vector<Neighbor> &atoms, const Ids &ligand,
         const Graph &edges, const Points &positions) {
  vector<PolarCompetition> occupied(atoms.size());
  vector<Bonds> bonds;
  const int n = int(ligand.size());
  for (int i = 0; i < n; ++i) {
    auto f = dst + size_t(i) * width;
    const Vec a = positions[i];
    const Vec out = outward(positions, i, edges[i]);
    const int k = ligand[i];
    const bool pol = polar(k);
    double low = 3.5, total = 0, close = 0, broad = 0, clash = 0, peak = 0,
           matched = 0, aligned = 0, metal = 0;
    double bestAngle = 0, partner = 0, unmatched = 0, likelike = 0, oil = 0,
           wat = 0, ionic = 0, pos = 0, neg = 0;
    double bk = 0, bkhb = 0, co = 0, aryl = 0, neighbor = 0, inner = 0,
           other = 0, outer = 0;
    double tip = 0, stem = 0, skirt = 0, front = 0, side = 0, back = 0;
    Vec shape{}, torque{}, solvent{}, push{}, balance{};
    for (int j = 0; j < n; ++j)
      if (i != j) {
        Vec diff = positions[j] - a;
        double d = diff.norm();
        if (d < .0001 || d >= 7.0)
          continue;
        double w = std::max(0., 1. - d / 7.0);
        inner += w;
        balance += diff * (w / d);
        if (d > 2.5 && hydrogen(k, ligand[j]))
          other += bell(d - 2.85, .45);
      }
    for (int j = 0; j < int(atoms.size()); ++j) {
      const auto &b = atoms[j];
      Vec axis = b.xyz - a;
      const double dd = axis.norm2();
      if (dd >= sq(8.5))
        continue;
      const double d = std::sqrt(std::max(1.e-8, dd));
      axis = axis * (1. / d);
      const int r = b.type;
      const double gap = d - opt(k, r);
      const double c = clip(out.dot(axis), -1, 1);
      const double c2 = clip(-b.dir.dot(axis), -1, 1);
      const double loc = bell(gap, .58), wide = bell(gap, 1.35);
      const double water = std::max(0., 1. - d / 6.5);
      const int start = 5 * b.role;
      f[start] += float(bell(gap + .55, .34));
      f[start + 1] += float(bell(gap - .05, .37));
      f[start + 2] += float(bell(gap - .82, .55));
      f[start + 3] += float(bell(gap - 1.7, .7));
      f[start + 4] += float(bell(gap - 3., .8));
      f[60 + b.role] += float(c * wide);
      low = std::min(low, gap);
      total += loc;
      broad += wide;
      close += water;
      peak = std::max(peak, loc);
      clash += sq(positive(-.25 - gap));
      solvent += axis * water;
      shape += axis * loc;
      torque += axis.cross(out) * loc;
      push += axis * (loc * gap);
      bk += loc * b.backbone;
      co += loc * b.hetero;
      aryl += double(r == Ar) * loc;
      oil += info[r].nonpolar * loc;
      auto q = info[r].q;
      pos += positive(q) / (1. + dd);
      neg += positive(-q) / (1. + dd);
      ionic -= q * info[k].q / (1. + dd);
      wat += polar(r) * water;
      tip += positive(c) * loc;
      stem += positive(-c) * loc;
      skirt += (1. - std::abs(c)) * loc;
      front += positive(c) * wide;
      side += (1. - std::abs(c)) * wide;
      back += positive(-c) * wide;
      if (r == M) {
        metal = std::max(metal, loc);
      }
      bool hb = hydrogen(k, r) || (info[k].acceptor && r == M);
      if (hb) {
        double v = bell(gap, .40);
        // Do not assign a specific hydrogen on a rotatable hydroxyl.
        double x = out.norm2() > .25 ? smooth(c) : .75;
        double y = b.dir.norm2() > .25 ? smooth(c2) : .75;
        if (k == OH || k == NHx)
          x = bell(c - .52, .45);
        if (r == OH || r == NHx)
          y = bell(c2 - .52, .45);
        double u = v * std::sqrt(x * y);
        matched = std::max(matched, v);
        aligned = std::max(aligned, u);
        bkhb += b.backbone * u;
        bestAngle = std::max(bestAngle, wide * x * y);
        partner += v;
        neighbor += u;
        if (v > 1.e-4) {
          bonds.push_back({i, j, v, u});
          occupied[j].put(i, u);
        }
      }
      if (pol && polar(r) && !hb)
        likelike += loc;
      if (pol && !hb)
        unmatched += loc;
      outer += positive(c) * water;
    }
    double burial = 1. - std::exp(-.26 * close);
    double buried = 1. - std::exp(-.4 * inner);
    double denom = 1. / (.01 + total);
    // Remaining four slots record competition at the same receptor partner.
    const double v[] = {low,
                        clash,
                        total,
                        peak,
                        broad,
                        close,
                        burial,
                        burial * burial,
                        matched,
                        aligned,
                        partner,
                        neighbor,
                        partner - matched,
                        neighbor - aligned,
                        bkhb,
                        metal,
                        bestAngle,
                        likelike,
                        unmatched,
                        wat,
                        oil,
                        aryl,
                        ionic,
                        pos,
                        neg,
                        bk,
                        co,
                        tip,
                        stem,
                        skirt,
                        front,
                        side,
                        back,
                        outer,
                        shape.norm(),
                        shape.norm() * denom,
                        torque.norm(),
                        push.norm(),
                        solvent.norm(),
                        shape.dot(out),
                        solvent.dot(out),
                        solvent.dot(balance.unit()),
                        (1. - aligned) * burial,
                        burial * aligned,
                        inner,
                        buried,
                        other,
                        buried * burial,
                        burial * (1. - buried),
                        burial * (1. - matched),
                        oil * denom,
                        matched * denom};
    static_assert(sizeof(v) / sizeof(double) == width - 76);
    for (int j = 0; j < width - 76; ++j)
      f[72 + j] = float(v[j]);
  }
  for (auto b : bonds) {
    float *f = dst + b.atom * width;
    double opponent = occupied[b.partner].other(b.atom);
    f[124] += float(b.value * opponent);
    f[125] += float(std::min(b.alignment, opponent));
    f[126] += float(positive(b.alignment - opponent));
    f[127] = std::max(f[127], float(b.alignment * (1. - opponent)));
  }
}

py::array_t<float> measure(Mat protein, Mat ligand, const Graph &edges,
                           Mat poses) {
  require(protein.ndim() == 2 && protein.shape(1) == 8 &&
              protein.shape(0) > 0 && protein.shape(0) <= 100000 &&
              ligand.ndim() == 2 && ligand.shape(1) == 4 &&
              ligand.shape(0) >= 3 && ligand.shape(0) <= 160 &&
              poses.ndim() == 3 && poses.shape(0) > 0 &&
              poses.shape(0) <= 128 && poses.shape(1) == ligand.shape(0) &&
              poses.shape(2) == 3 && int(edges.size()) == ligand.shape(0),
          "Invalid local shapes");
  for (auto p : {&protein, &ligand, &poses})
    require(std::all_of(p->data(), p->data() + p->size(),
                        [](double x) { return std::isfinite(x); }),
            "Nonfinite atom");
  int n = int(ligand.shape(0)), m = int(poses.shape(0));
  vector<Neighbor> atoms = environment(protein);
  Ids types;
  Points pos(n);
  for (int i = 0; i < n; ++i) {
    types.push_back(kind(ligand.data()[4 * i + 3]));
    require(!edges[i].empty(), "Missing bonds");
    for (auto j : edges[i])
      require(j >= 0 && j < n && j != i, "Bad bond");
  }
  py::array_t<float> result({m, n, width});
  std::fill(result.mutable_data(), result.mutable_data() + result.size(), 0.f);
  for (int a = 0; a < m; ++a) {
    for (int i = 0; i < n; ++i)
      pos[i] = point(poses.data() + 3 * (a * n + i));
    one(result.mutable_data() + a * n * width, atoms, types, edges, pos);
  }
  return result;
}
} // namespace
PYBIND11_MODULE(_parhelion, m) { m.def("measure", &measure); }
