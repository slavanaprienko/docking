// Trellis. Enclosure, competition for polar sites and support for a buried
// ligand core. Each prediction uses one receptor, one query, and its box.
#include "../tributary/native/field.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
namespace py = pybind11;
namespace trellis {
using namespace rill;
using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Feature = std::array<double, 84>;
const vector<std::string> names = {"cage.wall",
                                   "cage.opposed",
                                   "cage.solid",
                                   "cage.surrounded",
                                   "cage.oil_wall",
                                   "cage.oil_opposed",
                                   "cage.oil_solid",
                                   "cage.oil_surrounded",
                                   "cage.nonpolar",
                                   "cage.ring",
                                   "cage.hydrophobe",
                                   "cage.best",
                                   "cage.sandwich",
                                   "cage.closed_polar",
                                   "cage.crowded",
                                   "cage.protected",
                                   "bond.raw",
                                   "bond.unsaturated",
                                   "bond.competing",
                                   "bond.buried",
                                   "bond.oily",
                                   "bond.backbone",
                                   "bond.strong",
                                   "bond.peak",
                                   "bond.crowded",
                                   "bond.donor",
                                   "bond.acceptor",
                                   "bond.ion",
                                   "bond.metal",
                                   "bond.unsatisfied",
                                   "bond.satisfied",
                                   "bond.shortfall",
                                   "brace.distinct",
                                   "brace.same_residue",
                                   "brace.shared",
                                   "brace.separated",
                                   "brace.opposed",
                                   "brace.span",
                                   "brace.diverse",
                                   "brace.aligned",
                                   "brace.backbone",
                                   "brace.exchange",
                                   "brace.enclosed",
                                   "brace.buried",
                                   "brace.best",
                                   "brace.best_span",
                                   "brace.best_opposed",
                                   "brace.salt",
                                   "chain.anchors",
                                   "chain.anchor_pair",
                                   "chain.gradient",
                                   "chain.oil_gradient",
                                   "chain.polar_gradient",
                                   "chain.mismatch",
                                   "chain.to_solvent",
                                   "chain.to_core",
                                   "chain.tip",
                                   "chain.tip_nonpolar",
                                   "chain.tip_polar",
                                   "chain.tip_aromatic",
                                   "chain.split",
                                   "chain.free_end",
                                   "chain.clamped",
                                   "chain.hanging",
                                   "placement.buried",
                                   "placement.matched",
                                   "placement.polar",
                                   "placement.nonpolar",
                                   "placement.aromatic",
                                   "placement.exposed",
                                   "placement.core_gap",
                                   "placement.core_shift",
                                   "placement.lever",
                                   "placement.separation",
                                   "placement.exposed_charge",
                                   "placement.tail",
                                   "placement.near",
                                   "placement.inner",
                                   "placement.balanced",
                                   "placement.outer",
                                   "placement.entire",
                                   "placement.shape",
                                   "placement.hydrophobic",
                                   "placement.charge"};
vector<std::string> labels() {
    require(names.size() == Feature{}.size(), "Changed physical terms");
    return names;
}

struct Moment {
    double w = 0., xx = 0., yy = 0., zz = 0., xy = 0., xz = 0., yz = 0.;
    Vec z{};
    void add(double a, Vec u) {
        z += u * a;
        w += a;
        xx += a * u.x * u.x;
        yy += a * u.y * u.y;
        zz += a * u.z * u.z;
        xy += a * u.x * u.y;
        xz += a * u.x * u.z;
        yz += a * u.y * u.z;
    }
    // The first moment measures imbalance. The Gram determinant requires
    // support along three independent directions. No laboratory axes enter.
    double opposing() const { return positive(w - z.norm()); }
    double solid() const {
        double det = xx * yy * zz + 2. * xy * xz * yz - xx * yz * yz - yy * xz * xz - zz * xy * xy;
        return 27. * positive(det) / std::pow(1. + w, 3.);
    }
    double spread() const {
        return positive(w * w - xx * xx - yy * yy - zz * zz - 2. * (xy * xy + yz * yz + xz * xz)) /
               sq(1. + w);
    }
    double cover() const { return 1. - std::exp(-.45 * w); }
    double wrap() const { return 1. - std::exp(-.85 * opposing()); }
};
struct Center {
    Vec p{};
    double w = 0.;
    void add(Vec v, double a) {
        w += a;
        p += v * a;
    }
    Vec centroid(Vec fallback) const { return (p + fallback * .4) * (1. / (.4 + w)); }
};
struct Type {
    int k, h;
    bool donor, accept;
    double q;
    bool polar() const { return donor || accept; }
    bool oil() const { return info[k].nonpolar; }
};
struct Group {
    Moment wall, oil;
    double occupied = 0., good = 0., crowded = 0., anchor = 0.;
};
struct Pair {
    int a, b;
    double value;
    Vec dir;
    bool ld;
};
double angle(Vec out, Vec toward, int degree) {
    if (degree == 0 || out.norm2() < .1)
        return .7;
    double c = out.dot(toward);
    return degree == 1 ? std::exp(-1.8 * sq(positive(.45 - c))) : std::exp(-2.6 * positive(1. - c));
}
double capacity(const Type &a) {
    if (a.k == Om)
        return 2.;
    return a.donor && a.h > 1 ? 2. : 1.;
}
double capacity(const Atom &b) {
    if (b.kind == M)
        return 3.;
    return b.kind == Om || (b.degree == 1 && (b.kind == Np || b.kind == NH)) ? 2. : 1.;
}
Feature describe(const Site &s, const vector<Type> &ligand, const Graph &edges, const Graph &hinges,
                 const Points &x) {
    Feature v{};
    const int n = int(x.size());
    vector<Group> rows(n);
    vector<double> demand(s.protein.size(), 0.);
    vector<Pair> pairs;
    for (int i = 0; i < n; ++i) {
        const Type a = ligand[i];
        auto &g = rows[i];
        Vec dir = outward(x, i, edges[i]);
        for (int j : s.nearby(x[i])) {
            const Atom &b = s.protein[j];
            const auto &k = info[b.kind];
            Vec t = b.xyz - x[i];
            if (t.norm2() > sq(6.8))
                continue;
            double d = std::sqrt(std::max(1.e-10, t.norm2()));
            Vec u = t * (1. / d);
            double gap = d - opt(a.k, b.kind);
            double weight = std::exp(-.5 * sq((gap - .32) / .94));
            g.wall.add(weight, u);
            if (k.nonpolar)
                g.oil.add(weight, u);
            g.crowded += sq(positive(-gap - .22));
            if (d >= 4.2)
                continue;
            bool metal = b.kind == M && a.accept;
            bool ld = a.donor && k.acceptor;
            if (!metal && !ld && !(k.donor && a.accept))
                continue;
            double length = metal ? 2.25 : (a.k == OH && b.kind == O ? 2.73 : 2.89);
            double q = std::exp(-.5 * sq((d - length) / .38)) * angle(dir, u, int(edges[i].size()));
            if (!metal)
                q *= angle(b.direction, u * (-1.), b.degree);
            if (q < .004)
                continue;
            demand[j] += q;
            g.occupied += q;
            pairs.push_back({i, j, q, u, ld});
        }
        v[0] += g.wall.cover();
        v[1] += g.wall.wrap();
        v[2] += g.wall.solid();
        v[3] += g.wall.spread();
        v[4] += g.oil.cover();
        v[5] += g.oil.wrap();
        v[6] += g.oil.solid();
        v[7] += g.oil.spread();
        v[8] += a.oil() * g.wall.wrap();
        v[9] += (a.k == Ar) * g.oil.wrap();
        v[10] += a.oil() * g.oil.wrap();
        v[11] = std::max(v[11], a.oil() * g.oil.wrap());
        v[12] += a.oil() * g.oil.wrap() * (1. - g.oil.spread());
        v[13] += a.polar() * g.oil.wrap();
        v[14] += g.crowded * g.wall.wrap();
        v[15] += g.wall.wrap() * (1. - g.oil.cover());
    }
    // Fractional contact assignment. Divide by the more heavily subscribed
    // endpoint. The total amount assigned at either end cannot exceed its
    // capacity. This approximation is continuous and independent of pair order.
    for (auto &e : pairs) {
        auto &g = rows[e.a];
        const auto &a = ligand[e.a];
        const auto &b = s.protein[e.b];
        double q = e.value / std::max({1., g.occupied / capacity(a), demand[e.b] / capacity(b)});
        g.good += q;
        v[16] += e.value;
        v[17] += q;
        v[18] += e.value - q;
        v[19] += q * g.wall.wrap();
        v[20] += q * g.oil.wrap();
        v[21] += q * b.backbone;
        v[22] += q * q;
        v[23] = std::max(v[23], q);
        v[24] += q * g.crowded;
        v[25] += q * e.ld;
        v[26] += q * (!e.ld);
        v[27] -= q * a.q * info[b.kind].q;
        v[28] += q * (b.kind == M);
        e.value = q;
    }
    for (size_t i = 0; i < pairs.size(); ++i)
        for (size_t j = 0; j < i; ++j) {
            auto &e = pairs[i];
            auto &f = pairs[j];
            double q = e.value * f.value;
            if (e.a == f.a || e.b == f.b) {
                v[34] += q;
                continue;
            }
            const auto &b = s.protein[e.b];
            const auto &d = s.protein[f.b];
            double span = (x[e.a] - x[f.a]).norm();
            double opposite = clip(.5 - .5 * e.dir.dot(f.dir), 0., 1.);
            double far = 1. - std::exp(-sq(span / 4.));
            v[32] += q * (b.id != d.id);
            v[33] += q * (b.id == d.id);
            v[35] += q * far;
            v[36] += q * opposite;
            v[37] += q * far * opposite;
            v[38] += q * (e.ld != f.ld);
            v[39] += q * (1. - opposite) * far;
            v[40] += q * b.backbone * d.backbone;
            v[41] += q * (e.ld != f.ld) * (b.id == d.id);
            v[42] += q * rows[e.a].oil.wrap() * rows[f.a].oil.wrap();
            v[43] += q * rows[e.a].wall.wrap() * rows[f.a].wall.wrap();
            v[44] = std::max(v[44], q);
            v[45] = std::max(v[45], q * far);
            v[46] = std::max(v[46], q * opposite);
            v[47] += q * (std::abs(info[b.kind].q) + std::abs(info[d.kind].q));
        }
    Center c[6];
    const Vec center = mean(x);
    const Vec delta = center - s.center;
    double total = 0., exposure = 0., nonpolar = 0., charge = 0.;
    for (int i = 0; i < n; ++i) {
        const auto &a = ligand[i];
        auto &g = rows[i];
        double sat = 1. - std::exp(-1.6 * g.good);
        double enclosed = g.wall.wrap(), cov = g.wall.cover(), open = 1. - cov;
        double oil = g.oil.wrap();
        double anchor = a.polar() ? sat : oil;
        if (a.polar()) {
            v[29] += enclosed * (1. - sat);
            v[30] += enclosed * sat;
            v[31] = std::max(v[31], enclosed * (1. - sat));
        }
        g.anchor = .5 * anchor + .5 * enclosed;
        total += g.anchor;
        v[48] += sq(g.anchor);
        if (edges[i].size() <= 1) {
            v[56] += open;
            v[57] += a.oil() * open;
            v[58] += a.polar() * open;
            v[59] += (a.k == Ar) * open;
        }
        c[0].add(x[i], enclosed);
        c[1].add(x[i], g.anchor);
        c[2].add(x[i], sat);
        c[3].add(x[i], oil * a.oil());
        c[4].add(x[i], double(a.k == Ar));
        c[5].add(x[i], open);
        Vec b = x[i] - center;
        v[73] += open * b.norm() * a.oil();
        v[74] += open * b.norm() * std::abs(a.q);
        v[75] += open * b.dot(delta);
        v[76] += anchor * std::exp(-.125 * (x[i] - s.center).norm2());
        exposure += open;
        nonpolar += a.oil();
        charge += std::abs(a.q);
    }
    for (int i = 0; i < n; ++i)
        for (int j : edges[i])
            if (j < i) {
                double u = rows[i].anchor, w = rows[j].anchor, diff = std::abs(u - w);
                v[49] += u * w;
                v[50] += diff;
                v[51] += diff * (ligand[i].oil() && ligand[j].oil());
                v[52] += diff * (ligand[i].polar() && ligand[j].polar());
                v[53] += diff * (ligand[i].oil() != ligand[j].oil());
                for (auto [k, l] : {std::pair<int, int>(i, j), {j, i}}) {
                    double gradient = positive(rows[k].anchor - rows[l].anchor);
                    v[54] += gradient * ligand[l].polar() * ligand[k].oil();
                    v[55] += gradient * ligand[k].polar() * ligand[l].oil();
                }
            }
    for (const auto &h : hinges) {
        double covered = 0.;
        for (size_t p = 5; p < h.size(); ++p)
            covered += rows[h[p]].anchor;
        double other = positive(total - covered);
        double free = std::exp(-std::min(covered, other));
        v[60] += std::abs(covered / (h.size() - 5) - other / (n + 5 - h.size()));
        v[61] += free;
        v[62] += (1. - std::exp(-covered)) * (1. - std::exp(-other));
        v[63] += free * std::min(h.size() - 5, size_t(n + 5) - h.size());
    }
    for (int k = 0; k < 6; ++k)
        v[64 + k] = (c[k].centroid(center) - s.center).norm();
    Vec core = c[1].centroid(center) - center;
    v[70] = core.norm();
    v[71] = core.dot(delta);
    v[72] = (c[5].centroid(center) - c[0].centroid(center)).norm();
    v[77] = v[65] * v[65];
    v[78] = v[65] * total / n;
    v[79] = delta.norm() * exposure / n;
    v[80] = delta.norm() * total / n;
    v[81] = delta.norm() * std::log1p(double(n));
    v[82] = delta.norm() * nonpolar / n;
    v[83] = delta.norm() * charge / n;
    return v;
}

void check(const Matrix &a, int n) {
    require(a.ndim() == 2 && a.shape(0) > 0 && a.shape(1) == n, "Wrong matrix");
    for (py::ssize_t j = 0; j < a.size(); ++j)
        require(std::isfinite(a.data()[j]) && std::abs(a.data()[j]) < 1.e6, "Invalid value");
}
Vec point(const double *p) { return {p[0], p[1], p[2]}; }
int type(double k) {
    require(k >= 0 && k < Count && k == std::floor(k), "Unknown atom type");
    return int(k);
}
Matrix measure(const Matrix &box, const Matrix &rec, const Matrix &typed, const Graph &edges,
               const Graph &hinges, const Matrix &xyz) {
    check(box, 3);
    check(rec, 8);
    check(typed, 5);
    require(box.shape(0) == 2 && rec.shape(0) < 200000 && typed.shape(0) <= 160, "Invalid sizes");
    for (int i = 0; i < 3; ++i)
        require(box.data(1)[i] > 0 && box.data(1)[i] <= 60, "Bad box");
    int n = int(typed.shape(0));
    require(int(edges.size()) == n && xyz.ndim() == 3 && xyz.shape(0) > 0 && xyz.shape(0) < 10000 &&
                xyz.shape(1) == n && xyz.shape(2) == 3,
            "Malformed poses");
    for (const auto &row : edges)
        for (int k : row)
            require(k >= 0 && k < n, "Bad edge");
    for (const auto &h : hinges) {
        require(h.size() > 5 && h.size() < size_t(n + 5), "Bad rotor size");
        for (size_t j = 5; j < h.size(); ++j)
            require(h[j] >= 0 && h[j] < n, "Bad rotor");
    }
    vector<Atom> receptor;
    for (int i = 0; i < rec.shape(0); ++i) {
        auto p = rec.data(i);
        require(p[5] == 0. || p[5] == 1., "Invalid backbone flag");
        receptor.push_back({point(p), type(p[3]), int(p[4]), int(p[5]), int(p[6]), int(p[7])});
    }
    Site s(point(box.data()), point(box.data(1)) * .5, std::move(receptor));
    vector<Type> lig;
    for (int i = 0; i < n; ++i) {
        auto p = typed.data(i);
        lig.push_back({type(p[0]), int(p[1]), p[2] != 0., p[3] != 0., p[4]});
    }
    int m = int(xyz.shape(0));
    Matrix result({m, int(Feature{}.size())});
    Points pos(n);
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i) {
            pos[i] = point(xyz.data(j, i));
            require(pos[i].norm2() < 1.e12, "Bad coordinates");
        }
        auto row = describe(s, lig, edges, hinges, pos);
        std::copy(row.begin(), row.end(), result.mutable_data(j));
    }
    return result;
}
} // namespace trellis
PYBIND11_MODULE(_trellis, m) {
    m.def("names", &trellis::labels);
    m.def("measure", &trellis::measure);
}
