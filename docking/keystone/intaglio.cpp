// Intaglio measures which parts of the receptor surface the ligand covers.
// The protein-side quadrature is computed once per pocket. An atom can
// occlude a surface point only if it is the closest ligand at that point.
#include "../tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <unordered_map>

namespace py = pybind11;
namespace intaglio {
using namespace rill;
using Array = py::array_t<double, py::array::forcecast | py::array::c_style>;
constexpr double water = 1.40, cutoff = 8.0;
constexpr int rays = 40;
const vector<std::string> bands = {"blocked", "sealed", "rim", "touch", "facing", "compressed"};
const vector<std::string> classes = {"area",     "oil",           "aromatic", "donor",
                                     "acceptor", "unmatched",     "ion",      "charge",
                                     "backbone", "sidechain_oil", "cavity",   "cavity_polar"};
const vector<std::string> patch = {"sites",    "polar_sites",      "oil_sites",   "matched",
                                   "unpaired", "unpaired_worst",   "oil_cluster", "across",
                                   "enclosed", "covered_backbone", "buried_rim",  "clash_worst"};
vector<std::string> labels() {
    vector<std::string> out;
    for (auto &b : bands)
        for (auto &c : classes)
            out.push_back("intaglio." + b + "." + c);
    for (auto &v : patch)
        out.push_back("intaglio.patch." + v);
    return out;
}
inline double smooth(double t) {
    t = clip(t, 0., 1.);
    return t * t * (3. - 2. * t);
}
struct Site {
    Vec x;
    int k;
    double r, q;
    bool acceptor, donor, oil, main;
    Site(Vec p, int t, bool b = false)
        : x(p), k(t), r(info[t].radius), q(info[t].q), acceptor(info[t].acceptor),
          donor(info[t].donor || t == M), oil(info[t].nonpolar), main(b) {}
    bool wet() const { return acceptor || donor; }
};
using Code = std::int64_t;
Code cell(Vec p, int dx = 0, int dy = 0, int dz = 0) {
    auto axis = [](double v) { return Code(std::floor(v / cutoff)) + 200000; };
    return ((axis(p.x) + dx) << 40) + ((axis(p.y) + dy) << 20) + axis(p.z) + dz;
}
struct Cells {
    std::unordered_map<Code, Ids> bins;
    explicit Cells(const vector<Site> &v) {
        for (int j = 0; j < int(v.size()); j++)
            bins[cell(v[j].x)].push_back(j);
    }
    template <class Fn> void each(Vec x, Fn fn) const {
        for (int a = -1; a <= 1; a++)
            for (int b = -1; b <= 1; b++)
                for (int c = -1; c <= 1; c++) {
                    auto it = bins.find(cell(x, a, b, c));
                    if (it != bins.end())
                        for (int j : it->second)
                            fn(j);
                }
    }
};
struct Point {
    Vec x, u;
    double probe, w;
};
struct Wall {
    vector<Point> points;
    double area = 0, depth = 0;
};
const Points &directions() {
    static const Points pts = []() {
        Points d;
        for (int j = 0; j < rays / 2; ++j) {
            double t = (j + .5) / (rays / 2), s = std::sqrt(1. - t * t),
                   a = pi * (3. - std::sqrt(5.)) * j;
            Vec e{t, s * std::cos(a), s * std::sin(a)};
            d.push_back(e);
            d.push_back(e * (-1.));
        }
        return d;
    }();
    return pts;
}
Wall surface(const vector<Site> &rec, int index, const Cells &cells) {
    const auto &a = rec[index];
    Ids near;
    cells.each(a.x, [&](int j) {
        if (index != j && (rec[j].x - a.x).norm2() < sq(cutoff))
            near.push_back(j);
    });
    std::sort(near.begin(), near.end(), [&](int l, int r) {
        const double d = (rec[l].x - a.x).norm2(), e = (rec[r].x - a.x).norm2();
        return d == e ? l < r : d < e;
    });
    Vec x{}, y{};
    for (int j : near) {
        Vec u = (rec[j].x - a.x).unit();
        if (x.norm2() < .5)
            x = u;
        else if (x.cross(u).norm2() > 1e-6) {
            y = (u - x * x.dot(u)).unit();
            break;
        }
    }
    if (x.norm2() < .5)
        x = {1, 0, 0};
    if (y.norm2() < .5)
        y = x.cross(std::abs(x.x) < .8 ? Vec{1, 0, 0} : Vec{0, 1, 0}).unit();
    Vec z = x.cross(y);
    Wall out;
    for (auto ray : directions()) {
        Vec u = x * ray.x + y * ray.y + z * ray.z;
        for (double p : {0., water}) {
            Vec point = a.x + u * (a.r + p);
            double gap = .18;
            for (int j : near) {
                const auto &b = rec[j];
                const double d = (b.x - point).norm2(), r = b.r + p;
                if (d < sq(r + gap))
                    gap = std::sqrt(d) - r;
                if (gap <= -.18)
                    break;
            }
            if (gap <= -.18)
                continue;
            const double weight = 4. * pi * sq(a.r + p) / rays * smooth((gap + .18) / .36);
            out.points.push_back({point, u, p, weight});
            if (p > 0.)
                out.area += weight;
        }
    }
    out.depth = std::exp(-out.area / 28.);
    return out;
}
void add(Values &v, int band, const Site &a, const Site &b, double w, double depth) {
    if (w <= 0)
        return;
    auto u = v.data() + band * classes.size();
    bool donate = a.donor && b.acceptor, accept = a.acceptor && b.donor;
    u[0] += w;
    u[1] += w * (a.oil && b.oil);
    u[2] += w * (a.k == Ar && b.k == Ar);
    u[3] += w * donate;
    u[4] += w * accept;
    u[5] += w * (a.wet() && !accept && !donate);
    u[6] += w * (std::abs(a.q) > .45);
    u[7] -= w * a.q * b.q;
    u[8] += w * a.main;
    u[9] += w * (!a.main && a.oil);
    u[10] += w * depth;
    u[11] += w * depth * a.wet();
}
void evaluate(Values &v, const Site &a, const Wall &wall, const vector<Site> &lig, const Ids &ids) {
    double cover = 0, match = 0, touch = 0, crush = 0;
    Vec blocking{};
    for (const auto &dot : wall.points) {
        double gap = 1.05;
        int which = -1;
        for (int j : ids) {
            const auto &b = lig[j];
            const double r = b.r + dot.probe;
            if (gap + r <= 0)
                continue;
            const double d = (dot.x - b.x).norm2();
            if (d < sq(gap + r)) {
                gap = std::sqrt(d) - r;
                which = j;
            }
        }
        if (which < 0)
            continue;
        const auto &b = lig[which];
        if (dot.probe > 0) {
            const double w = dot.w * smooth((.22 - gap) / .44);
            cover += w;
            blocking += dot.u * w;
            add(v, 0, a, b, w, wall.depth);
            add(v, 1, a, b, dot.w * smooth((-.18 - gap) / 1.05), wall.depth);
            add(v, 2, a, b, dot.w * std::max(0., 1. - std::abs(gap) / .84), wall.depth);
        } else {
            bool hb = (a.donor && b.acceptor) || (a.acceptor && b.donor);
            if (hb)
                gap += a.r + b.r - (a.k == M ? 2.23 : 2.88);
            const double close = dot.w * std::exp(-.5 * sq((gap - .10) / .38));
            const double face = close * std::max(0., (b.x - dot.x).unit().dot(dot.u));
            const double stress = dot.w * sq(std::max(0., -gap - .08));
            touch += face;
            crush += stress;
            match += face * hb;
            add(v, 3, a, b, close, wall.depth);
            add(v, 4, a, b, face, wall.depth);
            add(v, 5, a, b, stress, wall.depth);
        }
    }
    const double frac = cover / (wall.area + 2.),
                 unpaired = cover * a.wet() * std::exp(-match / 1.6);
    double *q = v.data() + classes.size() * bands.size();
    q[0] += frac;
    q[1] += frac * a.wet();
    q[2] += frac * a.oil;
    q[3] += 1. - std::exp(-match / 1.6);
    q[4] += unpaired;
    q[5] = std::max(q[5], unpaired);
    q[6] += a.oil * frac * cover;
    q[7] += blocking.norm();
    q[8] += frac * touch;
    q[9] += frac * a.main;
    q[10] += frac * std::max(0., wall.area - cover);
    q[11] = std::max(q[11], crush);
}
Array measure(const Array &protein, const Array &types, const Array &xyz) {
    require(protein.ndim() == 2 && protein.shape(1) == 8 && protein.shape(0) > 0 &&
                protein.shape(0) < 200000,
            "Bad receptor");
    require(types.ndim() == 2 && types.shape(1) == 5 && types.shape(0) > 0 && types.shape(0) <= 160,
            "Bad ligand");
    require(xyz.ndim() == 3 && xyz.shape(1) == types.shape(0) && xyz.shape(2) == 3 &&
                xyz.shape(0) > 0 && xyz.shape(0) < 10000,
            "Bad poses");
    auto r = protein.unchecked<2>(), t = types.unchecked<2>();
    auto x = xyz.unchecked<3>();
    vector<Site> rec, lig;
    for (int i = 0; i < r.shape(0); i++) {
        for (int j = 0; j < 8; j++)
            require(std::abs(r(i, j)) < 1e6, "Nonfinite receptor");
        int k = int(r(i, 3));
        require(k == r(i, 3) && 0 <= k && k < Count, "Bad receptor category");
        rec.emplace_back(Vec{r(i, 0), r(i, 1), r(i, 2)}, k, r(i, 5) != 0);
    }
    for (int i = 0; i < t.shape(0); i++) {
        for (int j = 0; j < 5; j++)
            require(std::abs(t(i, j)) < 1e6, "Nonfinite types");
        int k = int(t(i, 0));
        require(k == t(i, 0) && 0 <= k && k < Count, "Bad ligand category");
        lig.emplace_back(Vec{}, k);
        lig.back().donor = t(i, 2) != 0;
        lig.back().acceptor = t(i, 3) != 0;
        lig.back().q = t(i, 4);
    }
    const Cells grid(rec);
    vector<Wall> walls(rec.size());
    vector<Ids> around(rec.size());
    vector<char> ready(rec.size(), false);
    const int width = int(labels().size());
    Array result({int(x.shape(0)), width});
    auto dest = result.mutable_unchecked<2>();
    for (int m = 0; m < x.shape(0); ++m) {
        Ids active;
        for (int i = 0; i < int(lig.size()); i++) {
            Vec p{x(m, i, 0), x(m, i, 1), x(m, i, 2)};
            require(p.norm2() < 1.e12, "Bad coordinates");
            lig[i].x = p;
            grid.each(p, [&](int j) {
                if ((rec[j].x - p).norm2() > sq(rec[j].r + lig[i].r + 2. * water + .85))
                    return;
                if (!ready[j]) {
                    walls[j] = surface(rec, j, grid);
                    ready[j] = true;
                }
                if (walls[j].points.empty())
                    return;
                if (around[j].empty())
                    active.push_back(j);
                around[j].push_back(i);
            });
        }
        std::sort(active.begin(), active.end());
        Values v(width);
        for (int j : active) {
            evaluate(v, rec[j], walls[j], lig, around[j]);
            around[j].clear();
        }
        for (int j = 0; j < width; ++j)
            dest(m, j) = v[j];
    }
    return result;
}
} // namespace intaglio
PYBIND11_MODULE(_intaglio, m) {
    m.doc() = "Integrate receptor surface occupancy and contact orientation";
    m.def("measure", &intaglio::measure);
    m.def("names", &intaglio::labels);
}
