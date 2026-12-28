// Pellicle: estimate contact areas by integrating outward from ligand atoms.
// No trained coefficients here. Only coordinates of the supplied pose and
// receptor contribute to the features. Use an atom-local frame for quadrature.
#include "../tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>

namespace py = pybind11;
namespace skin {
using namespace rill;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

constexpr int Rays = 44;
constexpr double Probe = 1.40;
const vector<std::string> faces = {
    "all",         "oil",      "ligand_oil", "protein_oil",    "aromatic", "acceptor", "donor",
    "unsatisfied", "conflict", "ionic",      "aligned_charge", "backbone", "hetero",   "polar_oil"};
const vector<std::string> bands = {"facing", "pressed", "near", "gap",
                                   "tight",  "dry",     "wet",  "rim"};
const vector<std::string> patches = {"accessible",
                                     "accessible_carbon",
                                     "accessible_polar",
                                     "buried",
                                     "buried_carbon",
                                     "buried_polar",
                                     "screened_donor",
                                     "screened_acceptor",
                                     "surface_patch",
                                     "surface_vector",
                                     "seal",
                                     "worst_seal",
                                     "edge",
                                     "worst_exposure",
                                     "packing",
                                     "worst_pressure",
                                     "frustrated",
                                     "worst_frustrated",
                                     "satisfied",
                                     "mixed",
                                     "ionic_patch",
                                     "exposed_tip",
                                     "buried_tip",
                                     "across_bond",
                                     "across_oil",
                                     "across_polar",
                                     "sharp",
                                     "dry_area",
                                     "ordered",
                                     "cooperative",
                                     "polar_scatter",
                                     "carbon_scatter"};
inline double ramp(double t) {
    t = clip(t, 0., 1.);
    return t * t * (3. - 2. * t);
}

struct Site {
    Vec p;
    double r, q;
    int k;
    bool oil, donor, acceptor, main, het;
    Site(Vec pos, int kind, bool backbone = false, bool cofactor = false)
        : p(pos), r(info[kind].radius), q(info[kind].q), k(kind), oil(info[kind].nonpolar),
          donor(info[kind].donor), acceptor(info[kind].acceptor), main(backbone), het(cofactor) {}
    bool pol() const { return donor || acceptor; }
};

struct Basis {
    Vec e, f, g;
    Basis(const vector<Site> &atoms, const vector<Site> &rec, const Ids &connected, int i) {
        const Vec p = atoms[i].p;
        auto take = [&](Vec v) {
            if (e.norm2() < .5) {
                if (v.norm2() > 1e-6)
                    e = v.unit();
            } else if (f.norm2() < .5) {
                v -= e * e.dot(v);
                if (v.norm2() > 1e-4)
                    f = v.unit();
            }
        };
        for (int j : connected)
            take(atoms[j].p - p);
        for (const auto &a : atoms) {
            if (f.norm2() > .5)
                break;
            take(a.p - p);
        }
        // Linear ligands have no intrinsic azimuth. A receptor direction
        // fixes it. A fully collinear scene is independent of azimuth.
        if (f.norm2() < .5)
            for (const auto &b : rec) {
                take(b.p - p);
                if (f.norm2() > .5)
                    break;
            }
        if (e.norm2() < .5)
            e = {1., 0., 0.};
        if (f.norm2() < .5)
            take(std::abs(e.x) < .8 ? Vec{1., 0., 0.} : Vec{0., 1., 0.});
        g = e.cross(f);
    }
    Vec apply(Vec u) const { return e * u.x + f * u.y + g * u.z; }
};

const std::array<Vec, Rays> &directions() {
    static const auto points = []() {
        std::array<Vec, Rays> out{};
        for (int j = 0; j < Rays / 2; ++j) {
            double c = (j + .5) / (Rays / 2), s = std::sqrt(1. - c * c),
                   a = j * pi * (3. - std::sqrt(5.));
            out[j] = {c, s * std::cos(a), s * std::sin(a)};
            out[j + Rays / 2] = out[j] * (-1.);
        }
        return out;
    }();
    return points;
}

struct Neighbor {
    Vec offset;
    const Site *atom;
};
struct Closest {
    double gap = 2.5;
    const Neighbor *hit = nullptr;
    double facing = 0.;
};
Closest nearest(const vector<Neighbor> &others, Vec u, double radius, double probe, double limit) {
    const Vec start = u * (radius + probe);
    Closest v;
    v.gap = limit;
    for (const auto &b : others) {
        Vec delta = b.offset - start;
        double r = b.atom->r + probe;
        if (r + v.gap <= 0)
            continue;
        double d2 = delta.norm2();
        if (d2 < sq(r + v.gap)) {
            double d = std::sqrt(d2);
            v.hit = &b;
            v.gap = d - r;
            v.facing = clip(delta.dot(u) / std::max(1.e-8, d), -1., 1.);
        }
    }
    return v;
}

struct Segment {
    double area = 0, open = 0, buried = 0, match = 0, stress = 0, touch = 0, salt = 0, dry = 0;
    Vec vector{}, ordered{};
};

void add(Values &v, int band, const Site &a, const Site &b, double w) {
    if (w <= 0.)
        return;
    const bool accept = a.acceptor && (b.donor || b.k == M);
    const bool donate = a.donor && b.acceptor;
    const bool agree = accept || donate;
    double *x = v.data() + band * faces.size();
    x[0] += w;
    x[1] += w * (a.oil && b.oil);
    x[2] += w * a.oil;
    x[3] += w * b.oil;
    x[4] += w * (a.k == Ar && b.k == Ar);
    x[5] += w * accept;
    x[6] += w * donate;
    x[7] += w * (a.pol() && !agree);
    x[8] += w * (a.pol() && b.pol() && !agree);
    x[9] += w * (std::abs(b.q) > .45);
    x[10] -= w * a.q * b.q;
    x[11] += w * b.main;
    x[12] += w * b.het;
    x[13] += w * ((a.pol() && b.oil) || (b.pol() && a.oil));
}

void integrate(Values &v, Segment &piece, const Site &a, const vector<Neighbor> &self,
               const vector<Neighbor> &wall, Vec u, double probe) {
    const double r = a.r + probe;
    const double space = nearest(self, u, a.r, probe, .15).gap;
    const double area = 4 * pi * r * r / Rays * ramp((space + .15) / .30);
    if (area < 1.e-8)
        return;
    const auto hit = nearest(wall, u, a.r, probe, 2.40);
    if (probe > 0.) {
        piece.area += area;
        const double blocked = area * ramp((.20 - hit.gap) / .40);
        piece.open += area - blocked;
        piece.buried += blocked;
        piece.vector += u * blocked;
        if (hit.hit) {
            const auto &b = *hit.hit->atom;
            const double dry = area * ramp((-hit.gap - .2) / 1.);
            piece.dry += dry;
            add(v, 5, a, b, dry);
            add(v, 6, a, b, blocked - dry);
            add(v, 7, a, b, area * positive(1. - std::abs(hit.gap) / .8));
        }
    } else if (hit.hit) {
        const auto &b = *hit.hit->atom;
        bool paired = (a.acceptor && (b.donor || b.k == M)) || (a.donor && b.acceptor);
        const double gap = hit.gap + (paired ? a.r + b.r - (b.k == M ? 2.23 : 2.88) : 0.);
        const double tight = area * std::exp(-.5 * sq((gap - .12) / .42));
        const double facing = tight * positive(hit.facing);
        const double stress = area * sq(positive(-gap - .1));
        piece.touch += tight;
        piece.ordered += u * facing;
        piece.stress += stress;
        piece.salt -= tight * a.q * b.q;
        if (paired)
            piece.match += facing;
        add(v, 0, a, b, facing);
        add(v, 1, a, b, stress);
        add(v, 2, a, b, area * std::exp(-.5 * sq((gap - .65) / .60)));
        add(v, 3, a, b, area * std::exp(-.5 * sq((gap - 1.6) / .65)));
        add(v, 4, a, b, tight);
    }
}

Values describe(const vector<Site> &atoms, const Graph &edges, const vector<Site> &protein) {
    Values features(faces.size() * bands.size() + patches.size(), 0.);
    auto *z = features.data() + faces.size() * bands.size();
    vector<Segment> surface(atoms.size());
    vector<Neighbor> self, wall;
    for (int i = 0; i < int(atoms.size()); ++i) {
        const auto &a = atoms[i];
        const Basis frame(atoms, protein, edges[i], i);
        self.clear();
        wall.clear();
        for (const auto &b : atoms)
            if (&a != &b && (b.p - a.p).norm2() < sq(a.r + b.r + 2 * Probe + .16))
                self.push_back({b.p - a.p, &b});
        for (const auto &b : protein)
            if ((b.p - a.p).norm2() < sq(a.r + b.r + 2 * Probe + .81))
                wall.push_back({b.p - a.p, &b});
        Segment &h = surface[i];
        for (auto ray : directions()) {
            auto u = frame.apply(ray);
            integrate(features, h, a, self, wall, u, 0.);
            integrate(features, h, a, self, wall, u, Probe);
        }
        const double mask = h.buried / (2. + h.area);
        const double frustration = (a.pol() ? h.buried : 0.) * std::exp(-h.match / 1.8);
        z[0] += h.area;
        z[1] += h.area * a.oil;
        z[2] += h.area * a.pol();
        z[3] += h.buried;
        z[4] += h.buried * a.oil;
        z[5] += h.buried * a.pol();
        z[6] += a.donor * mask;
        z[7] += a.acceptor * mask;
        z[8] += h.buried * mask;
        z[9] += h.vector.norm();
        z[10] += mask;
        z[11] = std::max(z[11], mask);
        z[12] += mask * h.open;
        z[13] = std::max(z[13], h.open);
        z[14] += sq(h.touch) / (1. + h.area);
        z[15] = std::max(z[15], h.stress);
        z[16] += frustration;
        z[17] = std::max(z[17], frustration);
        z[18] += 1. - std::exp(-h.match / 1.8);
        z[19] += mask * h.match;
        z[20] += mask * h.salt;
        z[21] += h.open * (edges[i].size() == 1);
        z[22] += h.buried * (edges[i].size() == 1);
        for (int j : edges[i])
            if (j < i) {
                const auto &o = surface[j];
                const double shared = std::sqrt(h.buried * o.buried);
                z[23] += shared;
                z[24] += shared * (a.oil && atoms[j].oil);
                z[25] += shared * (a.pol() || atoms[j].pol());
                z[26] += std::abs(mask - o.buried / (2. + o.area));
                z[29] += std::sqrt(h.match * o.match);
            }
        z[27] += h.dry;
        z[28] += h.ordered.norm();
        z[30] += sq(h.open) * a.pol();
        z[31] += sq(h.open) * a.oil;
    }
    return features;
}

vector<std::string> labels() {
    vector<std::string> output;
    for (const auto &band : bands)
        for (const auto &name : faces)
            output.push_back("skin." + band + "." + name);
    for (const auto &name : patches)
        output.push_back("skin.patch." + name);
    return output;
}

Array measure(const Array &protein, const Array &ligand, const Graph &edges, const Array &xyz) {
    require(protein.ndim() == 2 && protein.shape(1) == 8 && protein.shape(0) > 0 &&
                protein.shape(0) < 200000,
            "Invalid receptor");
    require(ligand.ndim() == 2 && ligand.shape(1) == 5 && ligand.shape(0) > 0 &&
                ligand.shape(0) <= 160,
            "Invalid atom types");
    int n = int(ligand.shape(0));
    require(xyz.ndim() == 3 && xyz.shape(2) == 3 && xyz.shape(1) == n && xyz.shape(0) > 0 &&
                xyz.shape(0) < 10000 && int(edges.size()) == n,
            "Bad coordinates");
    vector<Site> rec, atoms;
    auto r = protein.unchecked<2>();
    auto a = ligand.unchecked<2>();
    auto x = xyz.unchecked<3>();
    for (int i = 0; i < int(r.shape(0)); ++i) {
        for (int j = 0; j < 8; ++j)
            require(std::abs(r(i, j)) < 1e6, "Bad receptor atom");
        int k = int(r(i, 3));
        require(k >= 0 && k < Count && k == r(i, 3), "Bad protein type");
        rec.emplace_back(Vec{r(i, 0), r(i, 1), r(i, 2)}, k, r(i, 5) != 0., r(i, 7) != 0.);
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 5; ++j)
            require(std::abs(a(i, j)) < 1.e6, "Bad ligand type");
        int k = int(a(i, 0));
        require(k >= 0 && k < Count && k == a(i, 0), "Bad atom category");
        for (int j : edges[i])
            require(j >= 0 && j < n && j != i, "Bad bond");
        atoms.emplace_back(Vec{}, k);
        auto &s = atoms.back();
        s.donor = a(i, 2) != 0.;
        s.acceptor = a(i, 3) != 0.;
        s.q = a(i, 4);
    }
    const int m = int(x.shape(0));
    Array output({m, int(labels().size())});
    auto dest = output.mutable_unchecked<2>();
    for (int t = 0; t < m; ++t) {
        for (int i = 0; i < n; ++i) {
            atoms[i].p = {x(t, i, 0), x(t, i, 1), x(t, i, 2)};
            require(atoms[i].p.norm2() < 1.e12, "Bad ligand position");
        }
        auto data = describe(atoms, edges, rec);
        for (int j = 0; j < int(data.size()); ++j)
            dest(t, j) = data[j];
    }
    return output;
}
} // namespace skin
PYBIND11_MODULE(_skin, m) {
    m.doc() = "Contact and solvent-exposed area decomposition";
    m.def("names", &skin::labels);
    m.def("measure", &skin::measure);
}
