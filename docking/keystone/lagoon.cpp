// Lagoon. Protein-side solvent access and water replacement by a ligand.
// Probe sites approximate hydration, not experimental waters or measured
// binding free energies. The atlas is built once without a placed ligand.
#include "../tributary/native/chemistry.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>

namespace py = pybind11;
namespace lagoon {
using namespace rill;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
constexpr int Rays = 36;
constexpr double R = 1.40;
inline double ramp(double t) {
    t = clip(t, 0., 1.);
    return t * t * (3. - 2. * t);
}
inline double pulse(double x) { return std::exp(-.5 * x * x); }
struct Atom {
    Vec p;
    int k, group;
    bool backbone, het;
    double radius, q;
    bool donor, acceptor, oil;
    Atom(Vec pos, int type, int id, bool main = false, bool h = false)
        : p(pos), k(type), group(id), backbone(main), het(h), radius(info[type].radius),
          q(info[type].q), donor(info[type].donor), acceptor(info[type].acceptor),
          oil(info[type].nonpolar) {}
    bool polar() const { return donor || acceptor || k == M; }
};
struct Sample {
    Vec pos, direction;
    double area, density, polar, apolar, partners, potential, shielded;
};
struct Surface {
    int index;
    vector<Sample> samples;
    double area = 0.;
};
struct Frame {
    Vec e, f, g;
    explicit Frame(const vector<Atom> &receptor, const Ids &nearby, const Atom &a) {
        for (int j : nearby) {
            Vec v = receptor[j].p - a.p;
            if (v.norm2() < 1e-5)
                continue;
            if (e.norm2() < .5)
                e = v.unit();
            else {
                v -= e * e.dot(v);
                if (v.norm2() > .001) {
                    f = v.unit();
                    break;
                }
            }
        }
        if (e.norm2() < .5)
            e = {1., 0., 0.};
        if (f.norm2() < .5) {
            Vec v = std::abs(e.x) > .8 ? Vec{0., 1., 0.} : Vec{1., 0., 0.};
            f = (v - e * e.dot(v)).unit();
        }
        g = e.cross(f);
    }
    Vec direction(int i) const {
        const double t = 2. * (i + .5) / Rays - 1., r = std::sqrt(1. - t * t),
                     a = i * pi * (3. - std::sqrt(5.));
        return e * t + f * (r * std::cos(a)) + g * (r * std::sin(a));
    }
};

vector<Surface> atlas(const vector<Atom> &protein, Vec center, Vec half) {
    vector<Surface> out;
    Ids nearby;
    nearby.reserve(256);
    for (int i = 0; i < int(protein.size()); ++i) {
        const auto &a = protein[i];
        Vec delta = a.p - center;
        if ((delta - delta.clamp(half)).norm2() > sq(9.))
            continue;
        nearby.clear();
        for (int j = 0; j < int(protein.size()); ++j) {
            if (i != j && (protein[j].p - a.p).norm2() < sq(10.5))
                nearby.push_back(j);
        }
        std::stable_sort(nearby.begin(), nearby.end(), [&](int a1, int a2) {
            return std::round(1.e8 * (protein[a1].p - a.p).norm2()) <
                   std::round(1.e8 * (protein[a2].p - a.p).norm2());
        });
        Frame frame(protein, nearby, a);
        Surface patch{i, {}};
        for (int q = 0; q < Rays; ++q) {
            Vec u = frame.direction(q);
            const auto p = a.p + u * (a.radius + R);
            double nearest = .21;
            for (int j : nearby) {
                const auto &b = protein[j];
                if ((b.p - a.p).norm2() > sq(7.1))
                    break;
                double d2 = (p - b.p).norm2();
                if (d2 < sq(b.radius + R + nearest)) {
                    nearest = std::sqrt(d2) - b.radius - R;
                    if (nearest <= -.2)
                        break;
                }
            }
            if (nearest <= -.2)
                continue;
            double area = 4 * pi * sq(a.radius + R) * ramp((nearest + .2) / .4) / Rays;
            double neighbors = 0., polar = 0., oil = 0., bonds = a.polar() ? 1. : 0.,
                   potential = a.q / sq(a.radius + R), shielded = 0.;
            for (int j : nearby) {
                const auto &b = protein[j];
                double d2 = (p - b.p).norm2();
                if (d2 > sq(7.0))
                    continue;
                double d = std::sqrt(d2);
                double shell = ramp((6.5 - d) / 2.);
                neighbors += shell;
                oil += shell * b.oil;
                polar += shell * b.polar();
                potential += b.q * ramp((7. - d) / 1.5) / std::max(1., d2);
                if (b.polar() && d < 4.0) {
                    bonds += pulse((d - 2.94) / .44);
                    if (a.group != b.group && hydrogen(a.k, b.k))
                        shielded += pulse(((b.p - a.p).norm() - 2.95) / .52);
                }
            }
            patch.samples.push_back(
                {p, u, area, ramp((neighbors - 5.) / 22.), (polar + a.polar()) / (1. + neighbors),
                 (oil + a.oil) / (1. + neighbors), bonds, potential, 1. - std::exp(-shielded)});
            patch.area += area;
        }
        if (patch.area > .001)
            out.push_back(std::move(patch));
    }
    return out;
}
const vector<std::string> bands = {"shield", "facing", "pressure", "cavity", "bridge", "shell"};
const vector<std::string> kinds = {
    "flux",        "lipophilic", "polar_cover", "match",      "mismatch", "donor", "acceptor",
    "charged",     "salt",       "buried",      "open_polar", "dry",      "wet",   "poor_water",
    "happy_water", "opposed",    "shielded",    "main",       "side_hb",  "metal", "carbon_polar"};
const vector<std::string> edges = {
    "occlusion",      "matched",    "unsatisfied",  "unsatisfied_main", "charged",
    "clamped",        "dry",        "exposed",      "accessible",       "water_net",
    "bridge_capture", "facing_max", "displacement", "largest_void",     "crowding",
    "double",         "screened",   "compensated",  "hydrophobic",      "packing",
    "balanced",       "hetero",     "ion_field",    "ion_cost"};
struct Interaction {
    bool match, clash;
    double reach, angle;
};

void add(Values &values, int group, const Atom &a, const Atom &b, const Sample &s, double w,
         const Interaction &bond) {
    if (w < 1.e-10)
        return;
    double *z = values.data() + kinds.size() * group;
    const bool matched = bond.match;
    const bool ionic = std::abs(a.q) > .40;
    z[0] += w;
    z[1] += w * (a.oil && b.oil);
    z[2] += w * a.polar();
    z[3] += w * matched;
    z[4] += w * bond.clash;
    z[5] += w * (matched && a.donor);
    z[6] += w * (matched && a.acceptor);
    z[7] += w * ionic;
    z[8] -= w * a.q * b.q;
    z[9] += w * s.density;
    z[10] += w * (1. - s.density) * a.polar();
    z[11] += w * s.apolar;
    z[12] += w * s.polar;
    z[13] += w * s.density * ramp((1.8 - s.partners) / 1.8);
    z[14] += w * ramp((s.partners - 1.) / 2.);
    z[15] -= w * s.potential * b.q;
    z[16] += w * s.shielded;
    z[17] += w * a.backbone;
    z[18] += w * (matched && !a.backbone);
    z[19] += w * (a.k == M);
    z[20] += w * (a.oil && b.polar());
}

Values describe(const vector<Atom> &protein, const vector<Surface> &patches,
                const vector<Atom> &ligand) {
    Values feature(bands.size() * kinds.size() + edges.size(), 0.);
    double *z = feature.data() + kinds.size() * bands.size();
    Ids close;
    for (auto &patch : patches) {
        auto &a = protein[patch.index];
        close.clear();
        for (int i = 0; i < int(ligand.size()); ++i)
            if ((a.p - ligand[i].p).norm2() < sq(7.8))
                close.push_back(i);
        if (close.empty())
            continue;
        double hidden = 0., hb = 0., oil = 0., bad = 0., bridge = 0., pressure = 0., cavity = 0.,
               potential = 0.;
        for (auto &s : patch.samples) {
            int chosen = -1;
            double gap = 1.5;
            for (int i : close) {
                const auto &b = ligand[i];
                auto d2 = (s.pos - b.p).norm2();
                if (R + b.radius + gap > 0 && d2 < sq(R + b.radius + gap)) {
                    gap = std::sqrt(d2) - R - b.radius;
                    chosen = i;
                }
            }
            if (chosen < 0)
                continue;
            auto &b = ligand[chosen];
            Vec axis = b.p - a.p;
            double length = axis.norm();
            bool good = (a.acceptor && b.donor) || ((a.donor || a.k == M) && b.acceptor);
            double opt_d = good ? (a.k == M ? 2.25 : 2.92) : a.radius + b.radius;
            double face = ramp((axis.dot(s.direction) / std::max(.01, length) - .54) / .45);
            Interaction ix{good, a.polar() && b.polar() && !good, length - opt_d, face};
            double area = s.area * ramp((.20 - gap) / .40);
            double seal = area * face * pulse((ix.reach - .05) / .43);
            double rep = area * sq(positive(-.08 - ix.reach)) * face;
            double lose = area * ramp((ix.reach - .3) / 1.1);
            double water = s.area * pulse((gap + .08) / .38);
            double annulus = s.area * ramp((1.5 - gap) / 1.5) * (1. - ramp((.35 - gap) / .75));
            add(feature, 0, a, b, s, area, ix);
            add(feature, 1, a, b, s, seal, ix);
            add(feature, 2, a, b, s, rep, ix);
            add(feature, 3, a, b, s, lose, ix);
            add(feature, 4, a, b, s, water, ix);
            add(feature, 5, a, b, s, annulus, ix);
            hidden += area;
            hb += seal * good;
            oil += area * (a.oil && b.oil);
            bad += area * (a.polar() && !good);
            bridge += water * (a.polar() && b.polar());
            pressure += rep;
            cavity += lose;
            potential -= area * s.potential * b.q;
        }
        const double fraction = hidden / (2. + patch.area), unhappy = std::exp(-hb / 2.4),
                     missing = bad * unhappy;
        z[0] += hidden * fraction;
        z[1] += 1. - unhappy;
        z[2] += missing;
        z[3] += missing * a.backbone;
        z[4] += missing * (std::abs(a.q) > .4);
        z[5] += fraction * hb;
        z[6] += oil * fraction;
        z[7] += fraction * (patch.area - hidden);
        z[8] += fraction;
        z[9] += missing * std::exp(-bridge / 1.6);
        z[10] += bridge * fraction;
        z[11] = std::max(z[11], hb);
        z[12] += sq(hidden) / (1. + patch.area);
        z[13] = std::max(z[13], cavity);
        z[14] += pressure * fraction;
        z[15] += hb * bridge;
        z[16] += missing * (1. - fraction);
        z[17] += bad * (1. - unhappy);
        z[18] += oil * oil / (1. + patch.area);
        z[19] += fraction * (hidden - cavity);
        z[20] += hb / (1. + pressure);
        z[21] += hidden * a.het;
        z[22] += potential * fraction;
        z[23] += positive(-potential);
    }
    return feature;
}

vector<std::string> labels() {
    vector<std::string> n;
    for (auto &b : bands)
        for (auto &k : kinds)
            n.push_back("lagoon." + b + "." + k);
    for (auto &s : edges)
        n.push_back("lagoon.patch." + s);
    return n;
}
Array measure(const Array &box, const Array &receptor, const Array &ligand, const Array &xyz) {
    require(box.ndim() == 2 && box.shape(0) == 2 && box.shape(1) == 3, "Bad box");
    require(receptor.ndim() == 2 && receptor.shape(1) == 8 && receptor.shape(0) > 0 &&
                receptor.shape(0) < 2.e5,
            "Bad protein");
    require(ligand.ndim() == 2 && ligand.shape(1) == 5 && ligand.shape(0) > 0 &&
                ligand.shape(0) <= 160,
            "Bad ligand");
    require(xyz.ndim() == 3 && xyz.shape(0) > 0 && xyz.shape(0) < 10000 &&
                xyz.shape(1) == ligand.shape(0) && xyz.shape(2) == 3,
            "Bad coordinates");
    auto b = box.unchecked<2>();
    auto a = receptor.unchecked<2>();
    auto l = ligand.unchecked<2>();
    auto x = xyz.unchecked<3>();
    for (int i = 0; i < 3; ++i)
        require(std::abs(b(0, i)) < 1.e6 && b(1, i) > 0 && b(1, i) < 1.e6, "Invalid box");
    vector<Atom> protein, query;
    for (int i = 0; i < int(a.shape(0)); ++i) {
        for (int j = 0; j < 8; ++j)
            require(std::abs(a(i, j)) < 1e6, "Bad protein value");
        int k = int(a(i, 3));
        require(k >= 0 && k < Count && k == a(i, 3), "Unknown atom");
        protein.emplace_back(Vec{a(i, 0), a(i, 1), a(i, 2)}, k, int(a(i, 6)), a(i, 5) != 0,
                             a(i, 7) != 0);
    }
    for (int i = 0; i < int(l.shape(0)); ++i) {
        for (int j = 0; j < 5; ++j)
            require(std::abs(l(i, j)) < 1.e6, "Invalid atom");
        int k = int(l(i, 0));
        require(k >= 0 && k < Count && k == l(i, 0), "Unknown atom");
        query.emplace_back(Vec{}, k, -1);
        query.back().donor = l(i, 2) != 0.;
        query.back().acceptor = l(i, 3) != 0.;
        query.back().q = l(i, 4);
    }
    auto patches =
        atlas(protein, {b(0, 0), b(0, 1), b(0, 2)}, {b(1, 0) / 2, b(1, 1) / 2, b(1, 2) / 2});
    Array values({int(x.shape(0)), int(labels().size())});
    auto y = values.mutable_unchecked<2>();
    for (int i = 0; i < int(x.shape(0)); ++i) {
        for (int j = 0; j < int(l.shape(0)); ++j) {
            query[j].p = {x(i, j, 0), x(i, j, 1), x(i, j, 2)};
            require(query[j].p.norm2() < 1.e12, "Bad pose");
        }
        auto z = describe(protein, patches, query);
        for (int j = 0; j < int(z.size()); ++j)
            y(i, j) = z[j];
    }
    return values;
}
} // namespace lagoon
PYBIND11_MODULE(_lagoon, m) {
    m.def("names", &lagoon::labels);
    m.def("measure", &lagoon::measure);
}
