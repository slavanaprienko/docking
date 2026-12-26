#include "../rigid_api.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

// Approximate the exposed surface of each atom with one 64-bit mask. The
// caller expresses both partners in a common frame derived from the protein.
// A union of shadows counts each surface patch once, even inside a dense core.
namespace {

using Mask = std::uint64_t;
constexpr std::size_t directions = 64;
constexpr std::size_t classes = 8;
constexpr std::size_t terms = 6;
constexpr std::size_t side = classes * terms;

struct Vec {
    double x, y, z;
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    double dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
};

const auto normals = [] {
    std::array<Vec, directions> v{};
    constexpr double pi = std::numbers::pi_v<double>;
    for (std::size_t i = 0; i < directions; ++i) {
        const double z = 1. - (2.*i + 1.) / directions;
        const double r = std::sqrt(1. - z*z);
        const double angle = i * pi * (3. - std::sqrt(5.));
        v[i] = {r*std::cos(angle), r*std::sin(angle), z};
    }
    return v;
}();

struct Sphere {
    Vec center;
    double r;
    std::uint8_t group;
    std::uint8_t properties;
};

bool complementary(unsigned i, unsigned j) {
    return ((i & 1) && (j & 1)) || ((i & 2) && (j & 4)) ||
           ((i & 4) && (j & 2)) || ((i & 8) && (j & 16)) ||
           ((i & 16) && (j & 8));
}

struct Patch {
    Mask self = 0;     // Already inaccessible in the isolated partner.
    Mask lost = 0;     // All shadowing by the opposite partner.
    Mask repeated = 0;
    Mask compatible = 0;
    Mask close = 0;
    Mask wet = 0;

    void cover(Mask inside, Mask nearby, bool good, bool polar) {
        repeated |= lost & inside;
        lost |= inside;
        if (good) compatible |= inside;
        close |= nearby;
        if (polar) wet |= nearby;
    }

    void sum(const Sphere& atom, double* output) const {
        const Mask buried = lost & ~self;
        const Mask free = ~(lost | self);
        const int accessible = std::popcount(~self);
        if (accessible == 0) return;
        const double area = 4.*std::numbers::pi_v<double>*atom.r*atom.r / directions;
        const double n = std::popcount(buried);
        auto* f = output + terms * atom.group;
        f[0] += area * n;
        f[1] += area * n*n / accessible;
        f[2] += area * std::popcount(buried & compatible);
        f[3] += area * std::popcount(buried & repeated);
        f[4] += area * std::popcount(free & close);
        f[5] += area * std::popcount(free & wet);
    }
};

// A bit denotes a possible water center on the probe-inflated sphere. Its
// overlap with a second sphere is a linear inequality in the unit normal.
template<bool same>
void shadow(const Sphere& a, const Sphere& b, Patch& u, Patch& v, double gap) {
    const auto d = b.center - a.center;
    const double d2 = d.dot(d);
    const double reach = a.r + b.r + (same ? 0. : gap);
    if (d2 >= reach*reach) return;
    const double ar = a.r*a.r, br = b.r*b.r;
    const double ta = (d2 + ar - br)/(2.*a.r);
    const double tb = (d2 + br - ar)/(2.*b.r);
    const double sa = ta - gap*(2.*b.r + gap)/(2.*a.r);
    const double sb = tb - gap*(2.*a.r + gap)/(2.*b.r);
    Mask x = 0, y = 0, w = 0, z = 0;
    for (std::size_t k = 0; k < directions; ++k) {
        const double p = normals[k].dot(d);
        x |= Mask(p > ta) << k;
        y |= Mask(-p > tb) << k;
        if constexpr (!same) {
            w |= Mask(p > sa) << k;
            z |= Mask(-p > sb) << k;
        }
    }
    if constexpr (same) {
        u.self |= x;
        v.self |= y;
    } else {
        const unsigned i = a.properties, j = b.properties;
        const bool compatible = complementary(i, j);
        u.cover(x, w, compatible, (j & 30) != 0);
        v.cover(y, z, compatible, (i & 30) != 0);
    }
}

Sphere atom(const double* xyzr, const std::uint8_t* attrs) {
    return {{xyzr[0], xyzr[1], xyzr[2]}, xyzr[3], attrs[0], attrs[1]};
}

// Cove measures the gap between actual van der Waals surfaces, separately
// from Nacre's solvent accessibility. Each exposed surface sample has ONE
// nearest opposing surface, even if several neighboring atoms are close.
struct Contour {
    Mask used = 0;
    Mask matched = 0;
    std::array<double, directions> gap, facing;
    std::array<std::uint8_t, directions> opposite;

    template<bool paired>
    void consider(const Sphere& a, const Sphere& b, Mask hidden, double cutoff) {
        const auto d = b.center - a.center;
        const double base = d.dot(d) + a.r*a.r;
        const double reach = b.r + cutoff;
        const double threshold = (base - reach*reach)/(2.*a.r);
        const bool partner = complementary(a.properties, b.properties);
        for (Mask free = ~hidden; free; free &= free - 1) {
            const auto k = std::countr_zero(free);
            const double p = normals[k].dot(d);
            if (p <= threshold) continue;
            const double r = std::sqrt(std::max(0., base - 2.*a.r*p));
            const double g = r - b.r;
            const Mask bit = Mask{1} << k;
            if ((used & bit) && g >= gap[k]) continue;
            gap[k] = g;
            if constexpr (paired) opposite[k] = b.group;
            // Minus the dot product of outward normals. Retain only patches
            // that face each other. A coincident center has no normal.
            facing[k] = r > 0. ? std::clamp((p - a.r)/r, 0., 1.) : 0.;
            used |= bit;
            matched = partner ? (matched | bit) : (matched & ~bit);
        }
    }

    void sum(const Sphere& a, double cutoff, double* out,
             double* contacts, bool from_ligand) {
        auto* f = out + terms*a.group;
        const double area = 4.*std::numbers::pi_v<double>*a.r*a.r/directions;
        for (; used; used &= used - 1) {
            const auto k = std::countr_zero(used);
            const double overlap = std::max(0., -gap[k]);
            const double u = std::clamp(gap[k]/cutoff, 0., 1.);
            const double weight = area*(1. - u*u)*(1. - u*u);
            const double facing_area = weight*facing[k];
            f[0] += weight;
            f[1] += area*overlap;
            f[2] += area*overlap*overlap;
            f[3] += facing_area*facing[k];
            f[4] += (matched & (Mask{1} << k)) ? facing_area : 0.;
            f[5] += weight*u;
            // Count both sides at half weight. The columns always use the
            // ligand type first, including for a patch on the receptor.
            if (contacts) {
                const auto index = from_ligand ? classes*a.group + opposite[k]
                                               : classes*opposite[k] + a.group;
                contacts[index] += 0.5*facing_area*facing[k];
            }
        }
        // No need to clear gap or facing. The bits above guard every read.
        matched = 0;
    }
};

}  // namespace

FD_RIGID_API int docking_nacre(std::size_t nr, std::size_t nk, std::size_t nl,
                              const double* receptor, const std::uint8_t* rt,
                              const double* poses, const std::uint8_t* lt,
                              double margin, double* result) noexcept {
    if (!nr || !nk || !nl || !receptor || !poses || !rt || !lt || !result ||
        !std::isfinite(margin) || margin < 0.) return 1;
    try {
        std::vector<Sphere> r(nr), l(nl);
        std::vector<Patch> fixed(nr), rp(nr), lp(nl);
        double max_r = 0.;
        for (std::size_t i = 0; i < nr; ++i) {
            r[i] = atom(receptor+4*i, rt+2*i);
            if (r[i].group >= classes || !(r[i].r > 0.)) return 1;
            max_r = std::max(max_r, r[i].r);
        }
        // Exact intervals along x prune pairs before testing the spherical caps.
        std::stable_sort(r.begin(), r.end(), [](const Sphere& a, const Sphere& b) {
            return a.center.x < b.center.x;
        });
        for (std::size_t i = 0; i < nr; ++i) {
            const double stop = r[i].center.x + r[i].r + max_r;
            for (std::size_t j = i+1; j < nr && r[j].center.x < stop; ++j)
                shadow<true>(r[i], r[j], fixed[i], fixed[j], 0.);
        }
        for (std::size_t k = 0; k < nk; ++k) {
            rp = fixed;
            std::fill(lp.begin(), lp.end(), Patch{});
            for (std::size_t i = 0; i < nl; ++i) {
                const auto a = l[i] = atom(poses+4*(k*nl+i), lt+2*i);
                if (a.group >= classes || !(a.r > 0.)) return 1;
                for (std::size_t j = 0; j < i; ++j)
                    shadow<true>(a, l[j], lp[i], lp[j], 0.);
                const double extent = a.r + max_r + margin;
                const auto lo = std::lower_bound(
                    r.begin(), r.end(), a.center.x-extent,
                    [](const Sphere& b, double t) { return b.center.x < t; });
                const double stop = a.center.x+extent;
                for (auto iter = lo; iter != r.end() && iter->center.x < stop; ++iter)
                    shadow<false>(a, *iter, lp[i], rp[iter-r.begin()], margin);
            }
            auto* row = result + 2*side*k;
            std::fill_n(row, 2*side, 0.);
            for (std::size_t i = 0; i < nl; ++i) lp[i].sum(l[i], row);
            for (std::size_t j = 0; j < nr; ++j)
                if (rp[j].lost || rp[j].close) rp[j].sum(r[j], row+side);
        }
        return 0;
    } catch (...) {
        return 2;
    }
}

namespace {
template<bool paired>
int contact_areas(std::size_t nr, std::size_t nk, std::size_t nl,
                  const double* receptor, const std::uint8_t* rt,
                  const double* poses, const std::uint8_t* lt,
                  double cutoff, double* result) noexcept {
    if (!nr || !nk || !nl || !receptor || !poses || !rt || !lt || !result ||
        !std::isfinite(cutoff) || !(cutoff > 0.)) return 1;
    try {
        std::vector<Sphere> r(nr), l(nl);
        std::vector<Patch> fixed(nr), mobile(nl);
        std::vector<Contour> rc(nr);
        double max_r = 0.;
        for (std::size_t i = 0; i < nr; ++i) {
            r[i] = atom(receptor+4*i, rt+2*i);
            if (r[i].group >= classes || !(r[i].r > 0.)) return 1;
            max_r = std::max(max_r, r[i].r);
        }
        std::stable_sort(r.begin(), r.end(), [](const Sphere& a, const Sphere& b) {
            return a.center.x < b.center.x;
        });
        for (std::size_t i = 0; i < nr; ++i) {
            const double stop = r[i].center.x + r[i].r + max_r;
            for (std::size_t j = i+1; j < nr && r[j].center.x < stop; ++j)
                shadow<true>(r[i], r[j], fixed[i], fixed[j], 0.);
        }
        Contour ligand;
        for (std::size_t k = 0; k < nk; ++k) {
            constexpr auto columns = 2*side + (paired ? classes*classes : 0);
            auto* row = result + columns*k;
            std::fill_n(row, columns, 0.);
            auto* contacts = paired ? row + 2*side : nullptr;
            std::fill(mobile.begin(), mobile.end(), Patch{});
            // Establish all intramolecular occlusions before measuring contacts.
            for (std::size_t i = 0; i < nl; ++i) {
                const auto a = l[i] = atom(poses+4*(k*nl+i), lt+2*i);
                if (a.group >= classes || !(a.r > 0.)) return 1;
                for (std::size_t j = 0; j < i; ++j)
                    shadow<true>(a, l[j], mobile[i], mobile[j], 0.);
            }
            for (std::size_t i = 0; i < nl; ++i) {
                const auto& a = l[i];
                const double extent = a.r + max_r + cutoff;
                const auto lo = std::lower_bound(
                    r.begin(), r.end(), a.center.x-extent,
                    [](const Sphere& b, double t) { return b.center.x < t; });
                const double stop = a.center.x+extent;
                for (auto it = lo; it != r.end() && it->center.x < stop; ++it) {
                    const auto d = it->center - a.center;
                    const double reach = a.r + it->r + cutoff;
                    if (d.dot(d) >= reach*reach) continue;
                    const auto j = it - r.begin();
                    ligand.consider<paired>(a, *it, mobile[i].self, cutoff);
                    rc[j].template consider<paired>(*it, a, fixed[j].self, cutoff);
                }
                ligand.sum(a, cutoff, row, contacts, true);
            }
            for (std::size_t j = 0; j < nr; ++j)
                if (rc[j].used) rc[j].sum(r[j], cutoff, row+side, contacts, false);
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
}  // namespace

FD_RIGID_API int docking_cove(std::size_t nr, std::size_t nk, std::size_t nl,
                             const double* receptor, const std::uint8_t* rt,
                             const double* poses, const std::uint8_t* lt,
                             double cutoff, double* result) noexcept {
    return contact_areas<false>(nr, nk, nl, receptor, rt, poses, lt, cutoff, result);
}

FD_RIGID_API int docking_meniscus(std::size_t nr, std::size_t nk, std::size_t nl,
                                 const double* receptor, const std::uint8_t* rt,
                                 const double* poses, const std::uint8_t* lt,
                                 double cutoff, double* result) noexcept {
    return contact_areas<true>(nr, nk, nl, receptor, rt, poses, lt, cutoff, result);
}
