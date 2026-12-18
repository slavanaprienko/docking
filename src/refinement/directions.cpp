#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include "rigid_api.hpp"
#include <vector>

namespace {
constexpr std::size_t stride = 11;
constexpr std::size_t base = 32;
constexpr std::size_t scalars = 38;
constexpr std::size_t vectors = 35;
constexpr std::array<double, 4> center{-.55, .10, .95, 2.20};
constexpr std::array<double, 4> width{.28, .34, .55, .80};

struct Vec {
    double x{}, y{}, z{};
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double w) const { return {x*w, y*w, z*w}; }
    double dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    void store(float* out) const {
        out[0] = static_cast<float>(x);
        out[1] = static_cast<float>(y);
        out[2] = static_cast<float>(z);
    }
};

struct Atom {
    Vec p, axis;
    double r, hydro, donor, acceptor, charge;
    explicit Atom(const double* q)
        : p{q[0],q[1],q[2]}, axis{q[3],q[4],q[5]},
          r(q[6]), hydro(q[7]), donor(q[8]), acceptor(q[9]), charge(q[10]) {}
    double polar() const {
        return std::max({donor, acceptor, std::min(std::abs(charge), 1.)});
    }
    double aim(Vec u) const {
        if (axis.dot(axis) < 1e-12) return 1.;
        const double cosine = std::clamp(axis.dot(u), -1., 1.);
        return std::clamp((cosine + .20) / .90, 0., 1.);
    }
};

struct Closest {
    double value = std::numeric_limits<double>::infinity();
    std::size_t count = 0;
    Vec total;
    void add(double distance, Vec u) {
        constexpr double tolerance = 1e-12;
        if (distance < value - tolerance) {
            value = distance;
            total = u;
            count = 1;
        } else if (std::abs(distance - value) <= tolerance) {
            value = std::min(distance, value);
            ++count;
            total = total + u;
        }
    }
    Vec average() const { return count ? total * (1. / count) : Vec{}; }
};

void encode(const Atom& a, const std::vector<Atom>& receptor, double max_radius,
            float* scalar, float* vector) {
    std::array<double, base> sums{};
    std::array<Vec, base> directions{};
    Closest nearest, clash;
    double min_gap = 4.;
    const double span = a.r + max_radius + 4.;
    const auto begin = std::lower_bound(receptor.begin(), receptor.end(), a.p.x - span,
        [](const Atom& b, double x) { return b.p.x < x; });
    for (auto it = begin; it != receptor.end() && it->p.x <= a.p.x + span; ++it) {
        const Atom& b = *it;
        const Vec delta = b.p - a.p;
        const double d2 = delta.dot(delta);
        const double cutoff = a.r + b.r + 4.;
        if (d2 >= cutoff*cutoff) continue;
        const double distance = std::sqrt(d2);
        const double gap = distance - a.r - b.r;
        const Vec u = distance > 0. ? delta * (1. / distance) : Vec{};
        min_gap = std::min(min_gap, gap);
        nearest.add(distance, u);
        if (gap < 0.) clash.add(gap, u * -1.);
        const double complement = std::max(a.donor*b.acceptor, a.acceptor*b.donor);
        const double hb = complement * a.aim(u) * b.aim(u * -1.);
        const double pa = a.polar(), pb = b.polar();
        const double q = a.charge * b.charge;
        const std::array<double, 8> chemistry{
            1., a.hydro*b.hydro, pa*pb, hb, std::min(1., pa*b.hydro + a.hydro*pb),
            std::max(0., -q), std::max(0., q), pb*(1. - a.hydro)*(1. - hb)
        };
        const double t = std::clamp(4. - gap, 0., 1.);
        const double taper = t*t*(3. - 2.*t);
        std::array<double, 4> radial{};
        for (std::size_t j = 0; j < radial.size(); ++j) {
            const double z = (gap - center[j]) / width[j];
            radial[j] = taper * std::exp(-.5*z*z);
        }
        for (std::size_t i = 0; i < chemistry.size(); ++i) {
            if (chemistry[i] == 0.) continue;
            for (std::size_t j = 0; j < radial.size(); ++j) {
                const std::size_t k = i*radial.size() + j;
                const double strength = chemistry[i] * radial[j];
                sums[k] += strength;
                directions[k] = directions[k] + u*strength;
            }
        }
    }
    for (std::size_t k = 0; k < base; ++k) {
        scalar[k] = static_cast<float>(std::log1p(sums[k]));
        (directions[k] * (1. / std::sqrt(1. + sums[k]))).store(vector + k*3);
    }
    scalar[32] = static_cast<float>(a.r);
    scalar[33] = static_cast<float>(a.hydro);
    scalar[34] = static_cast<float>(a.donor);
    scalar[35] = static_cast<float>(a.acceptor);
    scalar[36] = static_cast<float>(a.charge);
    scalar[37] = static_cast<float>(std::clamp(min_gap, -4., 4.));
    a.axis.store(vector + 32*3);
    nearest.average().store(vector + 33*3);
    clash.average().store(vector + 34*3);
}
}

FD_RIGID_API int fixed_dock_rigid_directions(const double* rec, std::size_t m, const double* lig,
                                 std::size_t count, float* scalar, float* vector) {
    if (!rec || !lig || !scalar || !vector || !m || !count) return 2;
    try {
        std::vector<Atom> receptor;
        receptor.reserve(m);
        double max_radius = 0.;
        for (std::size_t i = 0; i < m; ++i) {
            receptor.emplace_back(rec + stride*i);
            max_radius = std::max(max_radius, receptor.back().r);
        }
        std::sort(receptor.begin(), receptor.end(), [](const Atom& a, const Atom& b) {
            return a.p.x < b.p.x;
        });
        for (std::size_t i = 0; i < count; ++i)
            encode(Atom(lig + stride*i), receptor, max_radius, scalar + scalars*i, vector + vectors*3*i);
        return 0;
    } catch (...) {
        return 1;
    }
}
