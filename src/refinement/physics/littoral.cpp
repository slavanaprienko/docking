#include "../rigid_api.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

// Littoral estimates the geometric opportunity for single-water bridges.
// It receives the same typed heavy atoms as the direct interaction energy.
// There are no water positions, affinity labels or fitted tables in the kernel.
namespace {

constexpr std::size_t stride = 11;
constexpr std::size_t directions = 12;
constexpr std::size_t side = 4 * 6;

struct Point {
    double x, y, z;
    Point operator+(Point v) const { return {x + v.x, y + v.y, z + v.z}; }
    Point operator-(Point v) const { return {x - v.x, y - v.y, z - v.z}; }
    Point operator*(double t) const { return {x*t, y*t, z*t}; }
    double dot(Point v) const { return x*v.x + y*v.y + z*v.z; }
    Point cross(Point v) const {
        return {y*v.z - z*v.y, z*v.x - x*v.z, x*v.y - y*v.x};
    }
    double norm2() const { return dot(*this); }
};

struct Site {
    Point center, axis;
    double radius;
    bool donor, acceptor, ion;
    explicit Site(const double* p)
        : center{p[0],p[1],p[2]}, axis{p[3],p[4],p[5]}, radius(p[6]),
          donor(p[8] > 0.), acceptor(p[9] > 0.), ion(p[10] != 0.) {}
    bool polar() const { return donor || acceptor; }
    std::size_t group() const { return ion ? 3 : donor ? (acceptor ? 2 : 0) : 1; }
    double approach(Point offset, double length) const {
        const double n = axis.norm2();
        if (n == 0.) return 1.;
        return std::clamp(.5*(1. + axis.dot(offset)/(std::sqrt(n)*length)), 0., 1.);
    }
};

struct Rule {
    double radius, probe, tolerance, cosine, width;
};

struct Contact {
    double peak = 0., open = 0., blocked = 0., network = 0.;
};

struct Response {
    double strongest = 0., aperture = 0., mass = 0., same = 0., blocked = 0., network = 0.;
    void add(const Contact& c, bool conflict) {
        strongest = std::max(strongest, c.peak);
        aperture = std::max(aperture, c.open);
        mass += c.peak;
        if (conflict) same = std::max(same, c.peak);
        blocked = std::max(blocked, c.blocked);
        network = std::max(network, c.network);
    }
    void count(const Site& a, double* row) const {
        auto* f = row + 6*a.group();
        f[0] += strongest;
        f[1] += aperture;
        f[2] += mass / (1. + mass);
        f[3] += same;
        f[4] += blocked;
        f[5] += network;
    }
};

const auto circle = []{
    std::array<std::array<double, 2>, directions> points{};
    for (std::size_t i = 0; i < directions; ++i) {
        const double t = 2.*std::numbers::pi_v<double>*i / directions;
        points[i] = {std::cos(t), std::sin(t)};
    }
    return points;
}();

inline double bell(double z) { return std::exp(-.5*z*z); }

Contact bridge(const Site& a, const Site& b, const std::vector<const Site*>& near,
               const Rule& r, Point ab, double d2) {
    // Possible oxygen positions form the intersection of two equal spheres.
    const double cosine = 1. - d2/(2.*r.radius*r.radius);
    const double angle = bell((cosine - r.cosine)/r.width);
    const auto m = (a.center + b.center)*.5;
    const auto normal = ab*(1./std::sqrt(d2));
    auto u = normal.cross(a.axis);
    if (u.norm2() < 1.e-12) u = normal.cross(b.axis);
    if (u.norm2() < 1.e-12)
        u = normal.cross(std::abs(normal.x) < .75 ? Point{1.,0.,0.} : Point{0.,1.,0.});
    u = u*std::sqrt(std::max(0.,r.radius*r.radius - .25*d2)/u.norm2());
    const auto v = normal.cross(u);
    Contact c;
    double ideal = 0.;
    for (const auto& t : circle) {
        const auto w = m + u*t[0] + v*t[1];
        const double fit = angle*a.approach(w - a.center,r.radius)
                               *b.approach(w - b.center,r.radius);
        ideal = std::max(ideal, fit);
        double clear = 1., third = 0.;
        for (const auto* site : near) {
            if (site == &a || site == &b) continue;
            const auto away = w - site->center;
            const double q = away.norm2();
            const double reach = site->radius + r.probe;
            const double outer = reach + r.tolerance;
            const double limit = site->polar() ? std::max(outer, r.radius+3.*r.tolerance) : outer;
            if (q >= limit*limit) continue;
            const double d = std::sqrt(q);
            const double t0 = .5 + .5*(d - reach)/r.tolerance;
            if (t0 <= 0.) {
                clear = 0.;
                break;
            }
            if (t0 < 1.) clear = std::min(clear, t0*t0*(3. - 2.*t0));
            if (site->polar() && d > 0.) {
                const double p = site->approach(away, d)*bell((d - r.radius)/r.tolerance);
                third = std::max(third, p);
            }
        }
        const double possible = fit*clear;
        c.peak = std::max(c.peak, possible);
        c.open += possible / directions;
        c.network = std::max(c.network, possible*third);
    }
    c.blocked = std::max(0., ideal - c.peak);
    return c;
}

} // namespace

FD_RIGID_API int docking_littoral(std::size_t nr, std::size_t nk, std::size_t nl,
                                 const double* receptor, const double* poses,
                                 const double* parameters, double* result) noexcept {
    if (!nr || !nk || !nl || !receptor || !poses || !parameters || !result) return 1;
    const Rule rule{parameters[0],parameters[1],parameters[2],parameters[3],parameters[4]};
    if (!(rule.radius > 0.) || !(rule.probe > rule.tolerance) || !(rule.tolerance > 0.) ||
        !(std::abs(rule.cosine) <= 1.) || !(rule.width > 0.)) return 1;
    try {
        std::vector<Site> rec, lig;
        rec.reserve(nr);
        lig.reserve(nl);
        double largest = 0.;
        for (std::size_t i=0; i<nr; ++i) {
            rec.emplace_back(receptor + stride*i);
            largest = std::max(largest, rec.back().radius);
        }
        std::stable_sort(rec.begin(), rec.end(), [](const Site& a, const Site& b) {
            return a.center.x < b.center.x;
        });
        const double extent = rule.radius + std::max(largest + rule.probe + rule.tolerance,
                                                       rule.radius + 3.*rule.tolerance);
        const double diameter2 = 4.*rule.radius*rule.radius;
        std::vector<Response> sites(nr);
        std::vector<const Site*> near;
        for (std::size_t k = 0; k < nk; ++k) {
            auto* row = result + 2*side*k;
            std::fill_n(row, 2*side, 0.);
            lig.clear();
            for (std::size_t i=0; i<nl; ++i) lig.emplace_back(poses + stride*(k*nl+i));
            std::fill(sites.begin(), sites.end(), Response{});
            for (const auto& a : lig) {
                if (!a.polar()) continue;
                Response response;
                near.clear();
                const auto lo = std::lower_bound(rec.begin(),rec.end(),a.center.x - extent,
                    [](const Site& b, double x) { return b.center.x < x; });
                for (auto it=lo; it != rec.end() && it->center.x < a.center.x+extent; ++it)
                    if ((it->center-a.center).norm2() < extent*extent) near.push_back(&*it);
                const auto stop = near.size();
                for (const auto& other : lig) if (&other != &a) near.push_back(&other);
                for (std::size_t j=0; j<stop; ++j) {
                    const auto& b = *near[j];
                    if (!b.polar()) continue;
                    const auto ab = b.center - a.center;
                    const double q = ab.norm2();
                    if (q <= 0. || q >= diameter2) continue;
                    const auto c = bridge(a,b,near,rule,ab,q);
                    const bool same = !((a.donor && b.acceptor) || (a.acceptor && b.donor));
                    response.add(c,same);
                    sites[&b - rec.data()].add(c,same);
                }
                response.count(a,row);
            }
            for (std::size_t i=0; i<nr; ++i)
                if (sites[i].mass > 0. || sites[i].blocked > 0.) sites[i].count(rec[i],row+side);
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
