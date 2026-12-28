#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rill {
using std::vector;
using Ids = vector<int>;
using Graph = vector<Ids>;
using Values = vector<double>;
constexpr double pi = 3.14159265358979323846;
constexpr double sq(double x) { return x*x; }
inline double clip(double x, double lo, double hi) { return std::max(lo, std::min(hi,x)); }
inline double positive(double x) { return std::max(x,0.0); }
inline void require(bool b, const char *reason) {
    if (!b) throw std::invalid_argument(reason);
}

struct Vec {
    double x=0, y=0, z=0;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double s) const { return {x*s,y*s,z*s}; }
    Vec& operator+=(Vec b) { return *this = *this+b; }
    Vec& operator-=(Vec b) { return *this = *this-b; }
    double dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    double norm2() const { return dot(*this); }
    double norm() const { return std::sqrt(norm2()); }
    Vec unit() const { return *this * (1.0/std::max(norm(),1e-10)); }
    Vec product(Vec b) const { return {x*b.x,y*b.y,z*b.z}; }
    Vec clamp(Vec h) const { return {clip(x,-h.x,h.x),clip(y,-h.y,h.y),clip(z,-h.z,h.z)}; }
};

using Points = vector<Vec>;

inline Vec mean(const Points& xyz) {
    Vec sum{};
    for (Vec p:xyz) sum += p;
    return sum*(1./xyz.size());
}

// Rotate by an axis-angle vector in the fixed receptor frame.
struct Rotation {
    Vec a;
    double s,c;
    Rotation(Vec axis, double angle):a(axis),s(std::sin(angle)),c(std::cos(angle)) {}
    explicit Rotation(Vec w):Rotation(w.unit(),w.norm()) {}
    Vec operator()(Vec v) const { return v*c + a.cross(v)*s + a*(a.dot(v)*(1-c)); }
};

// Explicit conversions keep sampling independent of the C++ library.
struct Stream {
    std::uint64_t state;
    double unit() {
        std::uint64_t x = (state += UINT64_C(0x9e3779b97f4a7c15));
        x = (x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        x = (x^(x>>27))*UINT64_C(0x94d049bb133111eb);
        return ((x^(x>>31)) >> 11)*0x1.0p-53;
    }
    double between(double a, double b) { return a+(b-a)*unit(); }
    int index(int n) { return static_cast<int>(unit()*n); }
    Vec ball(double scale=1) {
        Vec v;
        do { v={between(-1,1),between(-1,1),between(-1,1)}; } while(v.norm2()>1);
        return v*scale;
    }
    Rotation uniform_rotation() {
        // A uniform quaternion has a uniform direction and uniform mass on S^3.
        const double u=unit(), t=2*pi*unit(), p=2*pi*unit();
        Vec v{std::sqrt(1-u)*std::cos(t),std::sqrt(1-u)*std::sin(t),std::sqrt(u)*std::cos(p)};
        return {v.unit(), 2*std::acos(std::sqrt(u)*std::sin(p))};
    }
};

inline double dihedral(Vec i, Vec u, Vec v, Vec j) {
    const Vec e=(v-u).unit();
    Vec p=(i-u)-e*(i-u).dot(e), q=(j-v)-e*(j-v).dot(e);
    return std::atan2(e.dot(p.cross(q)),p.dot(q));
}

inline double distance2(const Points& a, const Points& b, const Graph& symmetry,
                        double cap=std::numeric_limits<double>::infinity()) {
    double best=cap*a.size();
    for (auto& mapping:symmetry) {
        double sum=0;
        for (size_t i=0;i<a.size();++i) {
            sum += (a[i]-b[mapping[i]]).norm2();
            if (sum>=best) break;
        }
        best=std::min(best,sum);
    }
    return best/a.size();
}
} // namespace rill
