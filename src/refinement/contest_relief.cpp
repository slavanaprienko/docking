#include "rigid_api.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
constexpr std::size_t stride = 11;
constexpr std::size_t scalar_width = 49, vector_width = 45;
constexpr std::size_t scalar_start = 38, vector_start = 35;
constexpr double cutoff = 7.;

struct Vec {
    double x{}, y{}, z{};
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec& operator+=(Vec b) { x += b.x; y += b.y; z += b.z; return *this; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    double norm() const { return std::sqrt(dot(*this)); }
    Vec unit() const {
        const auto length = norm();
        return length > 1.e-8 ? (*this) * (1. / length) : Vec{};
    }
    void write(float* out) const {
        out[0] = static_cast<float>(x); out[1] = static_cast<float>(y); out[2] = static_cast<float>(z);
    }
};

Vec xyz(const double* p) { return {p[0], p[1], p[2]}; }

struct Atom {
    Vec p, axis;
    double radius, hydro, donor, acceptor, charge;
    bool backbone, metal;
    Atom(const double* q, unsigned flags)
        : p(xyz(q)), axis(xyz(q + 3).unit()), radius(q[6]), hydro(q[7]), donor(q[8]),
          acceptor(q[9]), charge(q[10]), backbone(flags & 1u), metal(flags & 2u) {}
};

using Key = std::array<std::int64_t, 3>;
struct Hash {
    std::size_t operator()(Key a) const {
        return std::hash<std::int64_t>{}(a[0]) ^ (std::hash<std::int64_t>{}(a[1]) * 104729u)
             ^ (std::hash<std::int64_t>{}(a[2]) * 8191u);
    }
};

Key cell(Vec p) {
    return {static_cast<std::int64_t>(std::floor(p.x / cutoff)),
            static_cast<std::int64_t>(std::floor(p.y / cutoff)),
            static_cast<std::int64_t>(std::floor(p.z / cutoff))};
}

using Grid = std::unordered_map<Key, std::vector<Atom>, Hash>;

double smooth(double x) {
    const auto t = std::clamp(x, 0., 1.);
    return t * t * (3. - 2. * t);
}

double gaussian(double x) { return std::exp(-.5 * x * x); }

double facing(Vec axis, Vec desired) {
    return axis.dot(axis) > .5 ? smooth((axis.dot(desired) + .20) / .90) : 1.;
}

struct Channel {
    double mass{};
    Vec field;
    void add(double weight, Vec direction) {
        mass += std::abs(weight);
        field += direction * weight;
    }
    Vec normalized() const { return field * (1. / std::sqrt(1. + mass)); }
};

struct Local {
    std::array<Channel, 6> channels;
    double crowd{};
    Vec crowd_vector;
    double donor_satisfied{}, acceptor_satisfied{}, charge_satisfied{};

    void add(const Atom& a, const Atom& b) {
        const auto delta = b.p - a.p;
        const auto d2 = delta.dot(delta);
        if (d2 >= cutoff * cutoff) return;
        const auto d = std::sqrt(d2);
        const auto u = d > 0. ? delta * (1. / d) : Vec{};
        const auto gap = d - a.radius - b.radius;
        const double edge = smooth(cutoff - d);
        const double charge = a.charge * b.charge;
        const double complement = std::max(a.donor * b.acceptor, a.acceptor * b.donor);
        const double allowance = b.metal && a.acceptor > 0. ? .80
            : .24 + .20 * complement + .10 * std::clamp(-charge, 0., 1.);
        const auto pressure = std::max(0., -gap - allowance);
        auto& repel = channels[b.backbone ? 0 : 1];
        repel.mass += edge * pressure * pressure;
        repel.field += u * (-edge * pressure);

        const double g = (gap - .40) / .85;
        channels[2].add(edge * (.16 + .84 * a.hydro * b.hydro) * g * gaussian(g), u);
        channels[5].add(edge * std::tanh(-charge) * gaussian((d - 3.65) / 1.30), u);
        if (charge < 0.)
            charge_satisfied = std::max(charge_satisfied, edge * std::tanh(-charge) * gaussian((d - 3.25) / 1.0));

        const auto enclosed = edge * smooth((2.4 - gap) / 1.5);
        crowd += enclosed;
        crowd_vector += u * enclosed;
        if (complement <= 0. || b.metal) return;
        const auto rec_aim = facing(b.axis, u * -1.);
        const auto ligand_aim = facing(a.axis, u);
        const auto satisfied = edge * gaussian((d - 2.90) / .56) * rec_aim * ligand_aim;
        if (a.donor > 0.) donor_satisfied = std::max(donor_satisfied, b.acceptor * satisfied);
        if (a.acceptor > 0.) acceptor_satisfied = std::max(acceptor_satisfied, b.donor * satisfied);
        const auto away = b.axis.dot(b.axis) > .5 ? b.axis : u * -1.;
        const auto canonical_bond = delta + away * 2.90;
        const auto direction = canonical_bond * (1. / std::max(.45, canonical_bond.norm()));
        const auto proposal = edge * gaussian((d - 3.45) / 1.15)
            * (.10 + .90 * rec_aim) * (.40 + .60 * ligand_aim);
        channels[3].add(b.acceptor * proposal, direction);
        channels[4].add(b.donor * proposal, direction);
    }
};

void encode(const Atom& a, const Grid& grid, const std::vector<unsigned>& neighbors,
            const double* pose, float* scalar, float* vector) {
    Local local;
    const auto key = cell(a.p);
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                const auto found = grid.find({key[0] + i, key[1] + j, key[2] + k});
                if (found == grid.end()) continue;
                for (const auto& b : found->second) local.add(a, b);
            }
        }
    }
    const auto burial = local.crowd / (4. + local.crowd);
    const auto donor_need = a.donor * (1. - local.donor_satisfied);
    const auto acceptor_need = a.acceptor * (1. - local.acceptor_satisfied);
    const auto charge_need = std::min(1., std::abs(a.charge)) * (1. - local.charge_satisfied);
    const auto unsatisfied = burial * std::max({donor_need, acceptor_need, charge_need});
    const auto polar = std::max({a.donor, a.acceptor, std::min(1., std::abs(a.charge))});
    const std::array<double, 6> weights{1., 1., 1., donor_need, acceptor_need, 1.};
    std::array<Vec, 7> fields;
    for (std::size_t i = 0; i < local.channels.size(); ++i) {
        const auto& channel = local.channels[i];
        const auto mass = weights[i] * channel.mass;
        scalar[i] = static_cast<float>(std::log1p(mass));
        fields[i] = channel.field * (weights[i] / std::sqrt(1. + mass));
        fields[i].write(vector + i * 3);
    }
    fields[6] = local.crowd_vector * (-unsatisfied / std::sqrt(1. + local.crowd));
    fields[6].write(vector + 18);
    scalar[6] = static_cast<float>(unsatisfied);
    scalar[7] = static_cast<float>(a.donor * local.donor_satisfied);
    scalar[8] = static_cast<float>(a.acceptor * local.acceptor_satisfied);
    scalar[9] = static_cast<float>(polar * burial);

    const Vec relief = fields[0] + fields[1] + (fields[2] + fields[3] + fields[4]) * .5
                       + fields[5] * .30 + fields[6] * .5;
    const auto parallel = a.axis * a.axis.dot(relief);
    parallel.write(vector + 21);
    (relief - parallel).write(vector + 24);

    // Apply the mean bond-direction second moment without selecting a
    // neighbor or the sign of an eigenvector at a symmetric atom.
    double xx = 0., xy = 0., xz = 0., yy = 0., yz = 0., zz = 0.;
    unsigned count = 0;
    for (unsigned neighbor : neighbors) {
        const auto u = (a.p - xyz(pose + stride * neighbor)).unit();
        if (u.dot(u) < .5) continue;
        ++count;
        xx += u.x*u.x; xy += u.x*u.y; xz += u.x*u.z;
        yy += u.y*u.y; yz += u.y*u.z; zz += u.z*u.z;
    }
    const auto inverse = count ? (1. / count) : 0.;
    const Vec bonded{xx*relief.x + xy*relief.y + xz*relief.z,
                     xy*relief.x + yy*relief.y + yz*relief.z,
                     xz*relief.x + yz*relief.y + zz*relief.z};
    (bonded * inverse).write(vector + 27);
    const auto trace_square = (xx*xx + yy*yy + zz*zz + 2.*(xy*xy + xz*xz + yz*yz)) * inverse * inverse;
    scalar[10] = static_cast<float>(std::clamp((3. * trace_square - 1.) / 2., 0., 1.));
}
} // namespace

FD_RIGID_API int fixed_dock_contest_relief(const double* receptor, const std::uint8_t* flags, std::size_t protein_atoms,
                                   const double* ligand, std::size_t poses, std::size_t ligand_atoms,
                                   const std::int32_t* bonds, std::size_t bond_count, float* scalar, float* vector) {
    if (!receptor || !flags || !ligand || !bonds || !scalar || !vector || !poses || !ligand_atoms) return 2;
    try {
        Grid spatial;
        spatial.reserve(protein_atoms / 12 + 1);
        for (std::size_t i = 0; i < protein_atoms; ++i) {
            const Atom b(receptor + stride * i, flags[i]);
            spatial[cell(b.p)].push_back(b);
        }
        std::vector<std::vector<unsigned>> neighbors(ligand_atoms);
        for (std::size_t e = 0; e < bond_count; ++e) {
            const auto i = bonds[2 * e], j = bonds[2 * e + 1];
            if (i < 0 || j < 0 || static_cast<std::size_t>(std::max(i, j)) >= ligand_atoms || i == j) return 2;
            neighbors[i].push_back(static_cast<unsigned>(j));
            neighbors[j].push_back(static_cast<unsigned>(i));
        }
        for (std::size_t p = 0; p < poses; ++p) {
            const auto* pose = ligand + stride * p * ligand_atoms;
            for (std::size_t i = 0; i < ligand_atoms; ++i) {
                const auto row = p * ligand_atoms + i;
                encode(Atom(pose + stride * i, 0), spatial, neighbors[i], pose,
                       scalar + row * scalar_width + scalar_start,
                       vector + (row * vector_width + vector_start) * 3);
            }
        }
        return 0;
    } catch (...) {
        return 1;
    }
}
