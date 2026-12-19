#include "../rigid_api.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <unordered_map>
#include <vector>

namespace {

constexpr std::size_t stride = 11;
constexpr std::size_t roles = 10;
constexpr std::size_t radial_terms = 6;
constexpr std::size_t polar_terms = 10;
constexpr std::size_t burial_terms = 6;
constexpr std::size_t angular_terms = 13;
constexpr std::size_t polar_start = roles * roles * radial_terms;
constexpr std::size_t burial_start = polar_start + roles * polar_terms;
constexpr std::size_t angular_start = burial_start + roles * burial_terms;
constexpr std::size_t feature_count = angular_start + roles * angular_terms;
constexpr double cutoff = 7.;
constexpr double lattice_width = 7.01;

struct Vector {
    double x = 0.;
    double y = 0.;
    double z = 0.;

    Vector operator*(double scale) const { return {x * scale, y * scale, z * scale}; }

    Vector& operator+=(const Vector& b) {
        x += b.x;
        y += b.y;
        z += b.z;
        return *this;
    }

    double dot(const Vector& b) const { return x*b.x + y*b.y + z*b.z; }
};

constexpr std::array<int, 3> offsets = {-1, 0, 1};

struct Cell {
    std::int64_t x;
    std::int64_t y;
    std::int64_t z;
    bool operator==(const Cell&) const = default;
};

struct CellHash {
    std::size_t operator()(const Cell& cell) const {
        const auto hash = std::hash<std::int64_t>{};
        std::size_t key = hash(cell.x);
        key ^= hash(cell.y) + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
        key ^= hash(cell.z) + 0x9e3779b97f4a7c15ULL + (key << 6) + (key >> 2);
        return key;
    }
};

bool cell_for(const double* point, Cell& result) {
    const auto x = std::floor(point[0] / lattice_width);
    const auto y = std::floor(point[1] / lattice_width);
    const auto z = std::floor(point[2] / lattice_width);
    constexpr double limit = 0x1p52;
    if (std::abs(x) >= limit || std::abs(y) >= limit || std::abs(z) >= limit) {
        return false;
    }
    result = {static_cast<std::int64_t>(x), static_cast<std::int64_t>(y),
              static_cast<std::int64_t>(z)};
    return true;
}

class Neighbors {
    const double* protein;
    std::size_t count;
    bool linear = false;
    std::unordered_map<Cell, std::size_t, CellHash> heads;
    std::vector<std::size_t> next;

public:
    Neighbors(const double* protein, std::size_t count) : protein(protein), count(count), next(count) {
        heads.reserve(count);
        for (std::size_t i = count; i > 0; --i) {
            const auto atom = i - 1;
            Cell cell;
            if (!cell_for(protein + atom * stride, cell)) {
                linear = true;
                break;
            }
            const auto found = heads.try_emplace(cell, count).first;
            next[atom] = found->second;
            found->second = atom;
        }
    }

    template <typename Visitor>
    void visit(const double* ligand, Visitor&& score) const {
        const auto visit_atom = [&](std::size_t i) {
            const auto* p = protein + i * stride;
            const Vector delta = {p[0] - ligand[0], p[1] - ligand[1], p[2] - ligand[2]};
            const double squared = delta.dot(delta);
            if (squared < cutoff * cutoff) {
                score(i, p, delta, squared);
            }
        };
        Cell center;
        if (linear || !cell_for(ligand, center)) {
            for (std::size_t i = 0; i < count; ++i) {
                visit_atom(i);
            }
            return;
        }
        for (int dx : offsets) {
            for (int dy : offsets) {
                for (int dz : offsets) {
                    const auto it = heads.find({center.x + dx, center.y + dy, center.z + dz});
                    if (it == heads.end()) {
                        continue;
                    }
                    for (auto i = it->second; i != count; i = next[i]) {
                        visit_atom(i);
                    }
                }
            }
        }
    }
};

struct Axis {
    Vector direction;
    double confidence;

    explicit Axis(const double* row) {
        const double scale = std::max({.1, std::abs(row[3]), std::abs(row[4]), std::abs(row[5])});
        const Vector scaled = {row[3] / scale, row[4] / scale, row[5] / scale};
        const double epsilon = .1 / scale;
        const double square = scaled.dot(scaled);
        const double norm_squared = square + epsilon * epsilon;
        direction = scaled * (1. / std::sqrt(norm_squared));
        confidence = square / norm_squared;
    }

    double support(const Vector& to_partner, double sign) const {
        const double aligned = .5 * (1. + sign * direction.dot(to_partner));
        return 1. - confidence + confidence * aligned * aligned;
    }
};

struct Atom {
    Axis axis;
    bool hydrophobic;
    bool donor;
    bool acceptor;
    double charge;

    explicit Atom(const double* row)
        : axis(row), hydrophobic(row[7] != 0.), donor(row[8] != 0.),
          acceptor(row[9] != 0.), charge(row[10]) {}
};

struct FirstMoment {
    double mass = 0.;
    Vector vector;

    void add(double weight, const Vector& direction) {
        mass += weight;
        vector += direction * weight;
    }

    void add(const FirstMoment& other) {
        mass += other.mass;
        vector += other.vector;
    }
};

struct SecondMoment {
    double xx = 0., yy = 0., zz = 0., xy = 0., xz = 0., yz = 0.;

    void add(double weight, const Vector& direction) {
        const auto w = direction * weight;
        xx += w.x * direction.x;
        yy += w.y * direction.y;
        zz += w.z * direction.z;
        xy += w.x * direction.y;
        xz += w.x * direction.z;
        yz += w.y * direction.z;
    }

    void add(const SecondMoment& other) {
        xx += other.xx;
        yy += other.yy;
        zz += other.zz;
        xy += other.xy;
        xz += other.xz;
        yz += other.yz;
    }

    double dot(const SecondMoment& other) const {
        return xx*other.xx + yy*other.yy + zz*other.zz
            + 2.*(xy*other.xy + xz*other.xz + yz*other.yz);
    }

    double trace() const { return xx + yy + zz; }

    double anisotropy() const {
        const double mean = trace() / 3.;
        const double x = xx - mean, y = yy - mean, z = zz - mean;
        return x*x + y*y + z*z + 2.*(xy*xy + xz*xz + yz*yz);
    }
};

struct Residue {
    std::size_t generation = 0;
    FirstMoment packing, polar, hydrophobic;
    SecondMoment tensor;
    double donor = 0., acceptor = 0., polar_trace = 0.;
};

struct CrossMoments {
    double mass = 0., dot = 0.;

    void add(const FirstMoment& a, const FirstMoment& b) {
        mass += a.mass * b.mass;
        dot += a.vector.dot(b.vector);
    }
};

inline double square(double value) { return value * value; }

class Moments {
    std::vector<Residue> residues;
    std::vector<std::uint32_t> touched;
    std::size_t generation = 0;

public:
    explicit Moments(std::size_t count) : residues(count) { touched.reserve(count); }

    void reset() {
        ++generation;
        touched.clear();
    }

    Residue& at(std::uint32_t id) {
        auto& residue = residues[id];
        if (residue.generation != generation) {
            residue = {};
            residue.generation = generation;
            touched.push_back(id);
        }
        return residue;
    }

    void accumulate(double* polar_features, double* angular) const {
        FirstMoment packing, polar, hydrophobic;
        SecondMoment tensor;
        CrossMoments packing_cross, polar_cross, hydro_cross, mixed_cross;
        double tensor_cross = 0., polar_trace = 0.;
        double donor = 0., acceptor = 0., donor_cross = 0., acceptor_cross = 0.;

        // Merging residue groups counts distinct residues directly. Within-residue
        // atom pairs contribute to the single-atom moments, outside these cross sums.
        for (const auto id : touched) {
            const auto& r = residues[id];
            packing_cross.add(packing, r.packing);
            tensor_cross += tensor.dot(r.tensor);
            polar_cross.add(polar, r.polar);
            hydro_cross.add(hydrophobic, r.hydrophobic);
            mixed_cross.add(polar, r.hydrophobic);
            mixed_cross.add(hydrophobic, r.polar);
            donor_cross += donor * r.donor;
            acceptor_cross += acceptor * r.acceptor;
            packing.add(r.packing);
            tensor.add(r.tensor);
            polar.add(r.polar);
            hydrophobic.add(r.hydrophobic);
            polar_trace += r.polar_trace;
            donor += r.donor;
            acceptor += r.acceptor;
        }

        polar_features[8] += donor_cross / (1. + square(donor));
        polar_features[9] += acceptor_cross / (1. + square(acceptor));

        const double packing_norm = 1. + square(packing.mass);
        const double polar_norm = 1. + square(polar.mass);
        const double hydro_norm = 1. + square(hydrophobic.mass);
        const double mixed_norm = 1. + square(polar.mass + hydrophobic.mass);
        const double packing_dipole = packing.vector.dot(packing.vector);
        const double polar_dipole = polar.vector.dot(polar.vector);

        angular[0] += packing_dipole / packing_norm;
        angular[1] += tensor.anisotropy() / packing_norm;
        angular[2] += (packing.mass * tensor.trace() - packing_dipole) / packing_norm;
        angular[3] += packing_cross.mass / packing_norm;
        angular[4] += .25 * (packing_cross.mass - 2.*packing_cross.dot + tensor_cross) / packing_norm;
        angular[5] += .25 * (packing_cross.mass + 2.*packing_cross.dot + tensor_cross) / packing_norm;
        angular[6] += polar_dipole / polar_norm;
        angular[7] += (polar.mass * polar_trace - polar_dipole) / polar_norm;
        angular[8] += .5 * (polar_cross.mass - polar_cross.dot) / polar_norm;
        angular[9] += hydrophobic.vector.dot(hydrophobic.vector) / hydro_norm;
        angular[10] += .5 * (hydro_cross.mass - hydro_cross.dot) / hydro_norm;
        angular[11] += .5 * (mixed_cross.mass - mixed_cross.dot) / mixed_norm;
        angular[12] += .5 * (mixed_cross.mass + mixed_cross.dot) / mixed_norm;
    }
};

inline double bell(double x) { return std::exp(-x*x); }

inline double taper(double distance_squared) {
    if (distance_squared <= 36.) {
        return 1.;
    }
    const double t = cutoff - std::sqrt(distance_squared);
    return t*t*t*(10. + t*(-15. + 6.*t));
}

inline double soft_overlap(double gap) {
    const double value = gap + .24;
    const double root = std::hypot(value, .10);
    const double overlap = value > 0. ? .005 / (root + value) : .5 * (root - value);
    return square(overlap);
}

struct AtomSums {
    double donor_iso = 0., acceptor_iso = 0., donor_aligned = 0., acceptor_aligned = 0.;
    double donor_conflict = 0., acceptor_conflict = 0.;
    double density = 0., polar_density = 0., hydro_density = 0., ionic = 0.;

    void accumulate(const Atom& ligand, double* polar, double* burial) const {
        polar[0] += donor_iso;
        polar[1] += acceptor_iso;
        polar[2] += donor_aligned;
        polar[3] += acceptor_aligned;
        polar[4] += donor_conflict;
        polar[5] += acceptor_conflict;
        polar[6] += donor_aligned / (1. + donor_aligned);
        polar[7] += acceptor_aligned / (1. + acceptor_aligned);

        burial[0] += density;
        burial[1] += polar_density;
        burial[2] += hydro_density;
        const double buried = density / (1. + density);
        if (ligand.donor) {
            burial[3] += buried / (1. + donor_aligned);
        }
        if (ligand.acceptor) {
            burial[4] += buried / (1. + acceptor_aligned);
        }
        if (ligand.charge != 0.) {
            burial[5] += buried / (1. + ionic);
        }
    }
};

void score_contact(const double* p, const double* l, const Atom& protein, const Atom& ligand,
                   const Vector& delta, double dd, double* radial, AtomSums& sums, Residue& residue) {
    const double distance = std::sqrt(dd + 1.e-6);
    const Vector direction = delta * (1. / distance);
    const double gap = distance - p[6] - l[6];
    const double cut = taper(dd);
    const double contact = cut * bell((gap - .40) / .45);
    radial[0] += cut * soft_overlap(gap);
    radial[1] += cut * bell((gap + .75) / .35);
    radial[2] += cut * bell((gap + .20) / .36);
    radial[3] += contact;
    radial[4] += cut * bell((gap - 1.10) / .60);
    radial[5] += cut * bell((gap - 2.00) / .85);

    const double depth = gap - .80;
    const double burial = .5 * cut * (1. - depth / std::hypot(depth, .40));
    sums.density += burial;
    if (protein.donor || protein.acceptor || protein.charge != 0.) {
        sums.polar_density += burial;
    }
    if (protein.hydrophobic) {
        sums.hydro_density += burial;
        residue.hydrophobic.add(contact, direction);
    }
    residue.packing.add(contact, direction);
    residue.tensor.add(contact, direction);

    const bool compatible_donor = ligand.donor && protein.acceptor;
    const bool compatible_acceptor = ligand.acceptor && protein.donor;
    const bool conflicting_donor = ligand.donor && protein.donor && !protein.acceptor;
    const bool conflicting_acceptor = ligand.acceptor && protein.acceptor && !protein.donor;
    double polar = 0.;
    if (compatible_donor || compatible_acceptor || conflicting_donor || conflicting_acceptor) {
        const double isotropic = cut * bell((distance - 2.92) / .55);
        const double aligned = isotropic * protein.axis.support(direction, -1.)
            * ligand.axis.support(direction, 1.);
        if (compatible_donor) {
            sums.donor_iso += isotropic;
            sums.donor_aligned += aligned;
            residue.donor += aligned;
        }
        if (compatible_acceptor) {
            sums.acceptor_iso += isotropic;
            sums.acceptor_aligned += aligned;
            residue.acceptor += aligned;
        }
        if (conflicting_donor) {
            sums.donor_conflict += aligned;
        }
        if (conflicting_acceptor) {
            sums.acceptor_conflict += aligned;
        }
        if (compatible_donor || compatible_acceptor) {
            polar += aligned;
        }
    }
    if ((protein.charge < 0. && ligand.charge > 0.) || (protein.charge > 0. && ligand.charge < 0.)) {
        const double ionic = -protein.charge * ligand.charge * cut * bell((distance - 3.08) / 1.35);
        sums.ionic += ionic;
        polar += ionic;
    }
    if (polar > 0.) {
        residue.polar.add(polar, direction);
        residue.polar_trace += polar * direction.dot(direction);
    }
}

}  // namespace

FD_RIGID_API std::size_t fixed_dock_physics_feature_count() noexcept { return feature_count; }

// Output contains k zero-initialized rows of feature_count values.
FD_RIGID_API int fixed_dock_physics_compute(const double* protein, std::size_t n, const double* ligand,
                                            std::size_t k, std::size_t m, const std::uint8_t* p_types,
                                            const std::uint8_t* l_types, const std::uint32_t* residue_ids,
                                            std::size_t residue_count, double* output) noexcept {
    if (!n || !k || !m || !residue_count || !protein || !ligand || !p_types || !l_types || !residue_ids || !output)
        return 2;
    for (std::size_t i = 0; i < n; ++i)
        if (p_types[i] >= roles || residue_ids[i] >= residue_count) return 2;
    for (std::size_t i = 0; i < m; ++i)
        if (l_types[i] >= roles) return 2;
    try {
        const Neighbors neighbors(protein, n);
        std::vector<Atom> protein_atoms;
        protein_atoms.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            protein_atoms.emplace_back(protein + i * stride);
        }
        Moments moments(residue_count);
        for (std::size_t pose = 0; pose < k; ++pose) {
            double* features = output + pose * feature_count;
            for (std::size_t j = 0; j < m; ++j) {
                const auto* l = ligand + (pose * m + j) * stride;
                const Atom atom(l);
                const auto l_type = l_types[j];
                double* radial = features + l_type * roles * radial_terms;
                double* polar = features + polar_start + l_type * polar_terms;
                double* burial = features + burial_start + l_type * burial_terms;
                double* angular = features + angular_start + l_type * angular_terms;
                AtomSums sums;
                moments.reset();
                neighbors.visit(l, [&](std::size_t i, const double* p, const Vector& direction, double dd) {
                    score_contact(p, l, protein_atoms[i], atom, direction, dd,
                                  radial + p_types[i] * radial_terms, sums,
                                  moments.at(residue_ids[i]));
                });
                sums.accumulate(atom, polar, burial);
                moments.accumulate(polar, angular);
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return 1;
    } catch (...) {
        return 2;
    }
}
