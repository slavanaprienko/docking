#pragma once

#include "hydrogen.hpp"
#include "score_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace dock {

struct Vec {
    float x{}, y{}, z{};

    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec& operator+=(Vec b) { return *this = *this + b; }
    Vec& operator-=(Vec b) { return *this = *this - b; }
};

inline float dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec cross(Vec a, Vec b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline float length(Vec v) { return std::sqrt(dot(v, v)); }

inline float bond_dihedral(Vec parent, Vec child, Vec before, Vec after) {
    const auto bond = child - parent;
    const auto left = cross(bond, before - parent);
    const auto right = cross(bond, after - child);
    return std::atan2(dot(cross(left, right), bond) / std::max(length(bond), 1e-6f), dot(left, right));
}

struct Quaternion {
    float w{1};
    Vec v{};

    Quaternion operator*(Quaternion b) const {
        return {w*b.w - dot(v, b.v), b.v*w + v*b.w + cross(v, b.v)};
    }
    Vec rotate(Vec p) const {
        const Vec twice_cross = cross(v, p) * 2;
        return p + twice_cross*w + cross(v, twice_cross);
    }
    static Quaternion axis_angle(Vec unit_axis, float angle) {
        return {std::cos(angle * 0.5f), unit_axis * std::sin(angle * 0.5f)};
    }
    static Quaternion rotation_vector(Vec rotation) {
        const float angle = length(rotation);
        return angle < 1e-6f ? Quaternion{1, rotation * 0.5f}
                             : axis_angle(rotation * (1 / angle), angle);
    }
    Quaternion normalized() const {
        const float inverse_norm = 1 / std::sqrt(w*w + dot(v, v));
        return {w * inverse_norm, v * inverse_norm};
    }
};

enum class Type : unsigned {
    hydrogen, carbon, polar_carbon, nitrogen, nitrogen_donor, nitrogen_acceptor,
    nitrogen_both, oxygen, oxygen_donor, oxygen_acceptor, oxygen_both,
    sulfur, phosphorus, fluorine, chlorine, bromine, iodine, metal,
    sulfur_acceptor, positive_nitrogen, negative_oxygen, sulfonamide_nitrogen,
    positive_aprotic_nitrogen, histidinium_nitrogen,
    shared_aprotic_nitrogen, guanidinium_donor, guanidinium_aprotic,
    negative_nitrogen, negative_nitrogen_donor, negative_sulfur,
    carboxylate_oxygen, sulfonate_oxygen, phosphate_oxygen, count
};
inline constexpr auto type_count = static_cast<unsigned>(Type::count);
inline constexpr auto type_index(Type type) { return static_cast<unsigned>(type); }

struct Chemistry {
    float radius;
    bool hydrophobic, donor, acceptor;
    float charge{};
};
Chemistry chemistry(Type type);

enum class HotspotRole : unsigned { acceptor, donor, negative, positive };

struct Hotspot {
    Vec position;
    HotspotRole role;
    float width, strength;
};

std::vector<Hotspot> read_hotspots(const std::filesystem::path& path);

struct HydrationSite {
    Vec position;
    float occupancy{};
    std::array<Vec, 3> receptor_directions{};
    unsigned directions{};
};

std::vector<HydrationSite> read_hydration_sites(const std::filesystem::path& path);

enum class ContactKind : unsigned { donor, acceptor, positive, negative, hydrophobic };

struct ContactPoint {
    ContactKind kind;
    Vec position;
    Vec direction;
};

using ContactTriplet = std::array<ContactPoint, 3>;
std::vector<ContactTriplet> read_contact_triplets(const std::filesystem::path& path);

enum class ReceptorRole : std::uint8_t { other, backbone_polar, aromatic_carbon };

struct Atom {
    Vec position;
    Type type;
    unsigned group;
    Vec polar_axis{};
    ReceptorRole role{};
};

struct Torsion {
    unsigned parent_group;
    Vec pivot, axis;
    unsigned periodicity{3};
    float preference{};
    unsigned parent_atom{}, child_atom{};
    unsigned parent_reference{}, child_reference{};
};

struct ClashPair {
    unsigned first, second;
    float radius_sum, cutoff_squared;
};

struct PolarNeighbors {
    unsigned atom;
    std::array<unsigned, 3> neighbors;
    unsigned count;
};

inline constexpr float nonbonded_contact = 0.82f;
inline constexpr float one_four_contact = 0.76f;

struct Ligand {
    std::string id;
    std::vector<Atom> atoms;
    std::vector<unsigned> heavy_atoms;
    std::vector<Torsion> torsions;
    std::vector<ClashPair> clash_pairs;
    std::vector<std::string> names, elements;
    float rotation_scale;
    std::vector<std::vector<Vec>> alternate_geometries;
    std::vector<HydrogenRotor> hydrogen_rotors;
    std::vector<ClashPair> one_four_pairs;
    std::vector<PolarNeighbors> polar_neighbors;
    // Indexed by atom, including hydrogens. Preserve both CCD aromatic flags
    // for pose contacts without changing atom typing or rotatable bonds.
    std::vector<bool> aromatic;
};

struct Box {
    Vec center, size;
};

struct SearchOptions {
    unsigned starts = 96;
    unsigned steps = 36;
    unsigned modes = 9;
    unsigned conformers = 24;
    unsigned orientations = 64;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::uint64_t seed = 1;
    bool staged = false;
    bool diverse_conformers = false;
    bool guide_tail = false;
    float guide_score = 0;
    unsigned box_restart = 0;
    bool relax_box = false;
    bool iterative = false;
    unsigned basin_restart = 0;
    std::span<const HydrationSite> hydration_sites;
    float hydration_weight = 1;
    float water_bridge = 0;
    std::span<const ContactTriplet> contact_triplets;
    bool fragment_beam = false;

    void thorough(bool walks = false) {
        starts = 768;
        conformers = 120;
        orientations = 128;
        steps = 64;
        box_restart = 256;
        iterative = walks;
        basin_restart = walks ? 1536 : 128;
        diverse_conformers = true;
        relax_box = true;
        staged = false;
    }
};

struct Result {
    float score;
    std::vector<Vec> coordinates;
};

enum class LigandProtonation { from_file, infer, supplied };

std::vector<Atom> read_receptor(const std::filesystem::path& path, const std::string& chain);
Ligand read_ligand(const std::filesystem::path& path,
                   LigandProtonation protonation = LigandProtonation::from_file);
void read_ligand_batches(std::istream& input, const std::string& source, std::size_t batch_size,
                         const std::function<void(std::span<const Ligand>)>& consume,
                         LigandProtonation protonation = LigandProtonation::from_file);
void write_poses(const std::filesystem::path& path, const Ligand& ligand,
                 std::span<const Result> results, std::span<const float> packing_scores = {});

template<class Work>
void parallel_for(unsigned count, unsigned threads, const Work& work) {
    if (count < 2 || threads == 1) {
        for (unsigned i = 0; i < count; ++i) work(i);
        return;
    }
    std::atomic<unsigned> next{};
    std::atomic<bool> failed{};
    std::mutex failure_lock;
    std::exception_ptr failure;
    const auto worker = [&] {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) return;
                work(i);
            }
        } catch (...) {
            const std::lock_guard lock(failure_lock);
            if (!failure) failure = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    };
    std::vector<std::jthread> workers;
    workers.reserve(std::min(count, threads) - 1);
    for (unsigned i = 1; i < std::min(count, threads); ++i) workers.emplace_back(worker);
    worker();
    for (auto& thread : workers) thread.join();
    if (failure) std::rethrow_exception(failure);
}

struct GridSample {
    float score;
    Vec gradient;
};

struct SiteMarker {
    Vec position;
    unsigned element;
};

class Grid {
public:
    Grid(std::span<const Atom> receptor, Box box, float spacing,
         std::filesystem::path cache = {}, std::optional<ScoreWeights> weights = std::nullopt,
         std::span<const Hotspot> hotspots = {});
    Grid(std::span<const Atom> receptor, std::span<const Ligand> ligands,
         Box box, float spacing, unsigned threads);
    std::size_t prepare(std::span<const Ligand> ligands, unsigned threads);
    std::size_t prepare_all(unsigned threads);
    void add_pair_field(std::span<const float> coefficients, float strength, unsigned threads);
    void add_site_prior(std::span<const SiteMarker> marker, float strength, unsigned threads);
    bool permits_incremental_archive_maps(unsigned types, unsigned threads) const;
    GridSample sample(Type type, Vec position) const;
    std::vector<ScoreTerms> pose_terms(const Ligand& ligand, std::span<const Vec> heavy_coordinates) const;
    StrainWeights strain_weights() const {
        if (!weights_) return {};
        return {weights_->values[ligand_nonbonded], weights_->values[ligand_torsion],
                weights_->values[ligand_one_four]};
    }
    std::span<const Vec> anchors(Type type) const { return anchors_[type_index(type)]; }
    bool contains(Vec position, float tolerance = 0) const;
    std::size_t loaded_maps() const { return loaded_maps_; }
    std::size_t stored_maps() const { return stored_maps_; }

private:
    friend struct SeedSampler;
    friend class TemplatePacking;
    std::size_t prepare_types(const std::array<bool, type_count>& needed, unsigned threads);
    void fill_weighted_grid(std::span<const Type> types, unsigned threads);
    void refresh_anchors(Type type);
    static constexpr float wall_strength = 20;
    Vec minimum_, maximum_, spacing_, inverse_spacing_;
    std::array<int, 3> dimensions_;
    std::vector<Atom> sites_;
    std::array<std::vector<float>, type_count> values_;
    std::array<std::vector<Vec>, type_count> anchors_;
    std::filesystem::path cache_;
    std::optional<ScoreWeights> weights_;
    std::vector<Hotspot> hotspots_;
    std::size_t loaded_maps_{}, stored_maps_{};
};

#if defined(__GNUC__) || defined(__clang__)
[[gnu::always_inline]]
#endif
inline GridSample Grid::sample(Type type, Vec position) const {
    auto clamp = [](float x, float low, float high) {
        return std::fmax(low, std::fmin(x, high));
    };
    auto cell = [](float coordinate, float min, float inverse_step, int count) {
        struct Cell { int index; float fraction; };
        const float index = (coordinate - min) * inverse_step;
        const int base = std::min(static_cast<int>(index), count - 2);
        // The clamped position is at or above min, so the fraction is nonnegative.
        return Cell{base, std::fmin(index - base, 1.0f)};
    };
    const Vec p{clamp(position.x, minimum_.x, maximum_.x),
                clamp(position.y, minimum_.y, maximum_.y),
                clamp(position.z, minimum_.z, maximum_.z)};
    const Vec delta = position - p;
    const auto [nx, ny, nz] = dimensions_;
    const auto [x, fx] = cell(p.x, minimum_.x, inverse_spacing_.x, nx);
    const auto [y, fy] = cell(p.y, minimum_.y, inverse_spacing_.y, ny);
    const auto [z, fz] = cell(p.z, minimum_.z, inverse_spacing_.z, nz);
    // The grid memory limit keeps the number of cells below INT_MAX.
    const int stride_z = nx * ny;
    const int index = (z * ny + y) * nx + x;
    const auto* near = values_[type_index(type)].data() + index;
    const auto* far = near + stride_z;
    const float gx00 = near[1] - near[0], gx10 = near[nx + 1] - near[nx];
    const float gx01 = far[1] - far[0], gx11 = far[nx + 1] - far[nx];
    const float x00 = near[0] + fx * gx00, x10 = near[nx] + fx * gx10;
    const float x01 = far[0] + fx * gx01, x11 = far[nx] + fx * gx11;
    const float y0 = x00 + fy * (x10 - x00), y1 = x01 + fy * (x11 - x01);
    const float dx0 = gx00 + fy * (gx10 - gx00), dx1 = gx01 + fy * (gx11 - gx01);
    const Vec gradient{
        delta.x == 0 ? (dx0 + fz * (dx1 - dx0)) * inverse_spacing_.x : 2 * wall_strength * delta.x,
        delta.y == 0 ? ((1 - fz) * (x10 - x00) + fz * (x11 - x01)) * inverse_spacing_.y
                     : 2 * wall_strength * delta.y,
        delta.z == 0 ? (y1 - y0) * inverse_spacing_.z : 2 * wall_strength * delta.z,
    };
    return {y0 + fz * (y1 - y0) + wall_strength * dot(delta, delta), gradient};
}

// When requested, retain every valid refinement in start order before mode selection.
std::vector<Result> search(const Grid& grid, Box box, const Ligand& ligand,
                           const SearchOptions& options, std::vector<Result>* candidates = nullptr);

} // namespace dock
