#include "dock.hpp"
#include "guide_fit.hpp"
#include "historical_search.hpp"
#include "hydration.hpp"
#include "placement_guide.hpp"
#include "parallel_refine.hpp"

#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && !defined(__FAST_MATH__)
#include <arm_neon.h>
#define DOCKING_SCREEN_FOUR
#endif

#if defined(DOCKING_ARCHIVE_VECTOR) && defined(DOCKING_SCREEN_FOUR) && \
    defined(__apple_build_version__) && \
    __apple_build_version__ == 21000101 && defined(NDEBUG)
#define DOCKING_VECTOR_SEARCH_QUALIFIED
#endif

namespace dock {

#if defined(DOCKING_SCREEN_FOUR)
// Four seed orientations share one point and type. Refinement instead
// interpolates four successive atoms with independent types and slopes.
// In both cases keep the arithmetic order of Quaternion::rotate and Grid::sample.
struct SeedSampler {
    static_assert(std::is_standard_layout_v<Vec> && std::is_trivially_copyable_v<Vec>);
    static_assert(sizeof(Vec) == 3 * sizeof(float) && offsetof(Vec, y) == sizeof(float) &&
                  offsetof(Vec, z) == 2 * sizeof(float));
    // Copy exactly four contiguous Vecs into registers. TBL gathers each
    // coordinate as a group of four bytes without aliasing Vec as float[].
    static float32x4x3_t load(const Vec* points) {
        uint8x16x3_t raw;
        static_assert(sizeof(raw) == 4 * sizeof(Vec));
        std::memcpy(&raw, points, sizeof(raw));
        constexpr uint8x16_t x{0,1,2,3, 12,13,14,15, 24,25,26,27, 36,37,38,39};
        return {{vreinterpretq_f32_u8(vqtbl3q_u8(raw, x)),
                 vreinterpretq_f32_u8(vqtbl3q_u8(raw, x + 4)),
                 vreinterpretq_f32_u8(vqtbl3q_u8(raw, x + 8))}};
    }
    static void store(Vec* points, float32x4x3_t values) {
        const uint8x16x3_t xyz{{vreinterpretq_u8_f32(values.val[0]),
                                vreinterpretq_u8_f32(values.val[1]),
                                vreinterpretq_u8_f32(values.val[2])}};
        constexpr uint8x16_t a{0,1,2,3, 16,17,18,19, 32,33,34,35, 4,5,6,7};
        constexpr uint8x16_t b{20,21,22,23, 36,37,38,39, 8,9,10,11, 24,25,26,27};
        constexpr uint8x16_t c{40,41,42,43, 12,13,14,15, 28,29,30,31, 44,45,46,47};
        const uint8x16x3_t raw{{vqtbl3q_u8(xyz, a), vqtbl3q_u8(xyz, b), vqtbl3q_u8(xyz, c)}};
        std::memcpy(points, &raw, sizeof(raw));
    }
    using Four = float32x4_t;
    struct Points {
        Four x, y, z;
        Points operator+(Points b) const { return {x + b.x, y + b.y, z + b.z}; }
        Points operator*(Four s) const { return {x * s, y * s, z * s}; }
    };

    static Points cross(Points a, Points b) {
        return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
    }

    struct Rotation {
        Four w;
        Points v;
        Points rotate(Vec p) const {
            const Points a{vdupq_n_f32(p.x), vdupq_n_f32(p.y), vdupq_n_f32(p.z)};
            const auto twice_cross = cross(v, a) * vdupq_n_f32(2);
            return a + twice_cross*w + cross(v, twice_cross);
        }
    };

    using Maps = std::array<const float*, 4>;
    static const float* values(const Grid& grid, Type type) {
        return grid.values_[type_index(type)].data();
    }

    template<bool Gradient = false, class Source = std::conditional_t<Gradient, std::array<Type, 4>, Type>>
    static Four sample(const Grid& grid, Source type, Points position, Points* gradient = nullptr) {
        struct Cell { int32x4_t index; Four fraction, delta; };
        auto cell = [](Four point, float lo, float hi, float inverse_step, int count) {
            const Four bounded = vmaxnmq_f32(vdupq_n_f32(lo), vminnmq_f32(point, vdupq_n_f32(hi)));
            const Four index = (bounded - lo) * inverse_step;
            const auto base = vminq_s32(vcvtq_s32_f32(index), vdupq_n_s32(count - 2));
            const auto fraction = vminnmq_f32(index - vcvtq_f32_s32(base), vdupq_n_f32(1));
            return Cell{base, fraction, point - bounded};
        };
        const auto [nx, ny, nz] = grid.dimensions_;
        const auto x = cell(position.x, grid.minimum_.x, grid.maximum_.x, grid.inverse_spacing_.x, nx);
        const auto y = cell(position.y, grid.minimum_.y, grid.maximum_.y, grid.inverse_spacing_.y, ny);
        const auto z = cell(position.z, grid.minimum_.z, grid.maximum_.z, grid.inverse_spacing_.z, nz);
        const auto offset = (z.index * ny + y.index) * nx + x.index;
        const auto map = [&](unsigned j) {
            if constexpr (std::is_same_v<Source, Maps>) return type[j];
            else if constexpr (Gradient) return values(grid, type[j]);
            else return values(grid, type);
        };
        const auto interpolate = [&](int row, Four& dx) {
            const auto ab = vcombine_f32(vld1_f32(map(0) + offset[0] + row), vld1_f32(map(1) + offset[1] + row));
            const auto cd = vcombine_f32(vld1_f32(map(2) + offset[2] + row), vld1_f32(map(3) + offset[3] + row));
            const auto left = vuzp1q_f32(ab, cd), right = vuzp2q_f32(ab, cd);
            dx = right - left;
            return left + x.fraction * dx;
        };
        const int stride_z = nx * ny;
        Four gx00, gx10, gx01, gx11;
        const Four x00 = interpolate(0, gx00), x10 = interpolate(nx, gx10);
        const Four x01 = interpolate(stride_z, gx01), x11 = interpolate(stride_z + nx, gx11);
        const Four y0 = x00 + y.fraction * (x10 - x00), y1 = x01 + y.fraction * (x11 - x01);
        if constexpr (Gradient) {
            const Four dx0 = gx00 + y.fraction * (gx10 - gx00);
            const Four dx1 = gx01 + y.fraction * (gx11 - gx01);
            const auto slope = [](Four local, Four delta, float inverse_step) {
                return vbslq_f32(vceqzq_f32(delta), local * inverse_step, 2 * Grid::wall_strength * delta);
            };
            *gradient = {
                slope(dx0 + z.fraction * (dx1 - dx0), x.delta, grid.inverse_spacing_.x),
                slope((1 - z.fraction) * (x10 - x00) + z.fraction * (x11 - x01), y.delta, grid.inverse_spacing_.y),
                slope(y1 - y0, z.delta, grid.inverse_spacing_.z)
            };
        }
        const Four wall = x.delta*x.delta + y.delta*y.delta + z.delta*z.delta;
        return y0 + z.fraction * (y1 - y0) + Grid::wall_strength * wall;
    }
};
#endif

namespace {

using Vector = std::vector<float>;
constexpr float tau = 2 * std::numbers::pi_v<float>;

// Deterministic shifts of a Halton sequence. Samples are indexed by the job,
// so the candidate set does not depend on the number or schedule of workers.
float shift(std::uint64_t seed, std::uint64_t stream) {
    auto x = seed + 0x9e3779b97f4a7c15ULL * (stream + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return float((x ^ (x >> 31)) >> 40) * 0x1p-24f;
}

float halton(unsigned n, unsigned base, float offset) {
    const float inverse = 1.0f / base;
    float place = inverse;
    for (; n; n /= base) {
        offset += place * (n % base);
        place *= inverse;
    }
    return offset - std::floor(offset);
}

struct Transform {
    Quaternion rotation;
    Vec origin;
    Vec operator()(Vec p) const { return origin + rotation.rotate(p); }
};

// Each child rotates about a bond in the ORIGINAL coordinate system, then
// inherits its parent frame. Subtract the heavy centroid after articulation.
struct Geometry {
    std::vector<Transform> frames;
    std::vector<Vec> points;

    explicit Geometry(const Ligand& ligand)
        : frames(ligand.torsions.size() + 1), points(ligand.atoms.size()) {}

    Vec build(const Ligand& ligand, const Vector& angles, Quaternion rotation = {}) {
        frames[0] = {rotation, {}};
        for (unsigned j = 0; j < angles.size(); ++j) {
            const auto& t = ligand.torsions[j];
            const auto& parent = frames[t.parent_group];
            const auto q = parent.rotation * Quaternion::axis_angle(t.axis, angles[j]);
            frames[j + 1] = {q, parent(t.pivot) - q.rotate(t.pivot)};
        }
        Vec center{};
        for (const auto i : ligand.heavy_atoms) {
            const auto& atom = ligand.atoms[i];
            points[i] = frames[atom.group](atom.position);
            center += points[i];
        }
        return center * (1.0f / ligand.heavy_atoms.size());
    }
};

constexpr float contact = nonbonded_contact;

// Runs of eligible atom pairs share a left endpoint. If all four
// distances clear their thresholds, skip the corresponding scalar tests.
#if defined(DOCKING_SCREEN_FOUR)
struct ClashBlock {
    unsigned first, second, begin, end;
    float32x4_t cut;
};

std::vector<ClashBlock> clash_blocks(const Ligand& ligand) {
    std::vector<ClashBlock> blocks;
    const auto& pairs = ligand.clash_pairs;
    if (ligand.atoms.size() < 4 || pairs.empty()) return blocks;
    constexpr auto limit = std::numeric_limits<unsigned>::max();
    if (ligand.atoms.size() > limit || pairs.size() > limit) return {};
    const unsigned last = static_cast<unsigned>(ligand.atoms.size()) - 4;
    blocks.reserve(pairs.size() / 3);
    for (unsigned begin = 0; begin < pairs.size();) {
        const auto& p = pairs[begin];
        if (p.second >= ligand.atoms.size()) return {};
        const unsigned second = std::min(p.second, last);
        unsigned end = begin;
        auto cut = vdupq_n_f32(0);
        while (end < pairs.size() && pairs[end].first == p.first &&
               pairs[end].second >= second && pairs[end].second - second < 4) {
            const auto& pair = pairs[end++];
            const unsigned lane = pair.second - second;
            const float threshold = contact * contact * pair.cutoff_squared;
            if (!(threshold >= 0 && threshold <= 64)) return {};
            // Even if contraction differs, two sums of three nonnegative
            // squares below 65 differ by less than ten float ulps at 65.
            // Use 128 ulps of slack and check all borderline pairs below.
            cut[lane] = std::max(cut[lane], threshold + 0x1p-10f);
        }
        blocks.push_back({p.first, second, begin, end, cut});
        begin = end;
    }
    return blocks;
}
#else
struct ClashBlock {};
std::span<const ClashBlock> clash_blocks(const Ligand&) { return {}; }
#endif

// The same internal energy is used to rank conformers and to refine poses.
float internal(const Ligand& ligand, const Vector& angles, const std::vector<Vec>& points,
               std::span<Vec> gradients = {}, std::span<float> angular = {},
               [[maybe_unused]] std::span<const ClashBlock> blocks = {}, StrainWeights weights = {}) {
    float score = 0;
    const auto repulsion = [&](const auto& pair, float radius_scale, float weight) {
        const Vec d = points[pair.first] - points[pair.second];
        const float squared = dot(d, d);
        if (squared >= radius_scale * radius_scale * pair.cutoff_squared) return;
        const float distance = std::sqrt(squared + 1e-8f);
        const float overlap = radius_scale * pair.radius_sum - distance;
        score += (5 * weight) * overlap * overlap;
        if (!gradients.empty()) {
            const Vec g = d * ((-10 * weight) * overlap / distance);
            gradients[pair.first] += g;
            gradients[pair.second] -= g;
        }
    };
#if defined(DOCKING_SCREEN_FOUR)
    if (!blocks.empty()) {
        for (const auto& block : blocks) {
            const auto a = points[block.first];
            const auto b = SeedSampler::load(points.data() + block.second);
            const auto x = a.x - b.val[0];
            const auto y = a.y - b.val[1];
            const auto z = a.z - b.val[2];
            const auto squared = x*x + y*y + z*z;
            if (vminvq_u32(vcgeq_f32(squared, block.cut))) continue;
            for (unsigned i = block.begin; i < block.end; ++i)
                repulsion(ligand.clash_pairs[i], contact, weights.nonbonded);
        }
    } else
#endif
    {
        for (const auto& pair : ligand.clash_pairs) repulsion(pair, contact, weights.nonbonded);
    }
    if (weights.one_four > 0) {
        for (const auto& pair : ligand.one_four_pairs) repulsion(pair, one_four_contact, weights.one_four);
    }
    const float height = 0.1f * weights.torsion;
    for (unsigned i = 0; i < angles.size(); ++i) {
        const auto& t = ligand.torsions[i];
        const float phase = t.periodicity * (angles[i] - t.preference);
        score += height * (1 - std::cos(phase));
        if (!angular.empty()) angular[i] = height * t.periodicity * std::sin(phase);
    }
    return score;
}

bool close(const Ligand& ligand, const std::vector<Vec>& a,
           const std::vector<Vec>& b, float rmsd) {
    float remaining = rmsd * rmsd * ligand.heavy_atoms.size();
    for (const auto i : ligand.heavy_atoms) {
        const Vec d = a[i] - b[i];
        remaining -= dot(d, d);
        if (remaining <= 0) return false;
    }
    return true;
}

struct Conformer {
    Vector angles;
    std::vector<Vec> points;
    float strain;
    unsigned geometry{};
};

constexpr std::array conformer_radii{.45f, .12f};
constexpr std::size_t maximum_sketch_pairs = 64;

// Keep the native quota and its first few low-strain shapes without moving
// candidates out of the common pool before the diversity pass.
std::vector<unsigned> native_conformer_indices(const Ligand& ligand,
                                               std::span<const Conformer> pool, unsigned count) {
    std::vector<unsigned> order;
    std::vector<bool> chosen(pool.size());
    for (const auto radius : conformer_radii) {
        for (unsigned i = 0; i < pool.size(); ++i) {
            if (chosen[i] || std::ranges::any_of(order, [&](auto j) {
                return close(ligand, pool[i].points, pool[j].points, radius);
            })) continue;
            order.push_back(i);
            chosen[i] = true;
            if (order.size() == count) return order;
        }
    }
    return order;
}

std::vector<std::array<unsigned, 2>> distance_sketch_pairs(const Ligand& ligand) {
    std::vector<std::array<unsigned, 2>> candidates;
    for (std::size_t i = 0; i < ligand.heavy_atoms.size(); ++i) {
        const auto a = ligand.heavy_atoms[i];
        for (std::size_t j = i + 1; j < ligand.heavy_atoms.size(); ++j) {
            const auto b = ligand.heavy_atoms[j];
            if (ligand.atoms[a].group == ligand.atoms[b].group) continue;
            const auto d = ligand.atoms[a].position - ligand.atoms[b].position;
            if (dot(d, d) >= 2.4f * 2.4f) candidates.push_back({a, b});
        }
    }
    if (candidates.size() <= maximum_sketch_pairs) return candidates;
    std::vector<std::array<unsigned, 2>> pairs;
    for (std::size_t i = 0; i < maximum_sketch_pairs; ++i)
        pairs.push_back(candidates[i * (candidates.size() - 1) / (maximum_sketch_pairs - 1)]);
    return pairs;
}

std::vector<Conformer> diverse_conformers(const Ligand& ligand, std::vector<Conformer> pool, unsigned count) {
    const auto native = native_conformer_indices(ligand, pool, count);
    const auto pairs = distance_sketch_pairs(ligand);
    const auto materialize = [&](std::span<const unsigned> indices) {
        std::vector<Conformer> selected;
        selected.reserve(indices.size());
        for (const auto i : indices) selected.push_back(std::move(pool[i]));
        return selected;
    };
    if (pairs.empty() || native.size() < 2) return materialize(native);

    const float best_strain = std::ranges::min_element(pool, {}, &Conformer::strain)->strain;
    std::vector<std::array<float, maximum_sketch_pairs>> signatures(pool.size());
    std::vector<float> penalties(pool.size());
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const float excess = pool[i].strain - best_strain;
        const float penalty = 1 + .35f * excess;
        penalties[i] = excess <= 2.5f ? penalty * penalty : std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < pairs.size(); ++j) {
            const auto [a, b] = pairs[j];
            signatures[i][j] = length(pool[i].points[a] - pool[i].points[b]);
        }
    }
    std::vector<unsigned> chosen;
    std::vector<bool> used(pool.size());
    std::vector<float> distances(pool.size(), std::numeric_limits<float>::infinity());
    const auto add = [&](unsigned pick) {
        chosen.push_back(pick);
        used[pick] = true;
        for (std::size_t i = 0; i < signatures.size(); ++i) {
            if (used[i] || !std::isfinite(penalties[i])) continue;
            float squared = 0;
            for (std::size_t j = 0; j < pairs.size(); ++j) {
                const float difference = signatures[i][j] - signatures[pick][j];
                squared += difference * difference;
            }
            distances[i] = std::min(distances[i], squared);
        }
    };
    // Keep the ideal shape and the first quarter of the native selection.
    // Remaining shapes trade internal strain against their minimum distance
    // from the selected set. Pair distances are invariant to rigid motion.
    const std::size_t elites = (native.size() + 3) / 4;
    for (std::size_t i = 0; i < elites; ++i) add(native[i]);
    const float minimum_distance = .02f * .02f * pairs.size();
    while (chosen.size() < native.size()) {
        unsigned best = unsigned(pool.size());
        float merit = -1;
        for (unsigned i = 0; i < pool.size(); ++i) {
            if (used[i] || !std::isfinite(penalties[i]) || distances[i] < minimum_distance) continue;
            const float candidate = distances[i] / penalties[i];
            if (candidate > merit) {
                best = i;
                merit = candidate;
            }
        }
        if (best == pool.size()) break;
        add(best);
    }
    for (const auto i : native) {
        if (chosen.size() == native.size()) break;
        if (!used[i]) chosen.push_back(i);
    }
    return materialize(chosen);
}

// An inverted ring has different torsion axes, even for the same bond graph.
// Keep the alternate frame for every refinement and final hydrogen placement.
Ligand alternate(const Ligand& source, const std::vector<Vec>& positions) {
    Ligand variant{};
    variant.atoms = source.atoms;
    variant.heavy_atoms = source.heavy_atoms;
    variant.clash_pairs = source.clash_pairs;
    variant.one_four_pairs = source.one_four_pairs;
    variant.torsions = source.torsions;
    Vec center{};
    for (const auto i : variant.heavy_atoms) center += positions[i];
    center = center * (1.0f / variant.heavy_atoms.size());
    for (unsigned i = 0; i < variant.atoms.size(); ++i)
        variant.atoms[i].position = positions[i] - center;
    for (auto& t : variant.torsions) {
        t.pivot = variant.atoms[t.parent_atom].position;
        const Vec axis = variant.atoms[t.child_atom].position - t.pivot;
        t.axis = axis * (1 / length(axis));
    }
    float radius = 0;
    for (const auto i : variant.heavy_atoms) {
        const Vec p = variant.atoms[i].position;
        radius += dot(p, p);
    }
    variant.rotation_scale = 1 / std::max(1.0f, std::sqrt(radius / variant.heavy_atoms.size()));
    return variant;
}

std::vector<Conformer> conformers(const Ligand& ligand, const SearchOptions& options, StrainWeights weights = {}) {
    Geometry geometry(ligand);
    std::vector<Conformer> pool;
    Vector angles(ligand.torsions.size());
    auto add = [&] {
        const Vec center = geometry.build(ligand, angles);
        const float strain = internal(ligand, angles, geometry.points, {}, {}, {}, weights);
        for (const auto i : ligand.heavy_atoms) geometry.points[i] -= center;
        pool.push_back({angles, geometry.points, strain});
    };
    add(); // Preserve the supplied ideal conformer.
    if (angles.empty() || options.conformers <= 1) return pool;

    // First explore changes to single bonds. Then stratify over joint rotamer
    // states with a narrow angular spread and occasional broader samples.
    std::vector<unsigned> bases;
    for (unsigned p = 2; bases.size() < angles.size(); ++p) {
        if (std::ranges::none_of(bases, [p](unsigned q) { return p % q == 0; }))
            bases.push_back(p);
    }
    for (unsigned j = 0; j < angles.size(); ++j) {
        const auto& t = ligand.torsions[j];
        for (unsigned k = 1; k < t.periodicity; ++k) {
            angles[j] = t.preference + tau * k / t.periodicity;
            add();
        }
        angles[j] = 0;
    }
    for (unsigned n = 1; n <= options.conformers * 6; ++n) {
        for (unsigned j = 0; j < angles.size(); ++j) {
            const auto& t = ligand.torsions[j];
            const unsigned states = std::max(1u, t.periodicity);
            const float u = halton(n, bases[j], shift(options.seed, j)) * states;
            const float well = std::floor(u);
            const float spread = n % 4 ? 0.25f : 0.85f;
            angles[j] = t.preference + tau * (well + spread * (u - well - 0.5f)) / states;
        }
        add();
    }
    std::stable_sort(pool.begin() + 1, pool.end(),
                     [](const auto& a, const auto& b) { return a.strain < b.strain; });
    if (options.diverse_conformers) return diverse_conformers(ligand, std::move(pool), options.conformers);
    std::vector<Conformer> selected;
    for (float radius : conformer_radii) {
        for (auto& candidate : pool) {
            if (candidate.points.empty()) continue;
            if (std::ranges::any_of(selected, [&](const auto& other) {
                return close(ligand, candidate.points, other.points, radius);
            })) continue;
            selected.push_back(std::move(candidate));
            if (selected.size() == options.conformers) return selected;
        }
    }
    return selected;
}

Quaternion align(Vec a, Vec b) {
    // Both arguments are unit vectors. The antipodal case has no unique axis.
    const float w = 1 + dot(a, b);
    if (w > 1e-6f) return Quaternion{w, cross(a, b)}.normalized();
    const Vec axis = cross(a, std::abs(a.x) < 0.8f ? Vec{1, 0, 0} : Vec{0, 1, 0});
    return {0, axis * (1 / length(axis))};
}

struct Seed {
    Transform pose; // origin is the desired centroid of this conformer
    unsigned conformer;
    float score;
};

struct AnchorPair { unsigned a, b; };

std::vector<AnchorPair> anchor_pairs(const Grid& grid, const Ligand& ligand,
                                     const Conformer& conformer) {
    std::vector<AnchorPair> pairs;
    std::vector<unsigned> available, polar;
    for (const auto i : ligand.heavy_atoms) {
        const auto type = ligand.atoms[i].type;
        if (grid.anchors(type).empty()) continue;
        available.push_back(i);
        const auto c = chemistry(type);
        if (c.donor || c.acceptor) polar.push_back(i);
    }
    for (const auto a : polar.empty() ? available : polar) {
        for (const auto b : available) {
            const Vec d = conformer.points[a] - conformer.points[b];
            if (dot(d, d) >= 6.25f) pairs.push_back({a, b});
        }
    }
    if (pairs.empty()) for (const auto a : available) pairs.push_back({a, a});
    return pairs;
}

struct Orientation {
    Quaternion rotation;
    Vec offset;
    float pair, rank;
    std::array<float, 3> sine, cosine;
};

Orientation orientation(unsigned ci, unsigned n, std::uint64_t seed) {
    constexpr unsigned primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23};
    auto draw = [&](unsigned d) {
        return halton(n, primes[d], shift(seed, (std::uint64_t(ci) + 1) * 16 + d));
    };
    const float u = draw(0), a = tau * draw(1), b = tau * draw(2);
    const float x = std::sqrt(1 - u), y = std::sqrt(u);
    const Quaternion q{y * std::cos(b), {x * std::sin(a), x * std::cos(a), y * std::sin(b)}};
    Orientation sample{q, {draw(3) - .5f, draw(4) - .5f, draw(5) - .5f},
                       draw(6), draw(7), {}, {}};
    const float roll = draw(8);
    for (unsigned k = 0; k < 3; ++k) {
        const float half = (tau * (roll + k) / 3) * .5f;
        sample.sine[k] = std::sin(half);
        sample.cosine[k] = std::cos(half);
    }
    return sample;
}

// The restart has a separate cache so streaming ligands can reuse both schedules.
template<bool BoxRestart = false>
std::span<const Orientation> orientation_schedule(const SearchOptions& options, unsigned count) {
    if (count > 4096) return {};
    struct Schedule {
        unsigned orientations{};
        std::uint64_t seed{};
        std::vector<Orientation> values;
    };
    // The calling thread populates this schedule before any workers read it.
    // Only the seed and orientation count change its indexed sample values.
    static thread_local Schedule cache;
    if (cache.orientations != options.orientations || cache.seed != options.seed) {
        cache.values.clear();
        cache.orientations = options.orientations;
        cache.seed = options.seed;
    }
    cache.values.reserve(count);
    for (unsigned i = cache.values.size(); i < count; ++i)
        cache.values.push_back(orientation(i / options.orientations,
                                          i % options.orientations + 1, options.seed));
    return std::span<const Orientation>(cache.values).first(count);
}

// Return the best acceptable second anchor. Ties use the earliest original index.
std::optional<Vec> paired_anchor(std::span<const Vec> second, Vec p, float target, Vec center) {
#if defined(DOCKING_SCREEN_FOUR)
    // The standard grid retains up to 48 ranked anchors of each type.
    constexpr unsigned count = 48;
    if (second.size() == count) {
        static constexpr auto ranks = [] {
            std::array<float, count> values{};
            for (unsigned k = 0; k < count; ++k) values[k] = 0.6f * k / count;
            return values;
        }();
        using Four = SeedSampler::Four;
        auto best = vdupq_n_f32(6.0f);
        auto index = vdupq_n_u32(count);
        const uint32x4_t lane{0, 1, 2, 3};
        for (unsigned k = 0; k < count; k += 4) {
            const auto q = SeedSampler::load(second.data() + k);
            const Four x = q.val[0] - p.x, y = q.val[1] - p.y, z = q.val[2] - p.z;
            const auto distance = vsqrtq_f32(x*x + y*y + z*z);
            const Four error = distance - target;
            const Four a = (q.val[0] + p.x) * 0.5f - center.x;
            const Four b = (q.val[1] + p.y) * 0.5f - center.y;
            const Four c = (q.val[2] + p.z) * 0.5f - center.z;
            const Four cost = error * error + vld1q_f32(ranks.data() + k) + 0.02f * (a*a + b*b + c*c);
            const auto take = vandq_u32(vcgeq_f32(distance, vdupq_n_f32(1.5f)), vcltq_f32(cost, best));
            best = vbslq_f32(take, cost, best);
            index = vbslq_u32(take, lane + k, index);
        }
        const auto winners = vceqq_f32(best, vdupq_n_f32(vminvq_f32(best)));
        const auto pick = vminvq_u32(vbslq_u32(winners, index, vdupq_n_u32(count)));
        if (pick != count) return second[pick];
        return std::nullopt;
    }
#endif
    float best = std::numeric_limits<float>::infinity();
    Vec tip{};
    for (unsigned k = 0; k < second.size(); ++k) {
        const float distance = length(second[k] - p);
        if (distance < 1.5f) continue;
        const float error = distance - target;
        const Vec delta = (second[k] + p) * 0.5f - center;
        const float cost = error * error + 0.6f * k / second.size() + 0.02f * dot(delta, delta);
        if (cost < best) { best = cost; tip = second[k]; }
    }
    if (best < 6) return tip;
    return std::nullopt;
}

// One orientation trial includes center and displaced controls, a one-point
// correspondence, and three rolls about a matched two-point correspondence.
constexpr unsigned placements = 6;
template <typename Place>
void place_seeds(const Grid& grid, Box box, const Ligand& ligand, const Conformer& c,
                 std::span<const AnchorPair> pairs, unsigned n,
                 const Orientation& sample, const Place& place) {
    const Quaternion q = sample.rotation;
    const Vec offset{box.size.x * sample.offset.x, box.size.y * sample.offset.y,
                     box.size.z * sample.offset.z};
    const auto translated = [&](Vec third) {
        place(q, std::array{box.center, box.center + offset * (n % 3 ? 0.35f : 0.82f), third});
    };
    if (!pairs.empty()) {
        const auto [i, j] = pairs[std::size_t(sample.pair * pairs.size()) % pairs.size()];
        const auto first = grid.anchors(ligand.atoms[i].type);
        const float rank = sample.rank;
        const Vec p = first[std::size_t(rank * rank * first.size()) % first.size()];
        translated(p - q.rotate(c.points[i]));
        if (i != j) {
            const auto second = grid.anchors(ligand.atoms[j].type);
            const Vec segment = c.points[j] - c.points[i];
            const float target = length(segment);
            if (const auto match = paired_anchor(second, p, target, box.center)) {
                const Vec tip = *match;
                const Vec axis = (tip - p) * (1 / length(tip - p));
                const auto swing = align(segment * (1 / target), axis);
                const Vec mid = (c.points[i] + c.points[j]) * 0.5f;
                for (unsigned k = 0; k < 3; ++k) {
                    const auto r = Quaternion{sample.cosine[k], axis * sample.sine[k]} * swing;
                    place(r, std::array{(p + tip) * 0.5f - r.rotate(mid)});
                }
                return;
            }
        }
    } else {
        translated(box.center - offset * 0.55f);
    }
    place(q, std::array{box.center + offset * -0.24f, box.center + offset * 0.15f,
                        box.center + offset * 0.65f});
}

void screen(const Grid& grid, Box box, const Ligand& ligand, const Conformer& c,
            unsigned ci, std::span<const AnchorPair> pairs, unsigned n,
            const Orientation& sample, Seed* out) {
    // The first three placements share a rotation. Accumulate scores in
    // the original atom order, rotating each point just once per group.
    auto place = [&]<std::size_t N>(Quaternion rotation, std::array<Vec, N> origins) {
        std::array<float, N> score;
        score.fill(c.strain);
        for (const auto i : ligand.heavy_atoms) {
            const auto point = rotation.rotate(c.points[i]);
            for (unsigned k = 0; k < N; ++k) {
                const float e = grid.sample(ligand.atoms[i].type, origins[k] + point).score;
                // A single contact can often be relieved during refinement.
                score[k] += e > 1 ? std::sqrt(e) : e;
            }
        }
        for (unsigned k = 0; k < N; ++k)
            *out++ = {{rotation, origins[k]}, ci, score[k]};
    };
    place_seeds(grid, box, ligand, c, pairs, n, sample, place);
}

#if defined(DOCKING_SCREEN_FOUR)
void screen_four(const Grid& grid, Box box, const Ligand& ligand, const Conformer& c,
                 unsigned ci, std::span<const AnchorPair> pairs, unsigned n,
                 const Orientation* samples, Seed* out) {
    // Construct all placements with the same scalar anchor search. Each
    // lane writes to its original job slot, preserving the tie order.
    for (unsigned j = 0; j < 4; ++j) {
        auto* dest = out + j * placements;
        const auto record = [&](Quaternion q, auto origins) {
            for (const auto p : origins) *dest++ = {{q, p}, ci, c.strain};
        };
        place_seeds(grid, box, ligand, c, pairs, n + j, samples[j], record);
    }
    using Four = SeedSampler::Four;
    const auto gather = [&](unsigned k, auto pick) {
        return Four{pick(out[k].pose), pick(out[k + placements].pose),
                    pick(out[k + 2 * placements].pose), pick(out[k + 3 * placements].pose)};
    };
    auto group = [&]<unsigned N>(unsigned first) {
        const SeedSampler::Rotation rotation{
            gather(first, [](auto t) { return t.rotation.w; }),
            {gather(first, [](auto t) { return t.rotation.v.x; }),
             gather(first, [](auto t) { return t.rotation.v.y; }),
             gather(first, [](auto t) { return t.rotation.v.z; })}};
        std::array<SeedSampler::Points, N> origins;
        std::array<Four, N> score;
        for (unsigned k = 0; k < N; ++k) {
            origins[k] = {gather(first + k, [](auto t) { return t.origin.x; }),
                          gather(first + k, [](auto t) { return t.origin.y; }),
                          gather(first + k, [](auto t) { return t.origin.z; })};
            score[k] = vdupq_n_f32(c.strain);
        }
        for (const auto i : ligand.heavy_atoms) {
            const auto point = rotation.rotate(c.points[i]);
            for (unsigned k = 0; k < N; ++k) {
                const auto e = SeedSampler::sample(grid, ligand.atoms[i].type, origins[k] + point);
                const auto soften = vcgtq_f32(e, vdupq_n_f32(1));
                const auto root = vsqrtq_f32(vmaxnmq_f32(e, vdupq_n_f32(0)));
                score[k] += vbslq_f32(soften, root, e);
            }
        }
        for (unsigned k = 0; k < N; ++k)
            for (unsigned j = 0; j < 4; ++j)
                out[first + k + j * placements].score = score[k][j];
    };
    // The first three origins share a rotation. Each of the final three
    // can use a different roll depending on the anchor matches in that lane.
    group.template operator()<3>(0);
    for (unsigned k = 3; k < placements; ++k) group.template operator()<1>(k);
}
#endif

std::vector<Seed> select_starts(const Ligand& ligand, const std::vector<Conformer>& shapes,
                               const std::vector<Seed>& pool, std::vector<std::size_t>& order,
                               unsigned limit, float minimum_radius) {
    // If few distinct poses exist, spend the budget on closer neighbors.
    std::vector<Seed> chosen;
    std::vector<std::vector<Vec>> positions;
    std::vector<Vec> trial(ligand.atoms.size());
    for (float radius : {1.6f, 0.75f, minimum_radius}) {
        for (auto& k : order) {
            if (k == pool.size()) continue;
            const auto& s = pool[k];
            for (const auto i : ligand.heavy_atoms)
                trial[i] = s.pose(shapes[s.conformer].points[i]);
            if (radius && std::ranges::any_of(positions, [&](const auto& other) {
                    return close(ligand, trial, other, radius);
                })) continue;
            k = pool.size();
            chosen.push_back(s);
            if (chosen.size() == limit) return chosen;
            positions.push_back(trial);
        }
    }
    return chosen;
}

// Keel: condition the largest rigid fragment on the receptor, then grow
// independently articulated ligands from a diverse set of fragment placements.
constexpr unsigned fragment_roots = 32;
constexpr unsigned fragment_width = 6;

struct FragmentClash {
    unsigned atom, previous_atom;
    float radius, cutoff_squared, weight;
};

struct FragmentGroup {
    std::vector<unsigned> atoms;
    std::vector<FragmentClash> clashes;
    Vector angles;
};

std::vector<Seed> fragment_root_poses(const Grid& grid, Box box, const Ligand& ligand,
                                      const SearchOptions& options, const FragmentGroup& root,
                                      const std::vector<Conformer>& shapes, const std::vector<Seed>& starts,
                                      std::span<const std::size_t> native_order, Vec& center) {
    Ligand fragment;
    fragment.atoms = ligand.atoms;
    fragment.heavy_atoms = root.atoms;
    std::vector<Conformer> root_shapes(1);
    auto& shape = root_shapes.front();
    shape.points.resize(ligand.atoms.size());
    for (const auto i : root.atoms) center += ligand.atoms[i].position;
    center = center * (1.0f / root.atoms.size());
    for (const auto i : root.atoms) shape.points[i] = ligand.atoms[i].position - center;
    const auto pairs = anchor_pairs(grid, fragment, shape);
    const auto score = [&](const Transform& pose) {
        float energy = 0;
        for (const auto i : root.atoms)
            energy += grid.sample(ligand.atoms[i].type, pose(shape.points[i])).score;
        return energy;
    };

    constexpr unsigned orientations = 1024;
    std::vector<Seed> pool(orientations * placements);
    parallel_for(orientations, options.threads, [&](unsigned job) {
        auto* out = pool.data() + job * placements;
        const auto sample = orientation(0, job + 1, options.seed + 0x4b45454c);
        const auto place = [&](Quaternion rotation, auto origins) {
            for (const auto origin : origins) {
                const Transform pose{rotation, origin};
                *out++ = {pose, 0, score(pose)};
            }
        };
        place_seeds(grid, box, fragment, shape, pairs, job + 1, sample, place);
    });

    // Recenter the native placements on the root of their articulated shape.
    // Alternate ring geometries use different coordinate frames.
    unsigned retained = 0;
    for (const auto index : native_order) {
        const auto& seed = starts[index];
        const auto& native_shape = shapes[seed.conformer];
        if (native_shape.geometry != 0) continue;
        Vec local_center{};
        for (const auto i : root.atoms) local_center += native_shape.points[i];
        local_center = local_center * (1.0f / root.atoms.size());
        const Transform pose{seed.pose.rotation, seed.pose(local_center)};
        pool.push_back({pose, 0, score(pose)});
        if (++retained == 96) break;
    }

    std::vector<std::size_t> order;
    for (std::size_t j = 0; j < pool.size(); ++j)
        if (std::isfinite(pool[j].score)) order.push_back(j);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return pool[a].score < pool[b].score;
    });
    order.resize(std::min(order.size(), std::size_t(fragment_roots) * 24));
    return select_starts(fragment, root_shapes, pool, order, fragment_roots, .35f);
}

struct FragmentState {
    Vector angles;
    std::vector<Transform> frames;
    std::vector<Vec> points;
    float score;
};

struct FragmentExtension {
    unsigned parent;
    float angle;
    Transform frame;
    float score;
};

std::vector<FragmentState> grow_fragments(const Grid& grid, const Ligand& ligand,
                                          std::span<const FragmentGroup> groups,
                                          Transform root_frame, float root_score) {
    const auto weights = grid.strain_weights();
    FragmentState root{Vector(ligand.torsions.size()), std::vector<Transform>(groups.size()),
                       std::vector<Vec>(ligand.atoms.size()), root_score};
    root.frames[0] = root_frame;
    for (const auto i : groups[0].atoms) root.points[i] = root_frame(ligand.atoms[i].position);
    std::vector<FragmentState> beam;
    beam.push_back(std::move(root));
    std::vector<Vec> new_points(ligand.atoms.size());

    for (unsigned g = 1; g < groups.size(); ++g) {
        const auto& group = groups[g];
        const auto& t = ligand.torsions[g - 1];
        std::vector<FragmentExtension> extensions;
        extensions.reserve(beam.size() * group.angles.size());
        for (unsigned parent = 0; parent < beam.size(); ++parent) {
            const auto& state = beam[parent];
            const auto& frame = state.frames[t.parent_group];
            for (const float angle : group.angles) {
                const auto q = frame.rotation * Quaternion::axis_angle(t.axis, angle);
                const Transform child{q, frame(t.pivot) - q.rotate(t.pivot)};
                const float phase = t.periodicity * (angle - t.preference);
                float score = state.score + .1f * weights.torsion * (1 - std::cos(phase));
                for (const auto i : group.atoms) {
                    new_points[i] = child(ligand.atoms[i].position);
                    score += grid.sample(ligand.atoms[i].type, new_points[i]).score;
                }
                // The energy of each intergroup pair enters when its second
                // group is assigned, using the same repulsion as internal().
                for (const auto& pair : group.clashes) {
                    const Vec d = new_points[pair.atom] - state.points[pair.previous_atom];
                    const float squared = dot(d, d);
                    if (squared >= pair.cutoff_squared) continue;
                    const float overlap = pair.radius - std::sqrt(squared + 1e-8f);
                    score += pair.weight * overlap * overlap;
                }
                if (std::isfinite(score)) extensions.push_back({parent, angle, child, score});
            }
        }
        std::stable_sort(extensions.begin(), extensions.end(), [](const auto& a, const auto& b) {
            return a.score < b.score;
        });

        // Angle-space diversity also preserves rotations of groups whose only
        // heavy atom lies on the torsion axis but whose descendants can move.
        const auto angular_distance = [&](const FragmentExtension& a, const FragmentExtension& b) {
            const float delta = std::remainder(a.angle - b.angle, tau);
            float squared = delta * delta;
            for (unsigned j = 0; j + 1 < g; ++j) {
                const float d = std::remainder(beam[a.parent].angles[j] - beam[b.parent].angles[j], tau);
                squared += d * d;
            }
            return squared;
        };
        std::vector<const FragmentExtension*> selected;
        for (const float radius : {tau / 8, 0.0f}) {
            for (const auto& extension : extensions) {
                if (selected.size() == fragment_width) break;
                if (std::ranges::any_of(selected, [&](const auto* previous) {
                    return angular_distance(extension, *previous) <= radius * radius;
                })) continue;
                selected.push_back(&extension);
            }
        }
        std::vector<FragmentState> next;
        next.reserve(selected.size());
        for (const auto* extension : selected) {
            auto state = beam[extension->parent];
            state.angles[g - 1] = extension->angle;
            state.frames[g] = extension->frame;
            state.score = extension->score;
            for (const auto i : group.atoms)
                state.points[i] = extension->frame(ligand.atoms[i].position);
            next.push_back(std::move(state));
        }
        beam = std::move(next);
        if (beam.empty()) break;
    }
    return beam;
}

void add_fragment_starts(const Grid& grid, Box box, const Ligand& ligand, const SearchOptions& options,
                         std::vector<Conformer>& shapes, std::vector<Seed>& starts) {
    const auto limit = static_cast<unsigned>(starts.size() / 3);
    if (!limit || ligand.torsions.size() < 8) return;
    std::vector<FragmentGroup> groups(ligand.torsions.size() + 1);
    for (const auto i : ligand.heavy_atoms) groups[ligand.atoms[i].group].atoms.push_back(i);
    if (groups[0].atoms.size() < 3) return;

    // Include rotamer wells, 30-degree intermediate bins, and the supplied
    // angle. Deduplicate periodic equivalents before scoring.
    for (unsigned g = 1; g < groups.size(); ++g) {
        auto& angles = groups[g].angles;
        const auto& t = ligand.torsions[g - 1];
        const auto add = [&](float angle) {
            angle = std::remainder(angle, tau);
            if (std::ranges::none_of(angles, [&](float prior) {
                return std::abs(std::remainder(angle - prior, tau)) < 1e-4f;
            })) angles.push_back(angle);
        };
        for (unsigned j = 0; j < t.periodicity; ++j) add(t.preference + tau * j / t.periodicity);
        for (unsigned j = 0; j < 12; ++j) add(t.preference + tau * j / 12);
        add(0);
    }
    const auto weights = grid.strain_weights();
    const auto add_clashes = [&](const auto& pairs, float scale, float weight) {
        if (!weight) return;
        for (const auto& p : pairs) {
            unsigned i = p.first, j = p.second;
            if (ligand.atoms[i].group < ligand.atoms[j].group) std::swap(i, j);
            groups[ligand.atoms[i].group].clashes.push_back(
                {i, j, scale * p.radius_sum, scale * scale * p.cutoff_squared, 5 * weight});
        }
    };
    add_clashes(ligand.clash_pairs, contact, weights.nonbonded);
    if (weights.one_four > 0) add_clashes(ligand.one_four_pairs, one_four_contact, weights.one_four);

    std::vector<std::size_t> native_order(starts.size());
    std::iota(native_order.begin(), native_order.end(), std::size_t{});
    std::stable_sort(native_order.begin(), native_order.end(), [&](auto a, auto b) {
        return starts[a].score < starts[b].score;
    });
    Vec root_center{};
    const auto roots = fragment_root_poses(grid, box, ligand, options, groups[0],
                                           shapes, starts, native_order, root_center);

    // Each root's beam can run independently. Merge in root order for a
    // deterministic search regardless of thread scheduling.
    using Candidate = std::pair<Conformer, Seed>;
    std::vector<std::vector<Candidate>> batches(roots.size());
    parallel_for(static_cast<unsigned>(roots.size()), options.threads, [&](unsigned j) {
        const auto& root = roots[j];
        const Transform frame{root.pose.rotation, root.pose.origin - root.pose.rotation.rotate(root_center)};
        auto beam = grow_fragments(grid, ligand, groups, frame, root.score);
        Geometry geometry(ligand);
        for (auto& state : beam) {
            const auto center = geometry.build(ligand, state.angles);
            const float strain = internal(ligand, state.angles, geometry.points, {}, {}, {}, weights);
            const Transform pose{frame.rotation, frame(center)};
            float score = strain;
            for (const auto i : ligand.heavy_atoms) {
                geometry.points[i] -= center;
                score += grid.sample(ligand.atoms[i].type, pose(geometry.points[i])).score;
            }
            if (std::isfinite(score)) batches[j].emplace_back(
                Conformer{std::move(state.angles), geometry.points, strain}, Seed{pose, 0, score});
        }
    });
    std::vector<Conformer> fragment_shapes;
    std::vector<Seed> pool;
    for (auto& batch : batches) {
        for (auto& [shape, seed] : batch) {
            seed.conformer = static_cast<unsigned>(fragment_shapes.size());
            pool.push_back(seed);
            fragment_shapes.push_back(std::move(shape));
        }
    }
    std::vector<std::size_t> order(pool.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return pool[a].score < pool[b].score;
    });
    auto chosen = select_starts(ligand, fragment_shapes, pool, order, limit, .35f);
    for (std::size_t j = 0; j < chosen.size(); ++j) {
        auto seed = chosen[j];
        shapes.push_back(std::move(fragment_shapes[seed.conformer]));
        seed.conformer = static_cast<unsigned>(shapes.size() - 1);
        starts[native_order[starts.size() - chosen.size() + j]] = seed;
    }
}

std::vector<Seed> starting_poses(const Grid& grid, Box box, const Ligand& ligand,
                                 const std::vector<Conformer>& shapes, const SearchOptions& options) {
    std::vector<std::vector<AnchorPair>> pairs;
    for (const auto& c : shapes) pairs.push_back(anchor_pairs(grid, ligand, c));
    const unsigned count = static_cast<unsigned>(shapes.size()) * options.orientations;
    std::vector<Seed> pool(std::size_t(count) * placements);
    const auto schedule = orientation_schedule(options, count);
#if defined(DOCKING_PARALLEL_NEON)
    // Every full group stays within one conformer. Each leftover orientation
    // has its own scalar job, retaining the original input and output slots.
    const unsigned groups = options.orientations / 4;
    const unsigned jobs = options.orientations - 3 * groups;
    parallel_for(static_cast<unsigned>(shapes.size()) * jobs, options.threads, [&](unsigned job) {
        const auto ci = job / jobs;
        const auto local = job % jobs;
        const auto n = local + 3 * std::min(local, groups) + 1;
        const auto i = ci * options.orientations + n - 1;
        auto* out = pool.data() + std::size_t(i) * placements;
        if (local < groups) {
            if (schedule.empty()) {
                // Preserve the schedule cache limit even for large searches.
                std::array<Orientation, 4> samples;
                for (unsigned j = 0; j < samples.size(); ++j)
                    samples[j] = orientation(ci, n + j, options.seed);
                screen_four(grid, box, ligand, shapes[ci], ci, pairs[ci], n, samples.data(), out);
            } else {
                screen_four(grid, box, ligand, shapes[ci], ci, pairs[ci], n, schedule.data() + i, out);
            }
            return;
        }
        const auto sample = schedule.empty() ? orientation(ci, n, options.seed) : schedule[i];
        screen(grid, box, ligand, shapes[ci], ci, pairs[ci], n, sample, out);
    });
#else
    unsigned width = 1;
#if defined(DOCKING_SCREEN_FOUR)
    // Each group of four must use one conformer. The qualified archive can
    // also construct consecutive orientations without a precomputed schedule.
#if defined(DOCKING_VECTOR_SEARCH_QUALIFIED)
    if (options.orientations % 4 == 0) width = 4;
#else
    if (!schedule.empty() && options.orientations % 4 == 0) width = 4;
#endif
#endif
    parallel_for(count / width, options.threads, [&](unsigned job) {
        const auto i = job * width;
        const auto ci = i / options.orientations;
        const auto n = i % options.orientations + 1;
#if defined(DOCKING_SCREEN_FOUR)
        if (width == 4) {
            auto* dest = pool.data() + std::size_t(i) * placements;
            if (schedule.empty()) {
                std::array<Orientation, 4> samples;
                for (unsigned j = 0; j < samples.size(); ++j)
                    samples[j] = orientation(ci, n + j, options.seed);
                screen_four(grid, box, ligand, shapes[ci], ci, pairs[ci], n, samples.data(), dest);
            } else {
                screen_four(grid, box, ligand, shapes[ci], ci, pairs[ci], n, schedule.data() + i, dest);
            }
            return;
        }
#endif
        const auto sample = schedule.empty() ? orientation(ci, n, options.seed) : schedule[i];
        screen(grid, box, ligand, shapes[ci], ci, pairs[ci], n,
               sample, pool.data() + std::size_t(i) * placements);
    });
#endif

    // Only order the promising prefix. Original indices break score ties
    // identically across thread counts without sorting the full pose array.
    std::vector<std::size_t> order(pool.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    const auto less = [&](std::size_t a, std::size_t b) {
        const float x = pool[a].score, y = pool[b].score;
        return x == y ? a < b : x < y;
    };
    const auto keep = std::size_t(options.starts) * 8;
    if (keep < order.size()) {
        std::nth_element(order.begin(), order.begin() + keep, order.end(), less);
        order.resize(keep);
    }
    std::sort(order.begin(), order.end(), less);
    return select_starts(ligand, shapes, pool, order, options.starts, 0.0f);
}

#if defined(DOCKING_VECTOR_SEARCH_QUALIFIED)
void score_box_four(const Grid& grid, Box box, const Ligand& ligand, const Conformer& shape,
                    unsigned ci, const std::array<Quaternion, 4>& q, bool relax, Seed* out) {
    using Four = SeedSampler::Four;
    using Points = SeedSampler::Points;
    const SeedSampler::Rotation rotation{
        {q[0].w, q[1].w, q[2].w, q[3].w},
        {{q[0].v.x, q[1].v.x, q[2].v.x, q[3].v.x},
         {q[0].v.y, q[1].v.y, q[2].v.y, q[3].v.y},
         {q[0].v.z, q[1].v.z, q[2].v.z, q[3].v.z}}};
    std::array<Vec, 4> origins;
    origins.fill(box.center);
    unsigned active = 15;
    for (unsigned lane = 0; lane < 4; ++lane)
        out[lane] = {{q[lane], box.center}, ci, std::numeric_limits<float>::infinity()};
    constexpr float steps[] = {1.4f, 1.0f, 0.6f};
    for (unsigned trial = 0; active; ++trial) {
        const bool translate = relax && trial < std::size(steps);
        const Points offsets{
            {origins[0].x, origins[1].x, origins[2].x, origins[3].x},
            {origins[0].y, origins[1].y, origins[2].y, origins[3].y},
            {origins[0].z, origins[1].z, origins[2].z, origins[3].z}};
        Four score = vdupq_n_f32(shape.strain);
        Points slope{};
        const auto evaluate = [&]<bool Gradient>() {
            for (const auto atom : ligand.heavy_atoms) {
                const auto pos = offsets + rotation.rotate(shape.points[atom]);
                const auto type = ligand.atoms[atom].type;
                Points gradient;
                Four energy;
                if constexpr (Gradient)
                    energy = SeedSampler::sample<true>(grid, {type, type, type, type}, pos, &gradient);
                else
                    energy = SeedSampler::sample(grid, type, pos);
                const auto soften = vcgtq_f32(energy, vdupq_n_f32(1));
                const Four term = vbslq_f32(soften, vsqrtq_f32(vmaxnmq_f32(energy, vdupq_n_f32(0))), energy);
                score += term;
                if constexpr (Gradient) {
                    const Four denominator = vbslq_f32(soften, term, vdupq_n_f32(1));
                    const Four scale = vbslq_f32(soften, vdupq_n_f32(.5f) / denominator, vdupq_n_f32(1));
                    slope = slope + gradient * scale;
                }
            }
        };
        if (translate) evaluate.operator()<true>();
        else evaluate.operator()<false>();
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (!(active & (1u << lane))) continue;
            if (score[lane] < out[lane].score) out[lane] = {{q[lane], origins[lane]}, ci, score[lane]};
            if (!translate) continue;
            const Vec g{slope.x[lane], slope.y[lane], slope.z[lane]};
            const float norm = std::sqrt(dot(g, g));
            if (norm > 1e-5f) origins[lane] -= g * (steps[trial] / norm);
            else active &= ~(1u << lane);
        }
        if (!translate) break;
    }
}
#endif

std::vector<Seed> box_starts(const Grid& grid, Box box, const Ligand& ligand,
                             const std::vector<Conformer>& shapes, const SearchOptions& options) {
    const unsigned count = static_cast<unsigned>(shapes.size()) * options.orientations;
    const auto schedule = orientation_schedule<true>(options, count);
    std::vector<Seed> pool(count);
#if defined(DOCKING_VECTOR_SEARCH_QUALIFIED)
    if (options.orientations % 4 == 0) {
        parallel_for(count / 4, options.threads, [&](unsigned job) {
            const auto i = 4 * job;
            const auto ci = i / options.orientations;
            std::array<Quaternion, 4> rotation;
            for (unsigned j = 0; j < rotation.size(); ++j)
                rotation[j] = schedule.empty() ? orientation(ci, i % options.orientations + j + 1, options.seed).rotation
                                               : schedule[i + j].rotation;
            score_box_four(grid, box, ligand, shapes[ci], ci, rotation, options.relax_box, pool.data() + i);
        });
    } else
#endif
    parallel_for(count, options.threads, [&](unsigned i) {
        const unsigned ci = i / options.orientations;
        const auto rotation = schedule.empty() ? orientation(ci, i % options.orientations + 1, options.seed).rotation
                                               : schedule[i].rotation;
        Transform pose{rotation, box.center};
        const auto& shape = shapes[ci];
        pool[i] = {pose, ci, std::numeric_limits<float>::infinity()};
        // Try short translations down the softened grid energy gradient.
        // Keep the best placement, including the original, before diversity filtering.
        constexpr float steps[] = {1.4f, 1.0f, 0.6f};
        for (unsigned trial = 0; ; ++trial) {
            const bool translate = options.relax_box && trial < std::size(steps);
            float score = shape.strain;
            Vec slope{};
            for (const auto atom : ligand.heavy_atoms) {
                const auto sample = grid.sample(ligand.atoms[atom].type, pose(shape.points[atom]));
                const float energy = sample.score;
                const float term = energy > 1 ? std::sqrt(energy) : energy;
                score += term;
                if (translate) slope += sample.gradient * (energy > 1 ? 0.5f / term : 1.0f);
            }
            if (score < pool[i].score) pool[i] = {pose, ci, score};
            if (!translate) break;
            const float norm = std::sqrt(dot(slope, slope));
            if (!(norm > 1e-5f)) break;
            pose.origin -= slope * (steps[trial] / norm);
        }
    });
    std::vector<std::size_t> order;
    order.reserve(count);
    for (unsigned i = 0; i < count; ++i)
        if (std::isfinite(pool[i].score)) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return pool[a].score < pool[b].score;
    });
    return select_starts(ligand, shapes, pool, order, options.starts, 0.10f);
}

void add_contact_starts(const Grid& grid, const Ligand& ligand, const std::vector<Conformer>& shapes,
                        const SearchOptions& options, std::vector<Seed>& starts) {
    const auto limit = static_cast<unsigned>(starts.size() / 2);
    if (!limit || options.contact_triplets.empty() || ligand.heavy_atoms.size() > 96) return;
    constexpr auto kind_index = [](ContactKind kind) { return static_cast<unsigned>(kind); };
    std::array<std::vector<unsigned>, 5> atoms;
    for (const auto i : ligand.heavy_atoms) {
        const auto type = chemistry(ligand.atoms[i].type);
        if (type.donor) atoms[kind_index(ContactKind::donor)].push_back(i);
        if (type.acceptor) atoms[kind_index(ContactKind::acceptor)].push_back(i);
        if (type.charge > 0) atoms[kind_index(ContactKind::positive)].push_back(i);
        if (type.charge < 0) atoms[kind_index(ContactKind::negative)].push_back(i);
        if (type.hydrophobic) atoms[kind_index(ContactKind::hydrophobic)].push_back(i);
    }

    // Use the previously generated conformers and bound expensive rigid fits
    // per conformer and triplet independently of the number of matches.
    constexpr unsigned fits_per_triplet = 16;
    struct Match {
        float error;
        std::array<unsigned, 3> atoms;
    };
    const auto shape_count = static_cast<unsigned>(std::min<std::size_t>(shapes.size(), 96));
    std::vector<std::vector<Seed>> batches(shape_count);
    parallel_for(shape_count, options.threads, [&](unsigned i) {
        const auto& shape = shapes[i];
        const auto& points = shape.points;
        auto& candidates = batches[i];
        std::vector<Vec> axes(points.size());
        for (const auto& polar : ligand.polar_neighbors) {
            Vec axis{};
            for (const auto neighbor : std::span(polar.neighbors).first(polar.count)) {
                const Vec bond = points[polar.atom] - points[neighbor];
                axis += bond * (1.f / std::max(length(bond), .01f));
            }
            if (const float norm = length(axis); norm > .15f) axes[polar.atom] = axis * (1.f / norm);
        }
        std::vector<Match> matches;
        for (const auto& triplet : options.contact_triplets) {
            const auto& a = atoms[kind_index(triplet[0].kind)];
            const auto& b = atoms[kind_index(triplet[1].kind)];
            const auto& c = atoms[kind_index(triplet[2].kind)];
            if (a.empty() || b.empty() || c.empty()) continue;
            const float ab = length(triplet[0].position - triplet[1].position);
            const float ac = length(triplet[0].position - triplet[2].position);
            const float bc = length(triplet[1].position - triplet[2].position);
            constexpr float tolerance = .95f;
            matches.clear();
            for (const auto ia : a) {
                for (const auto ib : b) {
                    if (ia == ib) continue;
                    const float dab = length(points[ia] - points[ib]) - ab;
                    if (std::abs(dab) > tolerance) continue;
                    for (const auto ic : c) {
                        if (ic == ia || ic == ib) continue;
                        const float dac = length(points[ia] - points[ic]) - ac;
                        if (std::abs(dac) > tolerance) continue;
                        const float dbc = length(points[ib] - points[ic]) - bc;
                        if (std::abs(dbc) > tolerance) continue;
                        matches.push_back({dab * dab + dac * dac + dbc * dbc, {ia, ib, ic}});
                    }
                }
            }
            const auto kept = std::min<std::size_t>(fits_per_triplet, matches.size());
            std::partial_sort(matches.begin(), matches.begin() + kept, matches.end(), [](const auto& x, const auto& y) {
                return x.error == y.error ? x.atoms < y.atoms : x.error < y.error;
            });
            std::array<std::array<double, 3>, 3> target{};
            for (unsigned p = 0; p < 3; ++p) {
                const auto pos = triplet[p].position;
                target[p] = {pos.x, pos.y, pos.z};
            }
            for (const auto& m : std::span(matches).first(kept)) {
                std::array<std::array<double, 3>, 3> source{};
                for (unsigned p = 0; p < 3; ++p) {
                    const auto pos = points[m.atoms[p]];
                    source[p] = {pos.x, pos.y, pos.z};
                }
                const auto fit = detail::fit_guide(source, target);
                if (!fit) continue;
                float direction_error = 0;
                bool compatible = true;
                for (unsigned p = 0; p < 3; ++p) {
                    const auto d = triplet[p].direction;
                    const auto axis = axes[m.atoms[p]];
                    if (dot(d, d) == 0 || dot(axis, axis) == 0) continue;
                    const float cosine = dot(d, fit->rotation.rotate(axis));
                    if (cosine < -.25f) compatible = false;
                    direction_error += 1.f - cosine;
                }
                if (!compatible) continue;
                const Transform transform{fit->rotation, fit->translation};
                float score = shape.strain + m.error + .8f * direction_error;
                for (const auto atom : ligand.heavy_atoms) {
                    const auto pos = transform(points[atom]);
                    const float energy = grid.sample(ligand.atoms[atom].type, pos).score;
                    if (energy > 20.f || !grid.contains(pos, .5f)) {
                        score = std::numeric_limits<float>::infinity();
                        break;
                    }
                    score += energy > 1.f ? std::sqrt(energy) : energy;
                }
                if (std::isfinite(score)) candidates.push_back({transform, i, score});
            }
        }
    });
    std::vector<Seed> pool;
    for (const auto& candidates : batches) pool.insert(pool.end(), candidates.begin(), candidates.end());
    std::vector<std::size_t> order(pool.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    std::stable_sort(order.begin(), order.end(), [&](const auto a, const auto b) {
        return pool[a].score < pool[b].score;
    });
    const auto guided = select_starts(ligand, shapes, pool, order, limit, .55f);
    std::copy(guided.begin(), guided.end(), starts.end() - guided.size());
}

void add_guided_starts(const Grid& grid, const Ligand& ligand, const std::vector<Conformer>& shapes,
                       const PlacementGuide& guide, std::vector<Seed>& starts) {
    const auto limit = std::min<std::size_t>(4, starts.size());
    if (!limit) return;

    std::vector<Seed> candidates;
    candidates.reserve(shapes.size() * guide.correspondences.size());
    std::vector<std::array<double, 3>> shape_points(guide.points.size());
    for (unsigned i = 0; i < shapes.size(); ++i) {
        const auto& shape = shapes[i];
        for (const auto& mapping : guide.correspondences) {
            for (std::size_t j = 0; j < mapping.size(); ++j) {
                const auto p = shape.points[mapping[j]];
                shape_points[j] = {p.x, p.y, p.z};
            }
            const auto fit = detail::fit_guide(shape_points, guide.points);
            if (!fit) continue;
            const Transform transform{fit->rotation, fit->translation};
            float score = shape.strain;
            for (const auto atom : ligand.heavy_atoms) {
                const auto point = transform(shape.points[atom]);
                const auto energy = grid.sample(ligand.atoms[atom].type, point).score;
                score += energy > 1 ? std::sqrt(energy) : energy;
            }
            if (std::isfinite(score)) candidates.push_back({transform, i, score});
        }
    }

    std::stable_sort(candidates.begin(), candidates.end(),
        [](const Seed& a, const Seed& b) { return a.score < b.score; });
    std::vector<Seed> retained;
    std::vector<std::vector<Vec>> positions;
    std::vector<Vec> trial(ligand.atoms.size());
    std::vector<bool> used(candidates.size());
    for (const float radius : {.75f, 0.f}) {
        for (std::size_t i = 0; i < candidates.size() && retained.size() < limit; ++i) {
            if (used[i]) continue;
            const auto& candidate = candidates[i];
            for (const auto atom : ligand.heavy_atoms)
                trial[atom] = candidate.pose(shapes[candidate.conformer].points[atom]);
            if (radius && std::ranges::any_of(positions, [&](const auto& other) {
                return close(ligand, trial, other, radius);
            })) continue;
            used[i] = true;
            retained.push_back(candidate);
            positions.push_back(trial);
        }
    }
    std::copy(retained.begin(), retained.end(), starts.end() - retained.size());
}

void add_reference_start(const Grid& grid, const Ligand& ligand, std::span<const Ligand> alternates,
                         const PlacementGuide& guide, std::vector<Conformer>& shapes, std::vector<Seed>& starts) {
    const auto& mapping = guide.correspondences.front();
    std::vector<Vec> bound(ligand.atoms.size());
    for (std::size_t i = 0; i < mapping.size(); ++i) {
        const auto& xyz = guide.points[i];
        bound[mapping[i]] = {float(xyz[0]), float(xyz[1]), float(xyz[2])};
    }

    float best = std::numeric_limits<float>::infinity();
    std::optional<Conformer> reference;
    Transform transform;
    std::vector<std::array<double, 3>> shape_points(mapping.size());
    for (unsigned i = 0; i <= alternates.size(); ++i) {
        const auto& model = i ? alternates[i - 1] : ligand;
        Geometry geometry(model);
        Vector angles;
        for (const auto& t : model.torsions) {
            const auto angle = [&](const auto& point) {
                return bond_dihedral(point(t.parent_atom), point(t.child_atom),
                                     point(t.parent_reference), point(t.child_reference));
            };
            angles.push_back(angle([&](unsigned atom) { return bound[atom]; })
                           - angle([&](unsigned atom) { return model.atoms[atom].position; }));
        }
        const auto center = geometry.build(model, angles);
        for (std::size_t j = 0; j < mapping.size(); ++j) {
            auto& p = geometry.points[mapping[j]];
            p -= center;
            shape_points[j] = {p.x, p.y, p.z};
        }
        const auto fit = detail::fit_guide(shape_points, guide.points);
        if (!fit) continue;
        const Transform trial{fit->rotation, fit->translation};
        float error = 0;
        for (const auto atom : mapping) {
            const auto d = trial(geometry.points[atom]) - bound[atom];
            error += dot(d, d);
        }
        if (error >= best) continue;
        const auto strain = internal(model, angles, geometry.points, {}, {}, {}, grid.strain_weights());
        best = error;
        reference = Conformer{std::move(angles), std::move(geometry.points), strain, i};
        transform = trial;
    }
    if (!reference) return;
    const Seed seed{transform, static_cast<unsigned>(shapes.size()), reference->strain};
    shapes.push_back(std::move(*reference));
    if (starts.empty()) starts.push_back(seed);
    else starts.back() = seed;
}

// Put translations, rotations and bond angles on comparable scales using
// the RMS displacement caused by a unit change in each coordinate.
Vector scales(const Ligand& ligand) {
    Vector scale(ligand.torsions.size() + 6);
    std::fill_n(scale.begin(), 3, 1);
    std::fill_n(scale.begin() + 3, 3, ligand.rotation_scale);
    for (const auto i : ligand.heavy_atoms) {
        const auto& atom = ligand.atoms[i];
        for (auto group = atom.group; group;) {
            const auto& t = ligand.torsions[group - 1];
            const Vec v = cross(t.axis, atom.position - t.pivot);
            scale[6 + group - 1] += dot(v, v);
            group = t.parent_group;
        }
    }
    for (std::size_t i = 6; i < scale.size(); ++i)
        scale[i] = 1 / std::sqrt(0.5f + scale[i] / ligand.heavy_atoms.size());
    return scale;
}

// Apply the transpose of the SO(3) left Jacobian to convert a world torque
// into derivatives of the three exponential coordinates about the seed.
Vec rotation_gradient(Vec r, Vec torque) {
    const float a2 = dot(r, r);
    float b = 0.5f, c = 1.0f / 6;
    if (a2 > 1e-4f) {
        const float a = std::sqrt(a2);
        b = (1 - std::cos(a)) / a2;
        c = (a - std::sin(a)) / (a2 * a);
    }
    const Vec first = cross(r, torque);
    return torque - first * b + cross(r, first) * c;
}

struct Wrench { Vec force, torque; };

struct NoHistoricalTether {};

struct HistoricalTether {
    std::span<const HistoricalTarget> targets;
    float spring{};
};

template<class Tether>
class SearchObjective {
    [[no_unique_address]] Tether tether;
    const Grid& grid;
    const Ligand& ligand;
    const Conformer& shape;
    const Vector& scale;
    Transform start;
    std::span<const ClashBlock> blocks;
    std::span<const HydrationSite> hydration_sites;
    float hydration_weight, water_bridge;
    Geometry geometry;
    Vector angles;
    std::vector<Vec> gradients;
    std::vector<Vec> hydration_gradients;
    std::vector<Wrench> groups;
#if defined(DOCKING_SCREEN_FOUR)
    std::vector<SeedSampler::Maps> maps;
#endif

    Vec build(std::span<const float> x, Vec& rotation) {
        rotation = Vec{x[3], x[4], x[5]} * scale[3];
        const Quaternion q = Quaternion::rotation_vector(rotation) * start.rotation;
        for (unsigned i = 0; i < angles.size(); ++i)
            angles[i] = shape.angles[i] + scale[6 + i] * x[6 + i];
        const Vec center = start.origin + Vec{x[0], x[1], x[2]};
        return center - geometry.build(ligand, angles, q);
    }

public:
    SearchObjective(const Grid& grid, const Ligand& ligand, const Conformer& c,
                    const Vector& scale, Transform start, std::span<const ClashBlock> blocks = {},
                    std::span<const HydrationSite> sites = {}, float weight = 0, float bridge = 0,
                    Tether tether = {})
        : tether(tether), grid(grid), ligand(ligand), shape(c), scale(scale), start(start), blocks(blocks),
          hydration_sites(weight > 0 ? sites : std::span<const HydrationSite>{}),
          hydration_weight(weight), water_bridge(bridge), geometry(ligand),
          angles(c.angles.size()), gradients(ligand.atoms.size()),
          hydration_gradients(hydration_sites.empty() ? 0 : ligand.atoms.size()), groups(angles.size() + 1) {
#if defined(DOCKING_SCREEN_FOUR)
        bool dense = true;
        for (unsigned i = 0; i < ligand.heavy_atoms.size(); ++i)
            if (ligand.heavy_atoms[i] != i) { dense = false; break; }
        if (dense) {
            maps.resize(ligand.heavy_atoms.size() / 4);
            for (unsigned i = 0; i < maps.size(); ++i)
                for (unsigned j = 0; j < 4; ++j)
                    maps[i][j] = SeedSampler::values(grid, ligand.atoms[4*i + j].type);
        }
#endif
    }

    float evaluate(std::span<const float> x, std::span<float> g,
                   float incumbent = std::numeric_limits<float>::infinity()) {
        Vec rotation;
        const Vec offset = build(x, rotation);
        float score = 0;
        Vec total{};
        unsigned next = 0;
#if defined(DOCKING_SCREEN_FOUR)
        using Points = SeedSampler::Points;
        const Points shift{vdupq_n_f32(offset.x), vdupq_n_f32(offset.y), vdupq_n_f32(offset.z)};
        {
            for (const auto& map : maps) {
                const auto raw = SeedSampler::load(geometry.points.data() + next);
                const Points points{raw.val[0], raw.val[1], raw.val[2]};
                Points gradient;
                const auto values = SeedSampler::sample<true>(grid, map, points + shift, &gradient);
                SeedSampler::store(gradients.data() + next, {{gradient.x, gradient.y, gradient.z}});
                // Preserve both scalar reductions in original atom order.
                for (unsigned j = 0; j < 4; ++j) {
                    score += values[j];
                    total += Vec{gradient.x[j], gradient.y[j], gradient.z[j]};
                }
                next += 4;
            }
        }
#endif
        for (; next < ligand.heavy_atoms.size(); ++next) {
            const auto i = ligand.heavy_atoms[next];
            const auto s = grid.sample(ligand.atoms[i].type, geometry.points[i] + offset);
            score += s.score;
            gradients[i] = s.gradient;
            total += s.gradient;
        }
        if (!hydration_sites.empty()) {
            score += detail::hydration_energy(ligand, geometry.points, offset, hydration_sites,
                                              hydration_weight, water_bridge, gradients, hydration_gradients, total);
        }
        if constexpr (std::is_same_v<Tether, HistoricalTether>) {
            if (tether.spring > 0) {
                constexpr float variance = 1.2f * 1.2f;
                for (const auto& target : tether.targets) {
                    const Vec delta = (geometry.points[target.atom] + offset) - target.reference;
                    const float value = std::sqrt(1.f + dot(delta, delta) / variance);
                    score += tether.spring * variance * (value - 1.f);
                    const Vec grad = delta * (tether.spring / value);
                    gradients[target.atom] += grad;
                    total += grad;
                }
            }
        }
        // A trial must improve strictly. All remaining clash and torsion
        // penalties are nonnegative, and rejected gradients are never used.
        // The initial evaluation has no finite cutoff and always writes g.
        const bool trial = std::isfinite(incumbent);
        if (trial && score >= incumbent) return score;
        score += internal(ligand, angles, geometry.points, gradients, g.subspan(6), blocks, grid.strain_weights());
        if (trial && score >= incumbent) return score;

        // Differentiate centroid subtraction before the reverse tree pass.
        // All moments share the root origin, so they simply add at each join.
        const Vec mean = total * (1.0f / ligand.heavy_atoms.size());
        std::fill(groups.begin(), groups.end(), Wrench{});
        for (const auto i : ligand.heavy_atoms) {
            auto& w = groups[ligand.atoms[i].group];
            const Vec f = gradients[i] - mean;
            w.force += f;
            w.torque += cross(geometry.points[i], f);
        }
        for (unsigned group = static_cast<unsigned>(angles.size()); group > 0; --group) {
            const auto& t = ligand.torsions[group - 1];
            const auto& parent = geometry.frames[t.parent_group];
            const auto& w = groups[group];
            const Vec moment = w.torque - cross(parent(t.pivot), w.force);
            g[6 + group - 1] += dot(parent.rotation.rotate(t.axis), moment);
            groups[t.parent_group].force += w.force;
            groups[t.parent_group].torque += w.torque;
        }
        const Vec r = rotation_gradient(rotation, groups[0].torque);
        g[0] = total.x; g[1] = total.y; g[2] = total.z;
        g[3] = r.x; g[4] = r.y; g[5] = r.z;
        for (unsigned i = 3; i < g.size(); ++i) g[i] *= scale[i];
        return score;
    }

    Result finish(std::span<const float> x, float score) {
        Vec rotation;
        const Vec offset = build(x, rotation);
        for (unsigned i = 0; i < ligand.atoms.size(); ++i) {
            const auto& atom = ligand.atoms[i];
            geometry.points[i] = geometry.frames[atom.group](atom.position) + offset;
        }
        return {score, std::move(geometry.points)};
    }
};

using Objective = SearchObjective<NoHistoricalTether>;
using HistoricalObjective = SearchObjective<HistoricalTether>;

float inner(std::span<const float> a, std::span<const float> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}

// Limited-memory BFGS with a checkpoint at iteration boundaries.
struct Secant { std::span<float> s, y; float rho{}, alpha{}; };
constexpr unsigned memory = 6;
constexpr unsigned state_vectors = 5 + 2 * memory;

struct Refinement {
    std::array<Secant, memory> history;
    std::span<float> x, g, trial, next, direction;
    float score{};
    unsigned stored{};
    float gamma{1};
    bool ended{};

    template<class ObjectiveType>
    Refinement(ObjectiveType& objective, std::span<float> workspace, std::size_t n,
               std::span<const float> initial = {}) {
        const auto block = [&](std::size_t i) { return workspace.subspan(i * n, n); };
        x = block(0);
        g = block(1);
        trial = block(2);
        next = block(3);
        direction = block(4);
        for (unsigned i = 0; i < memory; ++i) {
            history[i].s = block(5 + 2 * i);
            history[i].y = block(6 + 2 * i);
        }
        if (initial.empty()) std::ranges::fill(x, 0.0f);
        else std::ranges::copy(initial, x.begin());
        score = objective.evaluate(x, g);
    }

    template<class ObjectiveType>
    void advance(ObjectiveType& objective, const Vector& scale, unsigned steps) {
        if (ended) return;
        const auto n = x.size();
        for (unsigned iteration = 0; iteration < steps; ++iteration) {
            if (inner(g, g) < 1e-8f) {
                ended = true;
                return;
            }
            std::ranges::copy(g, direction.begin());
            const auto used = std::min(stored, memory);
            for (unsigned j = 0; j < used; ++j) {
                auto& h = history[(stored - 1 - j) % memory];
                h.alpha = h.rho * inner(h.s, direction);
                for (unsigned i = 0; i < n; ++i) direction[i] -= h.alpha * h.y[i];
            }
            for (auto& d : direction) d *= gamma;
            for (unsigned j = used; j > 0; --j) {
                const auto& h = history[(stored - j) % memory];
                const float beta = h.rho * inner(h.y, direction);
                for (unsigned i = 0; i < n; ++i) direction[i] += h.s[i] * (h.alpha - beta);
            }
            const float slope = inner(g, direction);
            if (!(slope > 0)) {
                ended = true;
                return;
            }
            float limit = std::max(1.0f, length({direction[0], direction[1], direction[2]}));
            for (unsigned i = 3; i < n; ++i)
                limit = std::max(limit, 2 * std::abs(scale[i] * direction[i]));
            float step = 1 / limit;
            float value = score;
            bool accepted = false;
            for (unsigned attempt = 0; attempt < 9; ++attempt) {
                for (unsigned i = 0; i < n; ++i) trial[i] = x[i] - step * direction[i];
                value = objective.evaluate(trial, next, score);
                if (value < score && value <= score - 1e-4f * step * slope) {
                    accepted = true;
                    break;
                }
                step *= 0.5f;
            }
            if (!accepted) {
                ended = true;
                return;
            }
            float sy = 0, yy = 0;
            for (unsigned i = 0; i < n; ++i) {
                const float y = next[i] - g[i];
                sy += (trial[i] - x[i]) * y;
                yy += y * y;
            }
            if (sy > 1e-8f && yy > 1e-8f) {
                auto& h = history[stored++ % memory];
                h.rho = 1 / sy;
                gamma = std::clamp(sy / yy, 1e-5f, 1.0f);
                for (unsigned i = 0; i < n; ++i) {
                    h.s[i] = trial[i] - x[i];
                    h.y[i] = next[i] - g[i];
                }
            }
            score = value;
            std::swap(x, trial);
            std::swap(g, next);
        }
    }
};

template<class ObjectiveType>
Result refine(ObjectiveType objective, const Vector& scale, unsigned steps,
              std::uint8_t* finished = nullptr, std::span<float> parameters = {}) {
    // Six rigid coordinates plus up to eighteen torsions fit without an allocation.
    std::array<float, state_vectors * 24> local;
    Vector larger;
    const auto size = state_vectors * scale.size();
    std::span<float> workspace = local;
    if (size > local.size()) {
        larger.resize(size);
        workspace = larger;
    }
    Refinement state(objective, workspace, scale.size(), parameters);
    state.advance(objective, scale, steps);
    if (finished) *finished = state.ended;
    if (!parameters.empty()) std::ranges::copy(state.x, parameters.begin());
    return objective.finish(state.x, state.score);
}

#if defined(DOCKING_VECTOR_SEARCH_QUALIFIED) || defined(DOCKING_PARALLEL_NEON)
#include "parallel_refine.inc"
#endif

std::vector<unsigned> finalists(const Ligand& ligand, std::span<const Result> poses,
                                std::span<const std::uint8_t> finished, unsigned limit) {
    std::vector<unsigned> order;
    order.reserve(poses.size());
    for (unsigned i = 0; i < poses.size(); ++i) {
        if (!finished[i] && std::isfinite(poses[i].score)) order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        return poses[a].score < poses[b].score;
    });
    std::vector<unsigned> selected;
    std::vector<bool> picked(poses.size());
    for (const float radius : {1.5f, 0.75f, 0.0f}) {
        for (const auto i : order) {
            if (selected.size() == limit) return selected;
            if (picked[i]) continue;
            if (radius && std::ranges::any_of(selected, [&](unsigned j) {
                    return close(ligand, poses[i].coordinates, poses[j].coordinates, radius);
                })) continue;
            picked[i] = true;
            selected.push_back(i);
        }
    }
    return selected;
}

bool in_box(const Grid& grid, const Ligand& ligand, const Result& pose) {
    return std::isfinite(pose.score) && std::ranges::all_of(ligand.heavy_atoms, [&](unsigned i) {
        return grid.contains(pose.coordinates[i], 0.1f);
    });
}

std::vector<Seed> historical_seeds(const Grid& grid, const Ligand& ligand,
                                   std::span<const Conformer> shapes, const HistoricalMapping& mapping) {
    std::vector<Seed> pool;
    std::vector<std::array<double, 3>> from, to;
    from.reserve(mapping.targets.size());
    to.reserve(mapping.targets.size());
    for (const auto& target : mapping.targets) {
        const auto p = target.reference;
        to.push_back({p.x, p.y, p.z});
    }
    for (unsigned i = 0; i < shapes.size(); ++i) {
        const auto& shape = shapes[i];
        from.clear();
        for (const auto& target : mapping.targets) {
            const auto p = shape.points[target.atom];
            from.push_back({p.x, p.y, p.z});
        }
        const auto fit = detail::fit_guide(from, to);
        if (!fit) continue;
        const Transform pose{fit->rotation, fit->translation};
        float score = shape.strain;
        for (const auto atom : ligand.heavy_atoms) {
            const auto energy = grid.sample(ligand.atoms[atom].type, pose(shape.points[atom])).score;
            score += energy > 1 ? std::sqrt(energy) : energy;
        }
        for (const auto& target : mapping.targets) {
            const auto delta = pose(shape.points[target.atom]) - target.reference;
            score += 2.0f * (std::sqrt(1.0f + dot(delta, delta)) - 1.0f);
        }
        if (std::isfinite(score)) pool.push_back({pose, i, score});
    }
    std::stable_sort(pool.begin(), pool.end(), [](const Seed& a, const Seed& b) { return a.score < b.score; });
    std::vector<std::vector<Vec>> kept;
    std::vector<Seed> result;
    std::vector<bool> used(pool.size());
    for (const float radius : {0.8f, 0.0f}) {
        for (std::size_t i = 0; i < pool.size() && result.size() < mapping.starts; ++i) {
            if (used[i]) continue;
            const auto& candidate = pool[i];
            std::vector<Vec> trial(ligand.atoms.size());
            for (const auto atom : ligand.heavy_atoms)
                trial[atom] = candidate.pose(shapes[candidate.conformer].points[atom]);
            if (radius > 0 && std::ranges::any_of(kept, [&](const auto& pose) {
                    return close(ligand, trial, pose, radius);
                })) continue;
            used[i] = true;
            result.push_back(candidate);
            kept.push_back(std::move(trial));
        }
    }
    return result;
}

void historical_stages(const Grid& grid, const Ligand& ligand, const Conformer& shape,
                       const Vector& scale, Transform start, std::span<const ClashBlock> blocks,
                       const HistoricalMapping& mapping, bool release, std::vector<HistoricalCandidate>& output) {
    constexpr std::array spring{5.0f, 0.65f, 0.0f};
    constexpr std::array steps{48u, 32u, 32u};
    Vector parameters(scale.size(), 0.f), gradient(scale.size());
    for (unsigned stage = 0; stage < historical_stage_count; ++stage) {
        const HistoricalTether tether{mapping.targets, release ? spring[stage] : 0.f};
        HistoricalObjective objective(grid, ligand, shape, scale, start, blocks, {}, 0, 0, tether);
        refine(std::move(objective), scale, steps[stage], nullptr, parameters);
        HistoricalObjective unbiased(grid, ligand, shape, scale, start, blocks);
        const auto score = unbiased.evaluate(parameters, gradient);
        auto pose = unbiased.finish(parameters, score);
        if (!std::isfinite(score)) throw std::runtime_error("nonfinite historical pose energy");
        if (in_box(grid, ligand, pose)) output.push_back({std::move(pose), stage});
    }
}

Vec random_direction(std::uint64_t seed, std::uint64_t stream) {
    const float z = 2 * shift(seed, stream) - 1;
    const float angle = tau * shift(seed, stream + 1);
    const float radius = std::sqrt(1 - z * z);
    return {radius * std::cos(angle), radius * std::sin(angle), z};
}

void perturb_basin(Vector& parameters, const Vector& scale, std::uint64_t seed, unsigned index) {
    // Interleave small and large rigid moves with branch rotations. Each
    // translation is in angstroms and each rotation or torsion is in radians.
    const auto stream = 7 * std::uint64_t{index};
    const auto move = index % 3;
    const float distance = std::array{0.55f, 1.40f, 0.40f}[move];
    const float angle = std::array{0.35f, 0.85f, 0.20f}[move];
    const Vec xyz = random_direction(seed, stream) * distance;
    const Vec rotation = random_direction(seed, stream + 2) * (angle / scale[3]);
    parameters[0] += xyz.x;
    parameters[1] += xyz.y;
    parameters[2] += xyz.z;
    parameters[3] += rotation.x;
    parameters[4] += rotation.y;
    parameters[5] += rotation.z;

    const auto torsions = parameters.size() - 6;
    if (torsions && move != 0) {
        const auto axis = 6 + static_cast<std::size_t>(shift(seed, stream + 4) * torsions);
        const float direction = shift(seed, stream + 5) < 0.5f ? -1.f : 1.f;
        const float amplitude = (0.25f + 0.35f * shift(seed, stream + 6)) * std::numbers::pi_v<float>;
        parameters[axis] += direction * amplitude / scale[axis];
    }
}

std::vector<Result> refine_starts(const Grid& grid, Box box, const Ligand& ligand,
                                  const SearchOptions& options, const PlacementGuide* guide, bool at_box) {
    // Share a single conformer budget between ring geometries. Poses from
    // every geometry then compete in the same screening and diversity pass.
    const unsigned count = std::min(options.conformers,
        1u + static_cast<unsigned>(ligand.alternate_geometries.size()));
    std::vector<Ligand> alternates;
    std::vector<Conformer> shapes;
    std::vector<Vector> scaling;
    for (unsigned i = 0; i < count; ++i) {
        if (i) alternates.push_back(alternate(ligand, ligand.alternate_geometries[i - 1]));
        const auto& model = i ? alternates.back() : ligand;
        scaling.push_back(scales(model));
        auto budget = options;
        budget.conformers = options.conformers / count + (i < options.conformers % count);
        for (auto& shape : conformers(model, budget, grid.strain_weights())) {
            shape.geometry = i;
            shapes.push_back(std::move(shape));
        }
    }
    const bool staged = options.staged && options.steps > 1;
    auto placement_budget = options;
    if (staged) {
        // 96 conventional starts correspond to 256 probes, with 48 promotions.
        placement_budget.starts = static_cast<unsigned>(
            std::min<std::uint64_t>(100000, (8 * std::uint64_t{options.starts} + 2) / 3));
    }
    auto starts = at_box ? box_starts(grid, box, ligand, shapes, placement_budget)
                         : starting_poses(grid, box, ligand, shapes, placement_budget);
    if (!at_box) add_contact_starts(grid, ligand, shapes, options, starts);
    if (options.fragment_beam && !at_box) add_fragment_starts(grid, box, ligand, options, shapes, starts);
    if (guide) {
        add_guided_starts(grid, ligand, shapes, *guide, starts);
        if (guide->use_reference_torsions) add_reference_start(grid, ligand, alternates, *guide, shapes, starts);
    }
    const unsigned local_count = at_box ? 0 : options.basin_restart;
    const auto dimensions = scaling.front().size();
    Vector retained_parameters(local_count ? starts.size() * dimensions : 0);
    const auto parameters = [&](unsigned i) -> std::span<float> {
        if (retained_parameters.empty()) return {};
        return std::span(retained_parameters).subspan(i * dimensions, dimensions);
    };
    std::vector<Result> refined(starts.size());
    const auto scale_for = [&](unsigned i) -> const Vector& {
        return scaling[shapes[starts[i].conformer].geometry];
    };
    // Ring alternatives change coordinates but preserve pair order and radii.
    const auto blocks = clash_blocks(ligand);
    const auto objective_for = [&](unsigned i) {
        const auto& seed = starts[i];
        const auto& shape = shapes[seed.conformer];
        const auto& model = shape.geometry ? alternates[shape.geometry - 1] : ligand;
        return Objective(grid, model, shape, scale_for(i), seed.pose, blocks,
                         options.hydration_sites, options.hydration_weight, options.water_bridge);
    };
    if (staged) {
        const auto steps = static_cast<unsigned>(
            std::max<std::uint64_t>(1, 2 * std::uint64_t{options.steps} / 9));
        // At very large budgets, replay the short prefix for the promoted
        // candidates to bound the amount of L-BFGS history held per ligand.
        // Ring alternatives retain the same torsion count.
        const auto values_per_state = scaling.front().size() * state_vectors;
        const auto checkpoint_bytes = sizeof(std::optional<Refinement>) + values_per_state * sizeof(float);
        const bool retain = starts.size() <= (4 * 1024 * 1024) / checkpoint_bytes;
        // Checkpoint spans refer to disjoint slices of this fixed allocation.
        Vector workspaces(retain ? starts.size() * values_per_state : 0);
        std::vector<std::optional<Refinement>> checkpoints(retain ? starts.size() : 0);
        std::vector<std::uint8_t> finished(starts.size());
        parallel_for(static_cast<unsigned>(starts.size()), options.threads, [&](unsigned i) {
            auto objective = objective_for(i);
            const auto& scale = scale_for(i);
            if (!retain) {
                refined[i] = refine(std::move(objective), scale, steps, &finished[i], parameters(i));
                return;
            }
            auto workspace = std::span(workspaces).subspan(i * values_per_state, values_per_state);
            auto& state = checkpoints[i].emplace(objective, workspace, scale.size());
            state.advance(objective, scale, steps);
            if (local_count) std::ranges::copy(state.x, parameters(i).begin());
            refined[i] = objective.finish(state.x, state.score);
            finished[i] = state.ended;
        });
        const auto promoted = finalists(ligand, refined, finished, options.starts / 2 + options.starts % 2);
        parallel_for(static_cast<unsigned>(promoted.size()), options.threads, [&](unsigned j) {
            const unsigned i = promoted[j];
            auto objective = objective_for(i);
            const auto& scale = scale_for(i);
            if (retain) {
                auto& state = *checkpoints[i];
                state.advance(objective, scale, options.steps - steps);
                if (local_count) std::ranges::copy(state.x, parameters(i).begin());
                refined[i] = objective.finish(state.x, state.score);
            } else {
                std::ranges::fill(parameters(i), 0.f);
                refined[i] = refine(std::move(objective), scale, options.steps, nullptr, parameters(i));
            }
        });
#if defined(DOCKING_VECTOR_SEARCH_QUALIFIED) || defined(DOCKING_PARALLEL_NEON)
    } else if (
#if !defined(DOCKING_VECTOR_SEARCH_QUALIFIED)
               !local_count &&
#endif
               options.threads == 1 && starts.size() >= 8 && dimensions <= trial_capacity
               && (options.hydration_sites.empty() || options.hydration_weight == 0)) {
        // Each queue uses one model. The model determines the local torsion
        // frames and coordinate scales. Result slots retain the seed order.
        std::vector<std::vector<unsigned>> batches(count);
        for (unsigned i = 0; i < starts.size(); ++i)
            batches[shapes[starts[i].conformer].geometry].push_back(i);
        for (unsigned geometry = 0; geometry < count; ++geometry) {
            const auto& order = batches[geometry];
            if (order.size() >= 8 && scaling[geometry].size() <= trial_capacity) {
                const auto& model = geometry ? alternates[geometry - 1] : ligand;
                refine_group(grid, model, scaling[geometry], shapes, starts, order, blocks,
                             refined, options.steps, retained_parameters);
            } else {
                for (const auto i : order)
                    refined[i] = refine(objective_for(i), scale_for(i), options.steps, nullptr, parameters(i));
            }
        }
#endif
    } else {
        parallel_for(static_cast<unsigned>(starts.size()), options.threads, [&](unsigned i) {
            refined[i] = refine(objective_for(i), scale_for(i), options.steps, nullptr, parameters(i));
        });
    }
    if (local_count && !refined.empty()) {
        std::vector<std::uint8_t> excluded;
        excluded.reserve(refined.size());
        for (const auto& pose : refined) excluded.push_back(!in_box(grid, ligand, pose));
        const auto parents = finalists(ligand, refined, excluded,
                                      std::min(24u, local_count / 2 + local_count % 2));
        if (!parents.empty()) {
            std::vector<Result> local(local_count);
            if (options.iterative) {
                // A walk owns one parent and a fixed sequence of output slots.
                // Acceptance changes the next proposal, not which trials are saved.
                const unsigned lanes = static_cast<unsigned>(parents.size());
                parallel_for(lanes, options.threads, [&](unsigned lane) {
                    const unsigned parent = parents[lane];
                    const auto point = parameters(parent);
                    const auto& scale = scale_for(parent);
                    Vector current(point.begin(), point.end());
                    float energy = refined[parent].score;
                    const auto seed = options.seed + 0x1701;
                    for (unsigned i = lane; i < local_count; i += lanes) {
                        Vector trial = current;
                        const auto stream = std::uint64_t(i) * 13;
                        if (trial.size() > 6 && shift(seed, stream) < .7f) {
                            const auto axis = 6 + std::size_t(shift(seed, stream + 1) * (trial.size() - 6));
                            trial[axis] += tau * (shift(seed, stream + 2) - .5f) / scale[axis];
                        } else {
                            perturb_basin(trial, scale, options.seed, i + i / lanes);
                        }
                        local[i] = refine(objective_for(parent), scale, options.steps, nullptr, trial);
                        const float temperature = .4f + 1.6f * float(lane % 4) / 3;
                        const float delta = local[i].score - energy;
                        if (in_box(grid, ligand, local[i]) &&
                            (delta <= 0 || shift(seed, stream + 3) < std::exp(-delta / temperature))) {
                            current.swap(trial);
                            energy = local[i].score;
                        }
                    }
                });
            } else {
                parallel_for(local_count, options.threads, [&](unsigned i) {
                    const auto parent = parents[i % parents.size()];
                    const auto point = parameters(parent);
                    const auto& scale = scale_for(parent);
                    Vector trial(point.begin(), point.end());
                    perturb_basin(trial, scale, options.seed, i);
                    local[i] = refine(objective_for(parent), scale, options.steps, nullptr, trial);
                });
            }
            refined.insert(refined.end(), std::make_move_iterator(local.begin()), std::make_move_iterator(local.end()));
        }
    }
    return refined;
}

std::vector<Result> search_impl(const Grid& grid, Box box, const Ligand& ligand,
                                const SearchOptions& options, const PlacementGuide* guide,
                                std::vector<Result>* candidates) {
    if (candidates) candidates->clear();
    if (ligand.heavy_atoms.empty() || !options.modes || !options.starts || !options.conformers)
        return {};
    auto refined = refine_starts(grid, box, ligand, options, guide, false);
    if (options.box_restart) {
        auto restart = options;
        restart.seed += std::uint64_t{102};
        restart.starts = options.box_restart;
        restart.staged = false;
        auto supplemental = refine_starts(grid, box, ligand, restart, nullptr, true);
        // Primary refinements come first on tied scores and in the candidate archive.
        refined.insert(refined.end(), std::make_move_iterator(supplemental.begin()),
                       std::make_move_iterator(supplemental.end()));
        std::erase_if(refined, [](const auto& pose) { return !std::isfinite(pose.score); });
    }
    const auto valid = [&](const Result& candidate) { return in_box(grid, ligand, candidate); };
    std::vector<Result> modes;
    const auto select = [&](auto&& candidate) {
        if (std::ranges::any_of(modes, [&](const auto& other) {
            return close(ligand, candidate.coordinates, other.coordinates, 1.5f);
        })) return false;
        modes.push_back(std::forward<decltype(candidate)>(candidate));
        return modes.size() == options.modes;
    };
    if (guide && options.guide_score > 0) {
        std::erase_if(refined, std::not_fn(valid));
        std::vector<std::pair<float, std::size_t>> order;
        order.reserve(refined.size());
        for (std::size_t i = 0; i < refined.size(); ++i) {
            const auto& pose = refined[i];
            float best = 0;
            for (const auto& mapping : guide->correspondences) {
                float match = 0;
                for (std::size_t j = 0; j < mapping.size(); ++j) {
                    const auto& point = guide->points[j];
                    const auto d = pose.coordinates[mapping[j]] - Vec{float(point[0]), float(point[1]), float(point[2])};
                    match += 1.0f / (1.0f + 0.25f * dot(d, d));
                }
                best = std::max(best, match);
            }
            order.emplace_back(pose.score - options.guide_score * best, i);
        }
        std::sort(order.begin(), order.end());
        for (const auto& [score, index] : order) {
            auto pose = candidates ? refined[index] : std::move(refined[index]);
            pose.score = score;
            if (select(std::move(pose))) break;
        }
        if (candidates) *candidates = std::move(refined);
        return modes;
    }
    if (candidates) {
        // Sort references so the archive keeps start order and only selected modes
        // need a second copy of their coordinates.
        std::erase_if(refined, std::not_fn(valid));
        *candidates = std::move(refined);
        std::vector<const Result*> order;
        order.reserve(candidates->size());
        for (const auto& pose : *candidates) order.push_back(&pose);
        std::stable_sort(order.begin(), order.end(),
                         [](auto a, auto b) { return a->score < b->score; });
        for (const auto* pose : order) if (select(*pose)) break;
    } else {
        std::stable_sort(refined.begin(), refined.end(),
                         [](const auto& a, const auto& b) { return a.score < b.score; });
        for (auto& pose : refined) if (valid(pose) && select(std::move(pose))) break;
    }
    return modes;
}

} // namespace

std::vector<Result> search(const Grid& grid, Box box, const Ligand& ligand,
                           const SearchOptions& options, std::vector<Result>* candidates) {
    return search_impl(grid, box, ligand, options, nullptr, candidates);
}

std::vector<Result> search_guided(const Grid& grid, Box box, const Ligand& ligand,
                                  const SearchOptions& options, const PlacementGuide& guide,
                                  std::vector<Result>* candidates) {
    return search_impl(grid, box, ligand, options, &guide, candidates);
}

std::vector<Result> refine_proposals(const Grid& grid, const Ligand& ligand,
                                     const SearchOptions& options,
                                     std::span<const std::vector<Vec>> proposals) {
    if (ligand.heavy_atoms.size() < 3 || proposals.empty() || proposals.size() > 1152 ||
        !options.threads || !options.steps)
        throw std::invalid_argument("invalid refinement request");
    std::vector<Ligand> alternates;
    std::vector<Vector> scaling{scales(ligand)};
    for (const auto& coordinates : ligand.alternate_geometries) {
        alternates.push_back(alternate(ligand, coordinates));
        scaling.push_back(scales(alternates.back()));
    }
    const auto blocks = clash_blocks(ligand);
    std::vector<Result> result(proposals.size());
    parallel_for(static_cast<unsigned>(proposals.size()), options.threads, [&](unsigned i) {
        if (proposals[i].size() != ligand.heavy_atoms.size())
            throw std::invalid_argument("proposal differs from the ligand");
        PlacementGuide trial;
        trial.correspondences.push_back(ligand.heavy_atoms);
        for (const auto p : proposals[i]) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::invalid_argument("nonfinite proposal");
            trial.points.push_back({p.x, p.y, p.z});
        }
        std::vector<Conformer> shapes;
        std::vector<Seed> starts;
        // Fit the torsions, ring conformer and rigid transform only. This is
        // the same projection used to initialize an aligned conformer.
        add_reference_start(grid, ligand, alternates, trial, shapes, starts);
        if (starts.empty()) return;
        const auto& shape = shapes.front();
        const auto& model = shape.geometry ? alternates[shape.geometry - 1] : ligand;
        const auto& scale = scaling[shape.geometry];
        Objective objective(grid, model, shape, scale, starts.front().pose, blocks);
        result[i] = refine(std::move(objective), scale, options.steps);
    });
    std::erase_if(result, [&](const auto& pose) {
        return pose.coordinates.empty() || !std::isfinite(pose.score) || !in_box(grid, ligand, pose);
    });
    return result;
}

void validate_historical_mappings(const Ligand& ligand, std::span<const HistoricalMapping> mappings) {
    if (mappings.empty() || mappings.size() > historical_mapping_limit)
        throw std::invalid_argument("invalid number of historical mappings");
    std::vector<bool> heavy(ligand.atoms.size());
    for (const auto index : ligand.heavy_atoms) heavy.at(index) = true;
    unsigned budget = 0;
    for (const auto& mapping : mappings) {
        if (!mapping.starts || mapping.starts > historical_start_limit - budget)
            throw std::invalid_argument("invalid total historical start budget");
        budget += mapping.starts;
        if (mapping.targets.size() < historical_min_mapped || mapping.targets.size() > ligand.heavy_atoms.size())
            throw std::invalid_argument("invalid number of mapped historical atoms");
        std::vector<bool> seen(ligand.atoms.size());
        for (const auto& target : mapping.targets) {
            if (target.atom >= heavy.size() || !heavy[target.atom] || seen[target.atom])
                throw std::invalid_argument("historical mapping must use distinct query heavy atoms");
            for (const float coordinate : {target.reference.x, target.reference.y, target.reference.z}) {
                if (!std::isfinite(coordinate) || std::abs(coordinate) > 10000.f)
                    throw std::invalid_argument("historical coordinates must be finite and within 10000 angstroms");
            }
            seen[target.atom] = true;
        }
    }
}

HistoricalCandidates search_historical(const Grid& grid, const Ligand& ligand,
                                       const SearchOptions& options, std::span<const HistoricalMapping> mappings,
                                       HistoricalArms arms) {
    validate_historical_mappings(ligand, mappings);
    const auto count = std::min(options.conformers, 1u + static_cast<unsigned>(ligand.alternate_geometries.size()));
    if (!count || (arms != HistoricalArms::free && arms != HistoricalArms::release && arms != HistoricalArms::both))
        throw std::invalid_argument("invalid historical search options");
    std::vector<Ligand> alternates;
    std::vector<Vector> geometry_scales;
    std::vector<Conformer> shapes;
    for (unsigned i = 0; i < count; ++i) {
        if (i) alternates.push_back(alternate(ligand, ligand.alternate_geometries[i - 1]));
        const auto& model = i ? alternates.back() : ligand;
        geometry_scales.push_back(scales(model));
        auto budget = options;
        budget.conformers = options.conformers / count + (i < options.conformers % count);
        for (auto& shape : conformers(model, budget, grid.strain_weights())) {
            shape.geometry = i;
            shapes.push_back(std::move(shape));
        }
    }
    const auto blocks = clash_blocks(ligand);
    HistoricalCandidates result;
    for (const auto& mapping : mappings) {
        auto seeds = historical_seeds(grid, ligand, shapes, mapping);
        // A complete mapping may supply an independently generated aligned
        // conformer. Preserve its projected torsions as an additional seed,
        // instead of fitting only the ordinary conformer ensemble rigidly.
        if (mapping.targets.size() == ligand.heavy_atoms.size()) {
            PlacementGuide guide;
            guide.use_reference_torsions = true;
            guide.correspondences.emplace_back();
            for (const auto& target : mapping.targets) {
                const auto p = target.reference;
                guide.points.push_back({p.x, p.y, p.z});
                guide.correspondences.front().push_back(target.atom);
            }
            add_reference_start(grid, ligand, alternates, guide, shapes, seeds);
        }
        for (const auto& seed : seeds) {
            ++result.starts;
            const auto& shape = shapes.at(seed.conformer);
            const auto& scale = geometry_scales.at(shape.geometry);
            const auto& model = shape.geometry ? alternates.at(shape.geometry - 1) : ligand;
            if (arms != HistoricalArms::release)
                historical_stages(grid, model, shape, scale, seed.pose, blocks, mapping, false, result.free);
            if (arms != HistoricalArms::free)
                historical_stages(grid, model, shape, scale, seed.pose, blocks, mapping, true, result.release);
        }
    }
    return result;
}

} // namespace dock
