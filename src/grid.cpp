#include "dock.hpp"
#include "grid_cache.hpp"
#include "pair_field.hpp"
#include "parallel_refine.hpp"

#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && !defined(__FAST_MATH__)
#define DOCKING_CONTIGUOUS_ROWS 1
#else
#define DOCKING_CONTIGUOUS_ROWS 0
#endif

#if DOCKING_CONTIGUOUS_ROWS
#include <arm_neon.h>
#endif

#include <limits>
#include <stdexcept>
#include <string_view>

#ifndef DOCKING_GRID_ABI
#define DOCKING_GRID_ABI __DATE__ " " __TIME__
#endif

namespace dock {
namespace {

constexpr float cutoff = 7.0f;
constexpr float squared_cutoff = cutoff * cutoff;
constexpr int resolution = 64;
constexpr int table_size = static_cast<int>(squared_cutoff * resolution) + 2;
constexpr std::size_t max_grid_bytes = 768 * 1024 * 1024;

float bell(float value) {
    return std::exp(-value * value);
}

struct PairScore {
    float base, hydrogen_bond;
};

PairScore interaction(Type ligand_type, Type receptor_type, float distance) {
    const auto ligand = chemistry(ligand_type);
    const auto receptor = chemistry(receptor_type);
    const float contact = ligand.radius + receptor.radius;
    const float gap = distance - contact;
    const bool hydrogen_bond = (ligand.donor && receptor.acceptor)
                            || (ligand.acceptor && receptor.donor);
    const bool metal_contact = receptor_type == Type::metal
        && (ligand.acceptor || ligand_type == Type::sulfonamide_nitrogen);
    const float overlap = std::max(0.0f, contact - (metal_contact ? 0.80f : 0.24f) - distance);
    float score = 5.5f * overlap * overlap;
    score -= (ligand.hydrophobic && receptor.hydrophobic ? 0.24f : 0.12f)
             * bell((gap - 0.35f) / 0.88f);
    if (metal_contact) score -= 3.2f * bell((distance - 2.12f) / 0.30f);
    if (ligand.charge != 0 && receptor.charge != 0) {
        score += 2.4f * ligand.charge * receptor.charge * bell((distance - 3.08f) / 1.35f);
    }
    const float edge = std::clamp(cutoff - distance, 0.0f, 1.0f);
    const float taper = edge * edge * (3 - 2 * edge);
    const float polar = hydrogen_bond ? -1.65f * bell((distance - 2.92f) / 0.44f) : 0;
    return {score * taper, polar * taper};
}

struct Limits {
    int first, last;
};

Limits range(float coordinate, float step, int count) {
    return {
        std::max(0, static_cast<int>(std::ceil((coordinate - cutoff) / step))),
        std::min(count - 1, static_cast<int>(std::floor((coordinate + cutoff) / step)))
    };
}

#if DOCKING_CONTIGUOUS_ROWS
constexpr unsigned row_chunk = 32;

struct RowCells {
    std::array<const PairScore*, row_chunk> bins;
    std::array<float, row_chunk> fractions;
    std::array<float, row_chunk> angular;
    std::array<std::uint32_t, row_chunk> polar;
    unsigned count = 0;
};

float32x4_t gather_base(const RowCells& row, unsigned i, unsigned offset) {
    const std::array<float, 4> values{
        row.bins[i][offset].base, row.bins[i + 1][offset].base,
        row.bins[i + 2][offset].base, row.bins[i + 3][offset].base};
    return vld1q_f32(values.data());
}

float32x4_t gather_bond(const RowCells& row, unsigned i, unsigned offset) {
    const std::array<float, 4> values{
        row.bins[i][offset].hydrogen_bond, row.bins[i + 1][offset].hydrogen_bond,
        row.bins[i + 2][offset].hydrogen_bond, row.bins[i + 3][offset].hydrogen_bond};
    return vld1q_f32(values.data());
}

void accumulate_row(const RowCells& row, float* map, float* strongest, unsigned t, unsigned map_count) {
    const unsigned upper = t + map_count;
    unsigned i = 0;
    for (; i + 4 <= row.count; i += 4) {
        const auto a = gather_base(row, i, t);
        const auto b = gather_base(row, i, upper);
        const auto fraction = vld1q_f32(row.fractions.data() + i);
        const auto energy = vfmaq_f32(a, fraction, vsubq_f32(b, a));
        auto total = vaddq_f32(vld1q_f32(map + i), energy);
        if (strongest) {
            const auto mask = vld1q_u32(row.polar.data() + i);
            if (vmaxvq_u32(mask)) {
                const auto lo = gather_bond(row, i, t);
                const auto hi = gather_bond(row, i, upper);
                const auto bond = vmulq_f32(vfmaq_f32(lo, fraction, vsubq_f32(hi, lo)),
                                            vld1q_f32(row.angular.data() + i));
                total = vbslq_f32(mask, vfmaq_n_f32(total, bond, .2f), total);
                const auto old = vld1q_f32(strongest + i);
                vst1q_f32(strongest + i, vbslq_f32(vandq_u32(mask, vcltq_f32(bond, old)), bond, old));
            }
        }
        vst1q_f32(map + i, total);
    }
    for (; i < row.count; ++i) {
        const auto& a = row.bins[i][t];
        const auto& b = row.bins[i][upper];
        const float fraction = row.fractions[i];
        map[i] += a.base + fraction * (b.base - a.base);
        if (strongest && row.polar[i]) {
            const float bond = (a.hydrogen_bond + fraction * (b.hydrogen_bond - a.hydrogen_bond)) * row.angular[i];
            map[i] += .2f * bond;
            strongest[i] = std::min(strongest[i], bond);
        }
    }
}
#endif

// Match the compiler and floating-point configuration qualified for this fill.
#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && \
    defined(__apple_build_version__) && __apple_build_version__ == 21000101 && \
    defined(NDEBUG) && !defined(__FAST_MATH__)
#define DOCKING_INTERLEAVED_FILL
#include "interleaved_grid.inc"
#endif

} // namespace

Grid::Grid(std::span<const Atom> receptor, Box box, float spacing, std::filesystem::path cache,
           std::optional<ScoreWeights> weights, std::span<const Hotspot> hotspots)
    : minimum_(box.center - box.size * 0.5f), maximum_(box.center + box.size * 0.5f),
      cache_(std::move(cache)), weights_(weights) {
    const std::array widths{box.size.x, box.size.y, box.size.z};
    std::size_t volume = 1;
    for (unsigned axis = 0; axis < 3; ++axis) {
        const double intervals = std::max(1.0, std::ceil(static_cast<double>(widths[axis]) / spacing));
        if (intervals + 1 > max_grid_bytes / sizeof(float) / volume) {
            throw std::runtime_error("grid exceeds the 768 MiB size limit");
        }
        dimensions_[axis] = static_cast<int>(intervals) + 1;
        volume *= static_cast<unsigned>(dimensions_[axis]);
    }
    spacing_ = {box.size.x / (dimensions_[0] - 1), box.size.y / (dimensions_[1] - 1),
                box.size.z / (dimensions_[2] - 1)};
    inverse_spacing_ = {1 / spacing_.x, 1 / spacing_.y, 1 / spacing_.z};
    for (const auto& atom : receptor) {
        const Vec p = atom.position;
        const Vec closest{std::clamp(p.x, minimum_.x, maximum_.x),
                          std::clamp(p.y, minimum_.y, maximum_.y),
                          std::clamp(p.z, minimum_.z, maximum_.z)};
        const Vec gap = p - closest;
        if (dot(gap, gap) < squared_cutoff) {
            sites_.push_back({p - minimum_, atom.type, 0, atom.polar_axis, atom.role});
        }
    }
    if (sites_.empty()) throw std::runtime_error("search box is outside the receptor");
    for (auto site : hotspots) {
        if (!contains(site.position)) throw std::runtime_error("interaction anchor is outside the search box");
        site.position -= minimum_;
        hotspots_.push_back(site);
    }
    if (!cache_.empty()) {
        cache_ /= "maps-v2";
        std::filesystem::create_directories(cache_);
    }
}

Grid::Grid(std::span<const Atom> receptor, std::span<const Ligand> ligands, Box box,
           float spacing, unsigned threads)
    : Grid(receptor, box, spacing) {
    prepare(ligands, threads);
}

bool Grid::permits_incremental_archive_maps([[maybe_unused]] unsigned types,
                                           [[maybe_unused]] unsigned threads) const {
#if defined(DOCKING_INTERLEAVED_FILL)
    // Restrict sharing to the fill whose independent type lanes use identical
    // arithmetic for every supported pack width. Never mix fill algorithms.
    const auto [nx, ny, nz] = dimensions_;
    const auto plane = static_cast<std::size_t>(nx) * ny;
    const auto slabs = std::min(static_cast<unsigned>(nz), 2 * threads);
    return !weights_ && types > 0 && types <= 24 && plane * std::min(threads, slabs) <= 65536;
#else
    return false;
#endif
}

std::size_t Grid::prepare(std::span<const Ligand> ligands, unsigned threads) {
    std::array<bool, type_count> needed{};
    for (const auto& ligand : ligands) {
        for (const auto index : ligand.heavy_atoms) needed[type_index(ligand.atoms[index].type)] = true;
    }
    return prepare_types(needed, threads);
}

std::size_t Grid::prepare_all(unsigned threads) {
    std::array<bool, type_count> needed;
    needed.fill(true);
    needed[type_index(Type::hydrogen)] = false;
    return prepare_types(needed, threads);
}

std::size_t Grid::prepare_types(const std::array<bool, type_count>& needed, unsigned threads) {
    std::vector<Type> types;
    std::size_t resident = 0;
    for (unsigned i = 0; i < type_count; ++i) {
        if (!values_[i].empty()) ++resident;
        else if (needed[i]) types.push_back(static_cast<Type>(i));
    }
    if (types.empty()) return 0;
    const auto requested = types.size();
    const auto [nx, ny, nz] = dimensions_;
    const auto stride_z = static_cast<std::size_t>(nx) * ny;
    const auto volume = stride_z * nz;
    if (resident + types.size() + std::min(types.size(), static_cast<std::size_t>(threads))
        > max_grid_bytes / sizeof(float) / volume) {
        throw std::runtime_error("interaction maps exceed the 768 MiB size limit");
    }
    std::vector<std::byte> cache_key;
    if (!cache_.empty()) {
        constexpr std::string_view build = "FDGRID2:" DOCKING_GRID_ABI;
        const auto bytes = std::as_bytes(std::span(build));
        cache_key.assign(bytes.begin(), bytes.end());
        for (const auto n : dimensions_) grid_cache::append(cache_key, static_cast<std::uint32_t>(n));
        for (const auto v : {minimum_, maximum_, spacing_}) grid_cache::append(cache_key, v);
        grid_cache::append(cache_key, static_cast<std::uint32_t>(weights_.has_value()));
        if (weights_) {
            for (unsigned j = 0; j < receptor_term_count; ++j) grid_cache::append(cache_key, weights_->values[j]);
        }
        grid_cache::append(cache_key, static_cast<std::uint64_t>(sites_.size()));
        for (const auto& atom : sites_) {
            grid_cache::append(cache_key, atom.position);
            grid_cache::append(cache_key, atom.polar_axis);
            grid_cache::append(cache_key, static_cast<std::uint32_t>(type_index(atom.type)));
            if (weights_) grid_cache::append(cache_key, static_cast<std::uint32_t>(atom.role));
        }
        grid_cache::append(cache_key, static_cast<std::uint32_t>(hotspots_.size()));
        for (const auto& site : hotspots_) {
            grid_cache::append(cache_key, site.position);
            grid_cache::append(cache_key, static_cast<std::uint32_t>(site.role));
            grid_cache::append(cache_key, site.width);
            grid_cache::append(cache_key, site.strength);
        }
        const auto context_size = cache_key.size();
        std::erase_if(types, [&](Type type) {
            const auto index = type_index(type);
            cache_key.resize(context_size);
            grid_cache::append(cache_key, static_cast<std::uint32_t>(index));
            const auto file = grid_cache::filename(cache_, cache_key);
            auto map = grid_cache::load(file, cache_key, volume);
            if (!map || !std::ranges::all_of(map->anchors, [&](Vec point) { return contains(point, 0.001f); })) {
                return false;
            }
            values_[index] = std::move(map->values);
            anchors_[index] = std::move(map->anchors);
            ++loaded_maps_;
            return true;
        });
        cache_key.resize(context_size);
    }
    if (types.empty()) return requested;
    std::array<bool, type_count> receptor_types{};
    for (const auto& site : sites_) receptor_types[type_index(site.type)] = true;

    const auto map_count = static_cast<unsigned>(types.size());
    std::vector<float*> maps;
    std::vector<int> bond_maps;
    unsigned bond_map_count = 0;
    for (const auto type : types) {
        auto& map = values_[type_index(type)];
        map.resize(volume);
        maps.push_back(map.data());
        anchors_[type_index(type)].reserve(48);
        const auto properties = chemistry(type);
        bond_maps.push_back(properties.donor || properties.acceptor
                                ? static_cast<int>(bond_map_count++) : -1);
    }

    if (weights_) {
        fill_weighted_grid(types, threads);
    } else
#if defined(DOCKING_INTERLEAVED_FILL)
    if (!fill_interleaved(types, sites_, receptor_types, dimensions_, spacing_, maps, bond_maps, threads))
#endif
    {
        // Pack tables by receptor type and distance so one distance lookup
        // updates all ligand atom types at a grid point.
        const auto table_stride = static_cast<std::size_t>(table_size) * map_count;
        std::vector<PairScore> tables(type_count * table_stride);
        parallel_for(type_count, threads, [&](unsigned receptor_type) {
            if (!receptor_types[receptor_type]) return;
            auto* table = tables.data() + receptor_type * table_stride;
            for (int r = 0; r < table_size - 1; ++r) {
                const float distance = std::sqrt(static_cast<float>(r) / resolution);
                for (unsigned t = 0; t < map_count; ++t) {
                    table[r * map_count + t] = interaction(types[t], static_cast<Type>(receptor_type), distance);
                }
            }
        });

        // Each worker owns a disjoint slab. Private polar scratch only needs
        // to hold one plane, and repeated geometry is shared by every map.
        const auto slab_count = std::min(static_cast<unsigned>(nz), 2 * threads);
        const auto fill_grid = [&]<bool contiguous>() {
            parallel_for(slab_count, threads, [&](unsigned slab) {
                std::vector<float> strongest(static_cast<std::size_t>(bond_map_count) * stride_z);
                std::vector<float*> plane_maps(map_count);
                const int begin = static_cast<int>(static_cast<std::size_t>(slab) * nz / slab_count);
                const int end = static_cast<int>(static_cast<std::size_t>(slab + 1) * nz / slab_count);
                for (int z = begin; z < end; ++z) {
                    std::ranges::fill(strongest, 0.0f);
                    for (unsigned t = 0; t < map_count; ++t) plane_maps[t] = maps[t] + z * stride_z;
                    for (const auto& site : sites_) {
                        const float dz = z * spacing_.z - site.position.z;
                        const float zz = dz * dz;
                        if (zz >= squared_cutoff) continue;
                        const auto [x0, x1] = range(site.position.x, spacing_.x, nx);
                        const auto [y0, y1] = range(site.position.y, spacing_.y, ny);
                        const auto* table = tables.data() + type_index(site.type) * table_stride;
                        const auto receptor_chemistry = chemistry(site.type);
                        const bool polar_receptor = receptor_chemistry.acceptor || receptor_chemistry.donor;
                        const bool directed = dot(site.polar_axis, site.polar_axis) > 0.5f;
                        for (int y = y0; y <= y1; ++y) {
                            const float dy = y * spacing_.y - site.position.y;
                            const float yyzz = dy * dy + zz;
                            if (yyzz >= squared_cutoff) continue;
                            const auto offset = static_cast<std::size_t>(y) * nx;
#if DOCKING_CONTIGUOUS_ROWS
                            if constexpr (contiguous) {
                                for (int base_x = x0; base_x <= x1; base_x += row_chunk) {
                                    int first_x = base_x;
                                    RowCells row;
                                    const int limit_x = std::min(x1 + 1, base_x + static_cast<int>(row_chunk));
                                    bool any_polar = false;
                                    for (int x = base_x; x < limit_x; ++x) {
                                        const float dx = x * spacing_.x - site.position.x;
                                        const float squared = dx * dx + yyzz;
                                        if (squared >= squared_cutoff) {
                                            if (row.count) break;
                                            continue;
                                        }
                                        if (!row.count) first_x = x;
                                        const auto j = row.count++;
                                        const float bin = squared * resolution;
                                        const auto base = static_cast<int>(bin);
                                        row.fractions[j] = bin - base;
                                        row.bins[j] = table + base * map_count;
                                        const bool polar = polar_receptor && bond_map_count && squared >= 3.8f && squared <= 17.0f;
                                        row.polar[j] = polar ? UINT32_MAX : 0;
                                        float angular = 1;
                                        if (polar && directed) {
                                            const float cosine = dot(site.polar_axis, {dx, dy, dz}) / std::sqrt(squared);
                                            const float alignment = std::clamp((cosine + 0.20f) / 0.90f, 0.0f, 1.0f);
                                            angular = 0.25f + 0.75f * alignment * alignment * (3 - 2 * alignment);
                                        }
                                        row.angular[j] = angular;
                                        any_polar |= polar;
                                    }
                                    if (!row.count) continue;
                                    const auto index = offset + first_x;
                                    for (unsigned t = 0; t < map_count; ++t) {
                                        const auto slot = bond_maps[t];
                                        auto* bonds = any_polar && slot >= 0 ? strongest.data() + slot * stride_z + index : nullptr;
                                        accumulate_row(row, plane_maps[t] + index, bonds, t, map_count);
                                    }
                                }
                            } else
#endif
                            {
                                for (int x = x0; x <= x1; ++x) {
                                    const float dx = x * spacing_.x - site.position.x;
                                    const float squared = dx * dx + yyzz;
                                    if (squared >= squared_cutoff) continue;
                                    const float bin = squared * resolution;
                                    const auto base = static_cast<int>(bin);
                                    const float fraction = bin - base;
                                    const auto* a = table + base * map_count;
                                    const auto* b = a + map_count;
                                    const auto index = offset + x;
                                    for (unsigned t = 0; t < map_count; ++t) {
                                        plane_maps[t][index] += a[t].base + fraction * (b[t].base - a[t].base);
                                    }
                                    if (!polar_receptor || !bond_map_count || squared < 3.8f || squared > 17.0f) continue;
                                    float angular = 1;
                                    if (directed) {
                                        const float cosine = dot(site.polar_axis, {dx, dy, dz}) / std::sqrt(squared);
                                        const float alignment = std::clamp((cosine + 0.20f) / 0.90f, 0.0f, 1.0f);
                                        angular = 0.25f + 0.75f * alignment * alignment * (3 - 2 * alignment);
                                    }
                                    for (unsigned t = 0; t < map_count; ++t) {
                                        if (bond_maps[t] < 0) continue;
                                        const float bond = (a[t].hydrogen_bond
                                            + fraction * (b[t].hydrogen_bond - a[t].hydrogen_bond)) * angular;
                                        plane_maps[t][index] += 0.2f * bond;
                                        auto& current = strongest[bond_maps[t] * stride_z + index];
                                        current = std::min(current, bond);
                                    }
                                }
                            }
                        }
                    }
                    for (unsigned t = 0; t < map_count; ++t) {
                        if (bond_maps[t] < 0) continue;
                        auto* map = plane_maps[t];
                        const auto* bonds = strongest.data() + bond_maps[t] * stride_z;
                        for (std::size_t j = 0; j < stride_z; ++j) map[j] += 0.8f * bonds[j];
                    }
                }
            });
        };
#if DOCKING_CONTIGUOUS_ROWS
        if (map_count >= 8) fill_grid.operator()<true>();
        else
#endif
            fill_grid.operator()<false>();
    }

    parallel_for(map_count, threads, [&](unsigned i) { refresh_anchors(types[i]); });
    if (!cache_.empty()) {
        const auto context_size = cache_key.size();
        for (const auto type : types) {
            const auto index = type_index(type);
            cache_key.resize(context_size);
            grid_cache::append(cache_key, static_cast<std::uint32_t>(index));
            const auto file = grid_cache::filename(cache_, cache_key);
            if (grid_cache::save(file, cache_key, values_[index], anchors_[index])) ++stored_maps_;
        }
    }
    return requested;
}

void Grid::refresh_anchors(Type type) {
    const auto [nx, ny, nz] = dimensions_;
    const auto stride_z = static_cast<std::size_t>(nx) * ny;
    const auto& values = values_[type_index(type)];
    struct Minimum {
        float score;
        Vec position;
    };
    std::vector<Minimum> minima;
    for (int z = 1; z < nz - 1; ++z) {
        for (int y = 1; y < ny - 1; ++y) {
            const auto row = static_cast<std::size_t>(z) * stride_z + static_cast<std::size_t>(y) * nx;
            for (int x = 1; x < nx - 1; ++x) {
                const auto index = row + x;
                const float score = values[index];
                if (score >= -0.05f || score >= values[index - 1] || score > values[index + 1]
                    || score >= values[index - nx] || score > values[index + nx]
                    || score >= values[index - stride_z] || score > values[index + stride_z]) continue;
                minima.push_back({score, minimum_ + Vec{x * spacing_.x, y * spacing_.y, z * spacing_.z}});
            }
        }
    }
    std::ranges::sort(minima, {}, &Minimum::score);
    auto& anchors = anchors_[type_index(type)];
    anchors.clear();
    for (const auto& minimum : minima) {
        if (std::ranges::any_of(anchors, [&](Vec anchor) {
                const Vec gap = anchor - minimum.position;
                return dot(gap, gap) < 1.7f * 1.7f;
            })) continue;
        anchors.push_back(minimum.position);
        if (anchors.size() == 48) break;
    }
}

void Grid::add_pair_field(std::span<const float> coefficients, float strength, unsigned threads) {
    if (!pair_field::valid(coefficients) || !std::isfinite(strength) || strength <= 0
        || strength > pair_field::strength_limit || !threads || !cache_.empty() || weights_)
        throw std::invalid_argument("invalid pair field or incompatible grid scoring");

    struct Map {
        float* values;
        const float* base;
        const float* directional;
    };
    struct PairMaps {
        std::vector<Map> maps;
        bool directional = false;
    };
    std::array<std::array<PairMaps, pair_field::role_count>, type_count> pair_maps;
    std::vector<Type> prepared;
    for (unsigned ligand = 0; ligand < type_count; ++ligand) {
        if (values_[ligand].empty()) continue;
        const auto ligand_type = static_cast<Type>(ligand);
        prepared.push_back(ligand_type);
        for (unsigned receptor = 0; receptor < type_count; ++receptor) {
            const auto receptor_type = static_cast<Type>(receptor);
            for (unsigned role = 0; role < pair_field::role_count; ++role) {
                const auto offset = pair_field::index(ligand_type, receptor_type, static_cast<ReceptorRole>(role), 0);
                const auto* base = coefficients.data() + offset;
                const auto* directional = base + pair_field::knot_count;
                const auto nonzero = [](const float* row) {
                    return std::ranges::any_of(std::span(row, pair_field::knot_count), [](float value) { return value != 0; });
                };
                if (!pair_field::complementary(ligand_type, receptor_type) || !nonzero(directional))
                    directional = nullptr;
                if (!directional && !nonzero(base)) continue;
                auto& pair = pair_maps[receptor][role];
                pair.maps.push_back({values_[ligand].data(), base, directional});
                pair.directional |= directional != nullptr;
            }
        }
    }
    if (prepared.empty()) throw std::invalid_argument("prepare interaction maps before adding a pair field");

    // As in the native fill, workers own disjoint voxel slabs. Distances and
    // receptor-axis alignments are calculated once across all ligand maps.
    const auto [nx, ny, nz] = dimensions_;
    const auto stride_z = static_cast<std::size_t>(nx) * ny;
    const unsigned slabs = std::min(static_cast<unsigned>(nz), threads);
    parallel_for(slabs, threads, [&](unsigned slab) {
        const int begin = static_cast<int>(static_cast<std::size_t>(slab) * nz / slabs);
        const int end = static_cast<int>(static_cast<std::size_t>(slab + 1) * nz / slabs);
        for (const auto& site : sites_) {
            const auto& pair = pair_maps[type_index(site.type)][static_cast<unsigned>(site.role)];
            if (pair.maps.empty()) continue;
            const auto [x0, x1] = range(site.position.x, spacing_.x, nx);
            const auto [y0, y1] = range(site.position.y, spacing_.y, ny);
            const auto [z0, z1] = range(site.position.z, spacing_.z, nz);
            for (int z = std::max(begin, z0); z <= std::min(end - 1, z1); ++z) {
                const float dz = z * spacing_.z - site.position.z;
                for (int y = y0; y <= y1; ++y) {
                    const float dy = y * spacing_.y - site.position.y;
                    const float yyzz = dy * dy + dz * dz;
                    if (yyzz >= squared_cutoff) continue;
                    const auto offset = static_cast<std::size_t>(z) * stride_z + static_cast<std::size_t>(y) * nx;
                    for (int x = x0; x <= x1; ++x) {
                        const float dx = x * spacing_.x - site.position.x;
                        const float squared = dx * dx + yyzz;
                        if (squared < pair_field::minimum_distance * pair_field::minimum_distance || squared >= squared_cutoff)
                            continue;
                        const float distance = std::sqrt(squared);
                        const auto basis = pair_field::radial(distance);
                        const float angular = pair.directional ? pair_field::alignment(site.polar_axis, {dx, dy, dz}, distance) : 0.0f;
                        for (const auto& map : pair.maps) {
                            float value = pair_field::evaluate(map.base, basis);
                            if (map.directional) value += angular * pair_field::evaluate(map.directional, basis);
                            map.values[offset + x] += strength * value;
                        }
                    }
                }
            }
        }
    });
    parallel_for(static_cast<unsigned>(prepared.size()), threads, [&](unsigned i) { refresh_anchors(prepared[i]); });
}

// Build a smooth bounded attraction to the occupied site. Each voxel uses
// only the strongest matching site atom, avoiding reward from double occupancy.
void Grid::add_site_prior(std::span<const SiteMarker> marker, float strength, unsigned threads) {
    if (marker.empty() || marker.size() > 4096 || !std::isfinite(strength)
        || strength <= 0 || strength > 8 || !cache_.empty())
        throw std::invalid_argument("invalid or cached site field");
    const auto element = [](Type type) -> unsigned {
        switch (type) {
        case Type::hydrogen: return 1;
        case Type::carbon: case Type::polar_carbon: return 6;
        case Type::nitrogen: case Type::nitrogen_donor: case Type::nitrogen_acceptor:
        case Type::nitrogen_both: case Type::positive_nitrogen: case Type::sulfonamide_nitrogen:
        case Type::positive_aprotic_nitrogen: case Type::histidinium_nitrogen:
        case Type::shared_aprotic_nitrogen: case Type::guanidinium_donor:
        case Type::guanidinium_aprotic: case Type::negative_nitrogen:
        case Type::negative_nitrogen_donor: return 7;
        case Type::oxygen: case Type::oxygen_donor: case Type::oxygen_acceptor:
        case Type::oxygen_both: case Type::negative_oxygen: case Type::carboxylate_oxygen:
        case Type::sulfonate_oxygen: case Type::phosphate_oxygen: return 8;
        case Type::sulfur: case Type::sulfur_acceptor: case Type::negative_sulfur: return 16;
        case Type::phosphorus: return 15;
        case Type::fluorine: return 9;
        case Type::chlorine: return 17;
        case Type::bromine: return 35;
        case Type::iodine: return 53;
        default: return 0;
        }
    };
    for (const auto& atom : marker) {
        if (atom.element < 2 || atom.element > 118 || !std::isfinite(atom.position.x)
            || !std::isfinite(atom.position.y) || !std::isfinite(atom.position.z)
            || !contains(atom.position))
            throw std::invalid_argument("invalid site marker atom");
    }
    const auto [nx, ny, nz] = dimensions_;
    const auto stride = static_cast<std::size_t>(nx) * ny;
    parallel_for(type_count, threads, [&](unsigned index) {
        auto& values = values_[index];
        if (values.empty()) return;
        const auto kind = static_cast<Type>(index);
        const auto z = element(kind);
        std::vector<float> prior(values.size(), 0.0f);
        const auto family = [](unsigned e) {
            if (e == 7 || e == 8 || e == 16 || e == 15) return 7u;
            if (e == 9 || e == 17 || e == 35 || e == 53) return 9u;
            return e;
        };
        constexpr float cutoff = 4.2f, width = 1.3f;
        for (const auto& m : marker) {
            const auto p = m.position - minimum_;
            const float weight = z == m.element ? 1.f : family(z) == family(m.element) ? .72f : .40f;
            const auto bounds = [](float x, float step, int n) {
                return std::array<int, 2>{std::max(0, static_cast<int>(std::floor((x - cutoff) / step))),
                    std::min(n-1, static_cast<int>(std::ceil((x + cutoff) / step)))};
            };
            const auto [x0,x1] = bounds(p.x, spacing_.x, nx);
            const auto [y0,y1] = bounds(p.y, spacing_.y, ny);
            const auto [z0,z1] = bounds(p.z, spacing_.z, nz);
            for (int k=z0; k<=z1; ++k) for (int j=y0; j<=y1; ++j) for (int i=x0; i<=x1; ++i) {
                const auto d = Vec{i*spacing_.x,j*spacing_.y,k*spacing_.z} - p;
                const float distance = dot(d,d);
                if (distance > cutoff*cutoff) continue;
                const auto slot = static_cast<std::size_t>(k)*stride + static_cast<std::size_t>(j)*nx+i;
                prior[slot] = std::max(prior[slot], weight * std::exp(-distance/(2*width*width)));
            }
        }
        for (std::size_t i=0; i<values.size(); ++i) values[i] -= strength * prior[i];
        // Merge marker locations into the chemically ranked set of seed points.
        auto& anchors = anchors_[index];
        std::vector<Vec> candidates = anchors;
        for (const auto& m : marker) candidates.push_back(m.position);
        std::stable_sort(candidates.begin(), candidates.end(), [&](Vec a, Vec b) {
            return sample(kind,a).score < sample(kind,b).score;
        });
        anchors.clear();
        for (const auto p : candidates) {
            if (std::ranges::any_of(anchors, [&](Vec old) { return dot(old-p,old-p) < 1.7f*1.7f; }))
                continue;
            anchors.push_back(p);
            if (anchors.size() == 48) break;
        }
    });
}

bool Grid::contains(Vec point, float tolerance) const {
    return point.x >= minimum_.x - tolerance && point.x <= maximum_.x + tolerance
        && point.y >= minimum_.y - tolerance && point.y <= maximum_.y + tolerance
        && point.z >= minimum_.z - tolerance && point.z <= maximum_.z + tolerance;
}

} // namespace dock
