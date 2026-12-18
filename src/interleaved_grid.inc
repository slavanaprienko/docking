// Included in the private namespace of grid.cpp on qualified Apple ARM64 builds.
// Update four ligand atom types per vector at one voxel. Only the active
// plane is interleaved. Finished maps keep the original x-fastest layout.
bool fill_interleaved(std::span<const Type> types, std::span<const Atom> sites,
                      const std::array<bool, type_count>& receptor_types,
                      std::array<int, 3> dimensions, Vec spacing,
                      std::span<float* const> maps, std::span<const int> bond_maps,
                      unsigned threads) {
    const auto [nx, ny, nz] = dimensions;
    const auto plane = static_cast<std::size_t>(nx) * ny;
    const auto slab_count = std::min(static_cast<unsigned>(nz), 2 * threads);
    // Keep two padded buffers across active workers within 12 MiB.
    if (plane * std::min(threads, slab_count) > 65536) return false;
    const bool has_bonds = std::ranges::any_of(bond_maps, [](int i) { return i >= 0; });
    const auto fill = [&]<unsigned Packs>() {
        using Cell = std::array<float32x4_t, Packs>;
        std::array<uint32x4_t, Packs> mask{};
        for (unsigned t = 0; t < types.size(); ++t)
            if (bond_maps[t] >= 0) mask[t / 4][t % 4] = UINT32_MAX;
        // Build tables only for atom types present in the receptor.
        std::array<std::vector<Cell>, type_count> radial, bonds;
        parallel_for(type_count, threads, [&](unsigned r) {
            if (!receptor_types[r]) return;
            auto& base = radial[r];
            auto& bond = bonds[r];
            base.resize(table_size);
            bond.resize(table_size);
            for (int i = 0; i < table_size - 1; ++i) {
                const float distance = std::sqrt(static_cast<float>(i) / resolution);
                for (unsigned t = 0; t < types.size(); ++t) {
                    const auto v = interaction(types[t], static_cast<Type>(r), distance);
                    base[i][t / 4][t % 4] = v.base;
                    bond[i][t / 4][t % 4] = v.hydrogen_bond;
                }
            }
        });
        parallel_for(slab_count, threads, [&](unsigned slab) {
            std::vector<Cell> totals(plane), strongest(plane);
            const int begin = static_cast<int>(static_cast<std::size_t>(slab) * nz / slab_count);
            const int end = static_cast<int>(static_cast<std::size_t>(slab + 1) * nz / slab_count);
            for (int z = begin; z < end; ++z) {
                std::ranges::fill(totals, Cell{});
                std::ranges::fill(strongest, Cell{});
                for (const auto& site : sites) {
                    const float dz = z * spacing.z - site.position.z;
                    const float zz = dz * dz;
                    if (zz >= squared_cutoff) continue;
                    const auto [x0, x1] = range(site.position.x, spacing.x, nx);
                    const auto [y0, y1] = range(site.position.y, spacing.y, ny);
                    const auto* base = radial[type_index(site.type)].data();
                    const auto* bond = bonds[type_index(site.type)].data();
                    const auto receptor = chemistry(site.type);
                    const bool polar = has_bonds && (receptor.acceptor || receptor.donor);
                    const bool directed = dot(site.polar_axis, site.polar_axis) > 0.5f;
                    for (int y = y0; y <= y1; ++y) {
                        const float dy = y * spacing.y - site.position.y;
                        const float yyzz = dy * dy + zz;
                        if (yyzz >= squared_cutoff) continue;
                        const auto offset = static_cast<std::size_t>(y) * nx;
                        for (int x = x0; x <= x1; ++x) {
                            const float dx = x * spacing.x - site.position.x;
                            const float squared = dx * dx + yyzz;
                            if (squared >= squared_cutoff) continue;
                            const float bin = squared * resolution;
                            const auto index = static_cast<int>(bin);
                            const float fraction = bin - index;
                            const auto& a = base[index];
                            const auto& b = base[index + 1];
                            auto& sum = totals[offset + x];
                            for (unsigned k = 0; k < Packs; ++k) {
                                const auto e = vfmaq_n_f32(a[k], b[k] - a[k], fraction);
                                sum[k] += e;
                            }
                            if (!polar || squared < 3.8f || squared > 17.0f) continue;
                            float angular = 1;
                            if (directed) {
                                const float cosine = dot(site.polar_axis, {dx, dy, dz}) / std::sqrt(squared);
                                const float alignment = std::clamp((cosine + 0.20f) / 0.90f, 0.0f, 1.0f);
                                angular = 0.25f + 0.75f * alignment * alignment * (3 - 2 * alignment);
                            }
                            const auto& lo = bond[index];
                            const auto& hi = bond[index + 1];
                            auto& best = strongest[offset + x];
                            for (unsigned k = 0; k < Packs; ++k) {
                                const auto h = vfmaq_n_f32(lo[k], hi[k] - lo[k], fraction) * angular;
                                sum[k] = vbslq_f32(mask[k], vfmaq_n_f32(sum[k], h, 0.2f), sum[k]);
                                best[k] = vbslq_f32(vcltq_f32(h, best[k]), h, best[k]);
                            }
                        }
                    }
                }
                for (unsigned t = 0; t < maps.size(); ++t) {
                    auto* out = maps[t] + z * plane;
                    for (std::size_t j = 0; j < plane; ++j) {
                        const float value = totals[j][t / 4][t % 4];
                        const float best = strongest[j][t / 4][t % 4];
                        out[j] = bond_maps[t] < 0 ? value : value + 0.8f * best;
                    }
                }
            }
        });
    };
    switch ((types.size() + 3) / 4) {
        case 1: fill.operator()<1>(); break;
        case 2: fill.operator()<2>(); break;
        case 3: fill.operator()<3>(); break;
        case 4: fill.operator()<4>(); break;
        case 5: fill.operator()<5>(); break;
        case 6: fill.operator()<6>(); break;
        default: return false;
    }
    return true;
}
