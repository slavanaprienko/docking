#include "template_packing.hpp"

namespace dock {

TemplatePacking::TemplatePacking(const Grid& grid) : grid_(grid) {
    for (unsigned i = 0; i < type_count; ++i) {
        const float radius = chemistry(static_cast<Type>(i)).radius;
        const auto found = std::ranges::find(radii_, radius);
        radius_for_type_[i] = static_cast<unsigned>(found - radii_.begin());
        if (found == radii_.end()) radii_.push_back(radius);
    }

    // Store each slab's possible contributors in original receptor order.
    // Expanding the lower end by one cell makes the lookup conservative.
    const int last = grid_.dimensions_[0] - 1;
    const auto lattice = [&](double x) {
        return static_cast<int>(std::clamp(x / grid_.spacing_.x, 0.0, double(last)));
    };
    for (const auto& atom : grid_.sites_) {
        const auto radius = radius_for_type_[type_index(atom.type)];
        const int begin = std::max(0, lattice(double(atom.position.x) - cutoff) - 1);
        const int end = std::min(last, lattice(double(atom.position.x) + cutoff) + 1);
        for (int slab = begin / slab_width; slab <= end / slab_width; ++slab) {
            slabs_[slab].push_back({atom.position, radius});
        }
    }
}

float TemplatePacking::node(Field& field, int x, int y, int z) const {
    const int nx = grid_.dimensions_[0], ny = grid_.dimensions_[1];
    const auto key = x + std::size_t(nx) * (y + std::size_t(ny) * z);
    if (const auto found = field.nodes.find(key); found != field.nodes.end()) return found->second;
    const auto slab = slabs_.find(x / slab_width);
    if (slab == slabs_.end()) return 0;

    const Vec point{x * grid_.spacing_.x, y * grid_.spacing_.y, z * grid_.spacing_.z};
    float score = 0;
    for (const auto& atom : slab->second) {
        const auto d = point - atom.position;
        const float squared = d.x * d.x + (d.y * d.y + d.z * d.z);
        if (squared >= cutoff * cutoff) continue;
        const float bin = squared * resolution;
        const int index = static_cast<int>(bin);
        const auto& table = field.tables[atom.radius];
        score += table[index] + (bin - index) * (table[index + 1] - table[index]);
    }
    if (field.nodes.size() < max_saved_nodes) field.nodes.emplace(key, score);
    return score;
}

double TemplatePacking::sample(Field& field, Vec position) const {
    const auto cell = [](float p, float low, float high, float inverse, int count) {
        const float index = (std::clamp(p, low, high) - low) * inverse;
        const int base = std::min(static_cast<int>(index), count - 2);
        return std::pair{base, std::min(index - base, 1.0f)};
    };
    const auto low = grid_.minimum_, high = grid_.maximum_, inverse = grid_.inverse_spacing_;
    const auto [nx, ny, nz] = grid_.dimensions_;
    const auto [x, fx] = cell(position.x, low.x, high.x, inverse.x, nx);
    const auto [y, fy] = cell(position.y, low.y, high.y, inverse.y, ny);
    const auto [z, fz] = cell(position.z, low.z, high.z, inverse.z, nz);
    double score = 0;
    for (int corner = 0; corner < 8; ++corner) {
        const int dx = corner & 1, dy = (corner >> 1) & 1, dz = corner >> 2;
        const double weight = double(dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
        if (weight != 0) score += weight * node(field, x + dx, y + dy, z + dz);
    }
    return score;
}

std::vector<float> TemplatePacking::scores(const Ligand& ligand, std::span<const Result> poses) {
    std::array<std::vector<unsigned>, type_count> groups;
    for (const auto index : ligand.heavy_atoms) {
        groups[radius_for_type_[type_index(ligand.atoms[index].type)]].push_back(index);
    }
    std::vector<double> totals(poses.size());
    for (unsigned radius = 0; radius < radii_.size(); ++radius) {
        if (groups[radius].empty()) continue;
        auto& field = fields_[radius];
        const std::lock_guard lock(field.mutex);
        if (field.tables.empty()) {
            field.tables.resize(radii_.size());
            for (std::size_t r = 0; r < radii_.size(); ++r) {
                const float contact = radii_[radius] + radii_[r];
                for (int i = 0; i < table_size - 1; ++i) {
                    const float distance = std::sqrt(static_cast<float>(i) / resolution);
                    const float gap = (distance - contact - 0.35f) / 0.88f;
                    const float edge = std::clamp(cutoff - distance, 0.0f, 1.0f);
                    const float taper = edge * edge * (3 - 2 * edge);
                    field.tables[r][i] = -0.12f * std::exp(-gap * gap) * taper;
                }
            }
        }
        for (std::size_t i = 0; i < poses.size(); ++i) {
            for (const auto atom : groups[radius]) {
                totals[i] += sample(field, poses[i].coordinates[atom]);
            }
        }
    }
    return {totals.begin(), totals.end()};
}

} // namespace dock
