#pragma once

#include "dock.hpp"

#include <unordered_map>

namespace dock {

// Reconstruct the signed generic attraction on the existing grid lattice for
// exported poses. Distinct atom types of the same radius share this field.
class TemplatePacking {
public:
    explicit TemplatePacking(const Grid& grid);
    std::vector<float> scores(const Ligand& ligand, std::span<const Result> poses);

private:
    static constexpr float cutoff = 7;
    static constexpr int resolution = 64;
    static constexpr int table_size = static_cast<int>(cutoff * cutoff * resolution) + 2;
    static constexpr int slab_width = 16;
    static constexpr std::size_t max_saved_nodes = 65536;

    struct Site {
        Vec position;
        unsigned radius;
    };

    struct Field {
        std::mutex mutex;
        std::vector<std::array<float, table_size>> tables;
        std::unordered_map<std::size_t, float> nodes;
    };

    float node(Field& field, int x, int y, int z) const;
    double sample(Field& field, Vec position) const;

    const Grid& grid_;
    std::vector<float> radii_;
    std::array<unsigned, type_count> radius_for_type_{};
    std::unordered_map<int, std::vector<Site>> slabs_;
    std::array<Field, type_count> fields_;
};

} // namespace dock
