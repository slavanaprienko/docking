#pragma once

#include "dock.hpp"

namespace dock {

using PoseFeatures = std::array<float, 195>;

// Training uses exactly the same descriptor calculation as inference.
std::vector<PoseFeatures> pose_features(std::span<const Atom> receptor, const Ligand& ligand,
                                        std::span<const Result> candidates);

// Scores describe poses of one molecule in one site. They do not share a
// numerical scale across ligands. Preserve the native energy in every Result.
struct PoseRanking {
    // Indices point into the input pool. The two score vectors have one
    // entry for each candidate in the original start order.
    std::vector<unsigned> indices;
    std::vector<float> evidence;
    std::vector<float> preference;
};

class PoseRanker {
public:
    explicit PoseRanker(const std::filesystem::path& path);
    PoseRanking rank(std::span<const Atom> receptor, const Ligand& ligand,
                     std::span<const Result> candidates, unsigned modes) const;

private:
    struct Node {
        double value;
        unsigned feature, right;
    };
    using Tree = std::vector<Node>;
    std::array<std::vector<Tree>, 3> forests_;
    static void read_node(std::istream& input, Tree& tree, unsigned depth);
    std::array<float, 3> predict(std::span<const float> features) const;
};

} // namespace dock
