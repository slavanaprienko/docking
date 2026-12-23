// Bounded evaluation of the existing FDCHOICE v1 trees. Each lane owns one
// atom. Reorder atoms freely, but preserve the double sum in saved tree order.
#include "rigid_api.hpp"
#include "ranges.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int columns = 160, trees = 128, splits = 22, leaves = 23, depth = 6;
struct Node {
    double threshold;
    std::uint8_t feature;
    std::int8_t child[2];
};
using Tree = std::array<Node, splits>;
using Forest = std::array<Tree, trees>;

// Only inspect reachable splits. The serialized tail after the last occupied
// node is padding. Bound the traversal even for malformed or cyclic input.
bool valid(const Tree& tree, int node = 0, int level = 0) {
    if (node < 0)
        return node >= -leaves;
    if (level == depth || node >= splits)
        return false;
    const Node& n = tree[node];
    return n.feature < columns && std::isfinite(n.threshold) &&
           valid(tree, n.child[0], level + 1) && valid(tree, n.child[1], level + 1);
}

// Walk a small tile of atoms through the same tree before moving to the
// next tree. The tile, tree and output fit together in L1 cache.
void predict(const Forest& forest, const double* value, const float* x,
             double* out, std::size_t first, std::size_t last) {
    constexpr std::size_t width = 32;
    for (std::size_t i = first; i < last; i += width) {
        auto count = std::min(width, last - i);
        std::array<double, width> sums{};
        for (int t = 0; t < trees; ++t) {
            const Tree& tree = forest[t];
            // Interleave independent walks so a dependent lookup for one
            // atom can overlap the comparisons for the others. Finished
            // walks keep their negative leaf index until the last level.
            constexpr std::size_t lanes = 8;
            std::size_t j = 0;
            for (; j + lanes <= count; j += lanes) {
                std::array<int, lanes> node{};
                for (int level = 0; level < depth; ++level) {
                    for (std::size_t a = 0; a < lanes; ++a) {
                        const auto& n = tree[std::max(node[a], 0)];
                        const float* row = x + (i + j + a) * columns;
                        int next = n.child[row[n.feature] > n.threshold];
                        node[a] = node[a] < 0 ? node[a] : next;
                    }
                }
                for (std::size_t a = 0; a < lanes; ++a) {
                    double y = value[t * leaves - 1 - node[a]];
                    sums[j + a] = t == 0 ? y : sums[j + a] + y;
                }
            }
            for (; j < count; ++j) {
                const float* row = x + (i + j) * columns;
                int k = 0;
                do {
                    const Node& n = tree[k];
                    k = n.child[row[n.feature] > n.threshold];
                } while (k >= 0);
                double y = value[t * leaves - 1 - k];
                sums[j] = t == 0 ? y : sums[j] + y;
            }
        }
        std::copy_n(sums.data(), count, out + i);
    }
}
} // namespace

FD_RIGID_API int fixed_dock_choice_predict(
    std::size_t rows, const float* x, const std::uint8_t* feature, const double* threshold,
    const std::int8_t* left, const std::int8_t* right, const double* value,
    double* out, unsigned threads) noexcept {
    if (!rows || rows > 1152 * 2048 || !x || !feature || !threshold || !left ||
        !right || !value || !out || !threads || threads > 256)
        return 1;
    Forest forest;
    for (int t = 0; t < trees; ++t) {
        for (int j = 0; j < splits; ++j) {
            int k = t * splits + j;
            forest[t][j] = Node{threshold[k], feature[k], {left[k], right[k]}};
        }
        if (!valid(forest[t]))
            return 1;
    }
    auto finite = [](auto n) { return std::isfinite(n); };
    if (!std::all_of(x, x + rows * columns, finite) ||
        !std::all_of(value, value + trees * leaves, finite))
        return 1;
    try {
        dock::refine::ranges(rows, threads, [&](std::size_t first, std::size_t last) {
            predict(forest, value, x, out, first, last);
        });
        return 0;
    } catch (...) {
        return 2;
    }
}
