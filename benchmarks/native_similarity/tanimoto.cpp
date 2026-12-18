#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr unsigned features = 2048;
constexpr unsigned words = features / 64;
constexpr unsigned bins = 64;
constexpr unsigned bin_width = features / bins;
constexpr unsigned cutoff_scale = 256;

struct Fingerprint {
    alignas(16) std::array<std::uint64_t, words> bits{};
    alignas(16) std::array<std::uint8_t, bins> sketch{};
    unsigned size{};
};

using Order = std::array<std::uint16_t, features>;

Fingerprint fingerprint(const std::int32_t* columns, unsigned size, const Order& order) {
    Fingerprint result;
    result.size = size;
    for (unsigned i = 0; i < size; ++i) {
        const unsigned bit = order[columns[i]];
        result.bits[bit / 64] |= std::uint64_t{1} << (bit % 64);
        ++result.sketch[columns[i] % bins];
    }
    return result;
}

unsigned overlap_bound(const Fingerprint& left, const Fingerprint& right) {
#if defined(__aarch64__)
    auto counts = vdupq_n_u8(0);
    for (unsigned i = 0; i < bins; i += 16)
        counts = vaddq_u8(counts, vminq_u8(vld1q_u8(left.sketch.data() + i), vld1q_u8(right.sketch.data() + i)));
    // Each lane adds four counts of at most 32.
    static_assert(bin_width * bins / 16 <= 255);
    return vaddlvq_u8(counts);
#else
    unsigned bound = 0;
    for (unsigned i = 0; i < bins; ++i) bound += std::min(left.sketch[i], right.sketch[i]);
    return bound;
#endif
}

unsigned overlap_count(const Fingerprint& left, const Fingerprint& right) {
#if defined(__aarch64__)
    const auto* a = reinterpret_cast<const std::uint8_t*>(left.bits.data());
    const auto* b = reinterpret_cast<const std::uint8_t*>(right.bits.data());
    auto counts = vdupq_n_u8(0);
    for (unsigned i = 0; i < sizeof(left.bits); i += 16)
        counts = vaddq_u8(counts, vcntq_u8(vandq_u8(vld1q_u8(a + i), vld1q_u8(b + i))));
    return vaddlvq_u8(counts);
#else
    unsigned count = 0;
    for (unsigned i = 0; i < words; ++i) count += std::popcount(left.bits[i] & right.bits[i]);
    return count;
#endif
}

constexpr unsigned min_prefix_rows = 512;
constexpr unsigned max_prefix_rows = 16384;
struct Index {
    Order order{};
    std::vector<Fingerprint> refs;
};

// A qualifying pair overlaps in at least ceil(k*size/256) bits of either
// fingerprint. Its first jointly present bit must be in both prefixes since
// any later first match leaves too few remaining slots. Bit order is shared.
template <typename Apply>
void visit_prefix(const Fingerprint& fp, unsigned cutoff, const Apply& apply) {
    if (!fp.size) return;
    unsigned remaining = fp.size + 1 - (cutoff * fp.size + cutoff_scale - 1) / cutoff_scale;
    for (unsigned i = 0; i < words; ++i) {
        auto mask = fp.bits[i];
        while (mask) {
            apply(i * 64 + std::countr_zero(mask));
            if (!--remaining) return;
            mask &= mask - 1;
        }
    }
}

std::vector<std::uint64_t> postings(const Index& index, unsigned stride, unsigned cutoff) {
    std::vector<std::uint64_t> result(features * stride);
    for (unsigned r = 0; r < index.refs.size(); ++r) {
        visit_prefix(index.refs[r], cutoff, [&](unsigned bit) {
            result[bit * stride + r / 64] |= std::uint64_t{1} << (r % 64);
        });
    }
    return result;
}

template <bool prefix>
void score(const Index& index, const std::int32_t* offsets, const std::int32_t* columns,
           unsigned rows, unsigned cutoff, double* scores, const std::uint64_t* masks = nullptr) noexcept;


} // namespace

extern "C" std::uint32_t fixed_dock_tanimoto_abi() noexcept { return 1; }

extern "C" Index* fixed_dock_tanimoto_prepare(const std::int32_t* offsets, const std::int32_t* columns,
                                              unsigned rows) noexcept {
    try {
        Index values;
        values.refs.reserve(rows);
        std::iota(values.order.begin(), values.order.end(), 0);
        if (rows >= min_prefix_rows && rows <= max_prefix_rows) {
            std::array<unsigned, features> frequency{};
            for (int i = offsets[0]; i < offsets[rows]; ++i) ++frequency[columns[i]];
            const auto key = [&](unsigned b) { return std::pair(frequency[b], b); };
            Order bits = values.order;
            std::sort(bits.begin(), bits.end(), [&](auto a, auto b) { return key(a) < key(b); });
            for (unsigned i = 0; i < features; ++i) values.order[bits[i]] = i;
        }
        for (unsigned i = 0; i < rows; ++i)
            values.refs.push_back(fingerprint(columns + offsets[i], offsets[i + 1] - offsets[i], values.order));
        return new Index(std::move(values));
    } catch (...) {
        return nullptr;
    }
}

extern "C" void fixed_dock_tanimoto_release(Index* index) noexcept { delete index; }

namespace {
template <bool prefix>
void score(const Index& index, const std::int32_t* offsets, const std::int32_t* columns,
           unsigned rows, unsigned cutoff, double* scores, const std::uint64_t* masks) noexcept {
    const bool sketch = index.refs.size() >= 256 && cutoff >= 112;
    const unsigned stride = (index.refs.size() + 63) / 64;
    for (unsigned i = 0; i < rows; ++i) {
        const auto query = fingerprint(columns + offsets[i], offsets[i + 1] - offsets[i], index.order);
        unsigned best_overlap = 0;
        unsigned best_union = 1;
        auto consider = [&](const Fingerprint& ref) {
            const unsigned small = std::min(query.size, ref.size);
            const unsigned large = std::max(query.size, ref.size);
            if (cutoff_scale * small < cutoff * large || best_union * small <= best_overlap * large)
                return;
            const unsigned total = query.size + ref.size;
            if (sketch) {
                const unsigned bound = overlap_bound(query, ref);
                const unsigned lower_union = total - bound;
                if (cutoff_scale * bound < cutoff * lower_union ||
                    best_union * bound <= best_overlap * lower_union)
                    return;
            }
            const unsigned overlap = overlap_count(query, ref);
            const unsigned joined = total - overlap;
            if (overlap * best_union > best_overlap * joined) {
                best_overlap = overlap;
                best_union = joined;
            }
        };
        if constexpr (prefix) {
            std::array<std::uint64_t, max_prefix_rows / 64> hits;
            std::fill_n(hits.begin(), stride, 0);
            visit_prefix(query, cutoff, [&](unsigned bit) {
                const auto* row = masks + bit * stride;
                for (unsigned j = 0; j < stride; ++j) hits[j] |= row[j];
            });
            for (unsigned j = 0; j < stride; ++j) {
                auto mask = hits[j];
                while (mask) {
                    consider(index.refs[64 * j + std::countr_zero(mask)]);
                    mask &= mask - 1;
                }
            }
        } else {
            for (const auto& ref : index.refs) consider(ref);
        }
        scores[i] = double(best_overlap) / best_union;
    }
}

} // namespace

extern "C" void fixed_dock_tanimoto_score(const Index* index, const std::int32_t* offsets,
                                          const std::int32_t* columns, unsigned rows, unsigned cutoff,
                                          double* scores) noexcept {
    if (index->refs.size() >= min_prefix_rows && index->refs.size() <= max_prefix_rows &&
        cutoff >= 96 && cutoff <= cutoff_scale) {
        try {
            const auto masks = postings(*index, (index->refs.size() + 63) / 64, cutoff);
            score<true>(*index, offsets, columns, rows, cutoff, scores, masks.data());
            return;
        } catch (...) {
            // A failed scratch allocation must not affect the ranking.
        }
    }
    score<false>(*index, offsets, columns, rows, cutoff, scores);
}
