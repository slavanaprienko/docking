#pragma once

#include "dock.hpp"

#include <cstring>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>

namespace dock::grid_cache {

// The filename hash is an index only. Verify the complete key after opening.
// The payload checksum detects damage to local cache files.
class Checksum {
public:
    void add(std::span<const std::byte> bytes) {
        while (bytes.size() >= sizeof(std::uint64_t)) {
            std::uint64_t word;
            std::memcpy(&word, bytes.data(), sizeof(word));
            value_ = (value_ ^ word) * prime;
            bytes = bytes.subspan(sizeof(word));
        }
        for (const auto byte : bytes) value_ = (value_ ^ std::to_integer<unsigned>(byte)) * prime;
    }

    std::uint64_t value() const { return value_; }

private:
    static constexpr std::uint64_t prime = 1099511628211ULL;
    std::uint64_t value_ = 14695981039346656037ULL;
};

template<class T>
void append(std::vector<std::byte>& key, const T& value) {
    const auto bytes = std::as_bytes(std::span(&value, 1));
    key.insert(key.end(), bytes.begin(), bytes.end());
}

inline void append(std::vector<std::byte>& key, Vec value) {
    append(key, value.x);
    append(key, value.y);
    append(key, value.z);
}

inline std::filesystem::path filename(const std::filesystem::path& directory,
                                     std::span<const std::byte> key) {
    Checksum id;
    id.add(key);
    std::ostringstream name;
    name << "grid-" << std::hex << id.value() << ".fdg";
    return directory / name.str();
}

struct Map {
    std::vector<float> values;
    std::vector<Vec> anchors;
};

using AnchorCoordinates = std::array<float, 48 * 3>;

inline std::optional<Map> load(const std::filesystem::path& path, std::span<const std::byte> key,
                               std::size_t volume) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path, error))) return {};
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto expected = key.size() + volume * sizeof(float) + sizeof(std::uint32_t)
                        + sizeof(AnchorCoordinates) + sizeof(std::uint64_t);
    if (!input || input.tellg() != static_cast<std::streamoff>(expected)) return {};
    input.seekg(0);
    std::vector<std::byte> found(key.size());
    input.read(reinterpret_cast<char*>(found.data()), static_cast<std::streamsize>(found.size()));
    if (!input || !std::ranges::equal(found, key)) return {};

    Checksum checksum;
    const auto read = [&](auto values) {
        const auto bytes = std::as_writable_bytes(values);
        input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!input) return false;
        checksum.add(bytes);
        return true;
    };
    Map result;
    std::uint32_t count{};
    AnchorCoordinates coordinates{};
    result.values.resize(volume);
    if (!read(std::span(&count, 1)) || count > coordinates.size() / 3 ||
        !read(std::span(coordinates)) || !read(std::span(result.values))) return {};
    for (unsigned i = 0; i < count; ++i) {
        result.anchors.push_back({coordinates[3*i], coordinates[3*i + 1], coordinates[3*i + 2]});
    }
    std::uint64_t stored{};
    input.read(reinterpret_cast<char*>(&stored), sizeof(stored));
    if (!input || checksum.value() != stored) return {};
    return result;
}

inline bool save(const std::filesystem::path& path, std::span<const std::byte> key,
                 std::span<const float> values, std::span<const Vec> anchors) {
    namespace fs = std::filesystem;
    std::random_device random;
    const auto temporary = path.parent_path() / (".writing-" + std::to_string(random()) + '-' +
                                                 std::to_string(random()));
    std::error_code error;
    if (!fs::create_directory(temporary, error)) return false;
    const auto file = temporary / "map";
    std::ofstream output(file, std::ios::binary);
    output.write(reinterpret_cast<const char*>(key.data()), static_cast<std::streamsize>(key.size()));
    Checksum checksum;
    const auto write = [&](auto data) {
        const auto bytes = std::as_bytes(data);
        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        checksum.add(bytes);
    };
    const auto count = static_cast<std::uint32_t>(anchors.size());
    AnchorCoordinates coordinates{};
    for (unsigned i = 0; i < count; ++i) {
        coordinates[3*i] = anchors[i].x;
        coordinates[3*i + 1] = anchors[i].y;
        coordinates[3*i + 2] = anchors[i].z;
    }
    write(std::span(&count, 1));
    write(std::span(coordinates));
    write(values);
    const auto sum = checksum.value();
    output.write(reinterpret_cast<const char*>(&sum), sizeof(sum));
    output.close();

    // Build privately, then publish one complete file even with concurrent cold starts.
    if (output) fs::rename(file, path, error);
    const bool published = output && !error;
    fs::remove(file, error);
    fs::remove(temporary, error);
    return published;
}

} // namespace dock::grid_cache
