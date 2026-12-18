#include "dock.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 10 && argc != 11) {
            throw std::runtime_error("expected receptor, chain, ligand, center, size, and optional weights file");
        }
        const auto receptor = dock::read_receptor(argv[1], argv[2]);
        const auto ligand = dock::read_ligand(argv[3]);
        const dock::Box box{{std::stof(argv[4]), std::stof(argv[5]), std::stof(argv[6])},
                            {std::stof(argv[7]), std::stof(argv[8]), std::stof(argv[9])}};
        for (const float v : {box.center.x, box.center.y, box.center.z, box.size.x, box.size.y, box.size.z}) {
            if (!std::isfinite(v) || std::abs(v) > 10000) throw std::runtime_error("invalid box coordinate");
        }
        if (std::min({box.size.x, box.size.y, box.size.z}) <= 0) {
            throw std::runtime_error("box dimensions must be positive");
        }
        dock::Grid legacy(receptor, std::span(&ligand, 1), box, 0.375f, 4);
        std::optional<dock::Grid> weighted;
        if (argc == 11) {
            weighted.emplace(receptor, box, 0.375f, std::filesystem::path{}, dock::read_score_weights(argv[10]));
            weighted->prepare(std::span(&ligand, 1), 4);
        }
        unsigned count{};
        if (!(std::cin >> count) || count == 0 || count > 10000) {
            throw std::runtime_error("expected between 1 and 10,000 poses on standard input");
        }
        const auto heavy = ligand.heavy_atoms.size();
        std::vector<dock::Vec> coordinates(static_cast<std::size_t>(count) * heavy);
        for (auto& p : coordinates) {
            if (!(std::cin >> p.x >> p.y >> p.z) || !std::isfinite(p.x)
                || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                throw std::runtime_error("expected finite coordinates for every heavy atom");
            }
        }
        const auto terms = legacy.pose_terms(ligand, coordinates);
        std::cout << "legacy\tin_box";
        for (const auto name : dock::score_term_names) std::cout << '\t' << name;
        if (weighted) std::cout << "\tweighted";
        std::cout << '\n' << std::setprecision(9);
        for (unsigned i = 0; i < count; ++i) {
            float base = 0, score = 0;
            bool in_box = true;
            for (std::size_t j = 0; j < heavy; ++j) {
                const auto p = coordinates[i * heavy + j];
                const auto type = ligand.atoms[ligand.heavy_atoms[j]].type;
                base += legacy.sample(type, p).score;
                if (weighted) score += weighted->sample(type, p).score;
                in_box = in_box && legacy.contains(p);
            }
            std::cout << base << '\t' << in_box;
            for (const auto value : terms[i]) std::cout << '\t' << value;
            if (weighted) std::cout << '\t' << score;
            std::cout << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "fixed-dock-pose-terms: " << error.what() << '\n';
        return 1;
    }
}
