#include "../src/dock.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 10) {
            throw std::runtime_error("expected receptor, chain, ligand, three center and three size coordinates");
        }
        const auto receptor = dock::read_receptor(argv[1], argv[2]);
        const auto ligand = dock::read_ligand(argv[3]);
        const dock::Box box{{std::stof(argv[4]), std::stof(argv[5]), std::stof(argv[6])},
                            {std::stof(argv[7]), std::stof(argv[8]), std::stof(argv[9])}};
        const dock::Grid grid(receptor, std::span(&ligand, 1), box, 0.375f, 4);
        std::vector<dock::Vec> coordinates(ligand.atoms.size());
        unsigned poses{};
        if (!(std::cin >> poses)) throw std::runtime_error("missing pose count");
        std::cout << std::setprecision(9);
        for (unsigned pose = 0; pose < poses; ++pose) {
            float receptor_energy = 0;
            bool in_box = true;
            for (const auto index : ligand.heavy_atoms) {
                auto& position = coordinates[index];
                if (!(std::cin >> position.x >> position.y >> position.z)) {
                    throw std::runtime_error("incomplete pose coordinates");
                }
                receptor_energy += grid.sample(ligand.atoms[index].type, position).score;
                in_box = in_box && grid.contains(position, 0.1f);
            }
            float clash_energy = 0;
            for (const auto& pair : ligand.clash_pairs) {
                const auto d = coordinates[pair.first] - coordinates[pair.second];
                const auto squared = dock::dot(d, d);
                if (squared >= 0.82f * 0.82f * pair.cutoff_squared) continue;
                const auto overlap = 0.82f * pair.radius_sum - std::sqrt(squared + 1e-8f);
                clash_energy += 5 * overlap * overlap;
            }
            // The search uses 0.1 * (1 - cos(phase)) for each torsion.
            const auto angular_bound = 0.2f * ligand.torsions.size();
            std::cout << receptor_energy << ' ' << clash_energy << ' ' << angular_bound << ' '
                      << in_box << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
