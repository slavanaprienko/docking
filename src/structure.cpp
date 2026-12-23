#include "archive_worker.hpp"
#include "chemistry.hpp"

#include <gemmi/cif.hpp>
#include <gemmi/numb.hpp>

#include <cctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace dock {
namespace {

std::string upper(std::string text) {
    for (auto& c : text) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return text;
}

Vec position(const gemmi::cif::Table::Row& row, int column) {
    const Vec p{static_cast<float>(gemmi::cif::as_number(row[column])),
                static_cast<float>(gemmi::cif::as_number(row[column + 1])),
                static_cast<float>(gemmi::cif::as_number(row[column + 2]))};
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        throw std::runtime_error("missing or invalid coordinates");
    }
    return p;
}

// Only use author identifiers when a site has no label sequence number.
// An annotation must still identify the residue by its actual label number.
using Residue = std::tuple<std::string, std::string, std::string, std::string, std::string>;

enum class HistidineState { delta, epsilon, protonated };

struct HistidineSite {
    HistidineState state;
    std::array<std::optional<unsigned>, 5> atoms{};
};

constexpr std::array<std::string_view, 5> histidine_ring{"CG", "ND1", "CD2", "CE1", "NE2"};

std::map<Residue, HistidineSite> histidine_overrides(gemmi::cif::Block& block,
                                                     const std::string& model, const std::string& chain) {
    auto category = block.find_mmcif_category("_docking_histidine.");
    if (!category.ok()) return {};
    auto rows = block.find("_docking_histidine.", {
        "model", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "state"
    });
    const auto* schema = block.find_value("_docking_prep.schema");
    if (!rows.ok() || !rows.length() || !schema || gemmi::cif::as_string(*schema) != "histidine-v1")
        throw std::runtime_error("invalid Docking histidine annotations");
    const auto* pH_value = block.find_value("_docking_prep.pH");
    const auto pH = pH_value ? gemmi::cif::as_number(*pH_value) : std::numeric_limits<double>::quiet_NaN();
    if (!(pH >= 0 && pH <= 14)) throw std::runtime_error("invalid annotated receptor pH");

    std::map<Residue, HistidineSite> overrides;
    std::set<std::pair<std::string, Residue>> keys;
    for (const auto& row : rows) {
        const auto row_model = row.str(0);
        Residue key{row.str(1), row.str(2), row.str(3), "", ""};
        if (row_model.empty() || row.str(1).empty() || row.str(2).empty() || !keys.emplace(row_model, key).second)
            throw std::runtime_error("missing or repeated annotated histidine identity");
        const auto code = row.str(4);
        HistidineState state;
        if (code == "HID") state = HistidineState::delta;
        else if (code == "HIE") state = HistidineState::epsilon;
        else if (code == "HIP") state = HistidineState::protonated;
        else throw std::runtime_error("unknown histidine annotation " + code);
        if (row_model == model && (chain.empty() || row.str(1) == chain)) overrides.emplace(std::move(key), HistidineSite{state});
    }
    return overrides;
}

void assign_histidine(HistidineSite& site, std::vector<Atom>& receptor) {
    if (std::ranges::any_of(site.atoms, [](const auto& index) { return !index; }))
        throw std::runtime_error("annotated histidine lacks a complete selected ring");
    const auto unit = [](Vec difference) {
        const float norm = length(difference);
        if (!(norm >= 0.90f && norm <= 1.80f)) throw std::runtime_error("annotated histidine has invalid ring bonds");
        return difference * (1 / norm);
    };
    const auto set = [&](unsigned atom_index, unsigned neighbor0, unsigned neighbor1, HistidineState neutral_donor) {
        auto& atom = receptor[*site.atoms[atom_index]];
        const Vec direction = unit(atom.position - receptor[*site.atoms[neighbor0]].position)
                            + unit(atom.position - receptor[*site.atoms[neighbor1]].position);
        const auto norm = length(direction);
        if (!(norm > 0.1f)) throw std::runtime_error("annotated histidine has invalid directional geometry");
        atom.type = site.state == HistidineState::protonated ? Type::histidinium_nitrogen
                  : site.state == neutral_donor ? Type::nitrogen_donor : Type::nitrogen_acceptor;
        atom.polar_axis = direction * (1 / norm);
    };
    set(1, 0, 3, HistidineState::delta);
    set(4, 2, 3, HistidineState::epsilon);
}

} // namespace

std::vector<Atom> read_receptor(const std::filesystem::path& path, const std::string& chain) {
    auto document = gemmi::cif::read_file(path.string());
    auto& block = document.sole_block();
    std::unordered_set<std::string> protein_entities;
    auto polymers = block.find("_entity_poly.", {"entity_id", "type"});
    for (const auto& row : polymers) {
        if (row.str(1).starts_with("polypeptide(")) protein_entities.insert(row.str(0));
    }
    auto rows = block.find("_atom_site.", {
        "group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id",
        "?label_entity_id", "?label_seq_id", "?label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z",
        "?occupancy", "?pdbx_PDB_model_num", "?auth_asym_id", "?pdbx_PDB_ins_code", "?auth_seq_id"
    });
    if (rows.length() == 0) throw std::runtime_error(path.string() + " has no mmCIF atom sites");

    const auto protein_site = [&](const auto& row) {
        return (row.has2(5) && protein_entities.contains(row.str(5)))
            || (polymers.length() == 0 && row.str(0) == "ATOM");
    };
    const auto author_chain = [](const auto& row) { return row.has2(13) ? row.str(13) : row.str(4); };
    const auto model_id = [](const auto& row) { return row.has2(12) ? row.str(12) : "1"; };
    std::unordered_set<std::string> author_chains;
    if (!chain.empty()) {
        for (const auto& row : rows) {
            if (row.str(4) == chain && protein_site(row)) {
                author_chains.insert(author_chain(row));
            }
        }
    }
    struct Site {
        ChemicalAtom atom;
        Residue residue;
        std::string alternate;
    };
    std::vector<Site> sites;
    std::map<Residue, std::map<std::string, float>> occupancies;
    const std::string model = model_id(rows[0]);
    auto overrides = histidine_overrides(block, model, chain);
    for (const auto& row : rows) {
        if (model_id(row) != model) continue;
        const auto element = upper(row.str(1));
        const auto asym = row.str(4);
        const bool protein = protein_site(row);
        const bool metal = metal_element(element) && row.str(0) == "HETATM";
        if (!(protein && (chain.empty() || asym == chain))
            && !(metal && (chain.empty() || author_chains.contains(author_chain(row))))) continue;
        const auto alternate = row.has2(7) ? row.str(7) : "";
        const auto occupancy = row.has2(11) ? static_cast<float>(gemmi::cif::as_number(row[11], 1)) : 1.f;
        if (occupancy <= 0) continue;
        const auto label = row.has2(6) ? row.str(6) : "";
        const auto author_id = label.empty() && row.has2(15) ? row.str(15) : "";
        if (protein && label.empty() && author_id.empty())
            throw std::runtime_error("protein atom has neither label_seq_id nor auth_seq_id");
        Residue residue{asym, label, row.has2(14) ? row.str(14) : "",
                        label.empty() ? author_chain(row) : "", author_id};
        if (!alternate.empty()) occupancies[residue][alternate] += occupancy;
        sites.push_back({{position(row, 8), row.str(2), element, row.str(3)},
                         std::move(residue), alternate});
    }
    std::map<Residue, std::string> selected;
    for (const auto& [residue, alternates] : occupancies) {
        selected[residue] = std::ranges::max_element(alternates, {}, [](const auto& alt) {
            return alt.second;
        })->first;
    }
    std::vector<ChemicalAtom> atoms;
    std::set<std::pair<Residue, std::string>> seen;
    bool has_protein = false;
    unsigned heavy_index = 0;
    for (auto& site : sites) {
        if (!site.alternate.empty() && selected.at(site.residue) != site.alternate) continue;
        if (!seen.emplace(site.residue, site.atom.name).second) continue;
        has_protein |= !metal_element(site.atom.element);
        if (!overrides.empty() && site.atom.element != "H" && site.atom.element != "D") {
            if (const auto match = overrides.find(site.residue); match != overrides.end()) {
                const auto position = std::ranges::find(histidine_ring, site.atom.name);
                if (position != histidine_ring.end()) {
                    const unsigned i = static_cast<unsigned>(position - histidine_ring.begin());
                    const auto& code = site.atom.residue;
                    if ((code != "HIS" && code != "HID" && code != "HIE" && code != "HIP"
                         && code != "HSD" && code != "HSE" && code != "HSP")
                        || site.atom.element != (i == 1 || i == 4 ? "N" : "C"))
                        throw std::runtime_error("histidine annotation matches an invalid atom identity");
                    match->second.atoms[i] = heavy_index;
                }
            }
            ++heavy_index;
        }
        atoms.push_back(std::move(site.atom));
    }
    if (!has_protein) throw std::runtime_error(path.string() + " has no protein atoms for the selection");
    auto receptor = prepare_receptor(atoms);
    for (auto& [_, site] : overrides) assign_histidine(site, receptor);
    return receptor;
}

namespace {

Ligand ligand_from_block(gemmi::cif::Block& block, const std::string& source,
                         LigandProtonation protonation, std::size_t maximum_atoms = SIZE_MAX) {
    const auto tag = block.find_values("_docking_ligand.protonation");
    if (tag.length() && (tag.length() != 1 || tag.str(0) != "supplied")) {
        throw std::runtime_error(source + " has invalid _docking_ligand.protonation");
    }
    if (protonation == LigandProtonation::from_file) {
        protonation = tag.length() ? LigandProtonation::supplied : LigandProtonation::infer;
    }
    auto atom_rows = block.find("_chem_comp_atom.", {
        "atom_id", "type_symbol", "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal",
        "pdbx_model_Cartn_z_ideal", "?charge", "?pdbx_aromatic_flag"
    });
    if (atom_rows.length() == 0) {
        throw std::runtime_error(source + " requires CCD atom records with ideal coordinates");
    }
    if (atom_rows.length() > maximum_atoms) {
        throw std::runtime_error("worker ligand exceeds 512 CCD atoms");
    }
    std::unordered_map<std::string, unsigned> by_name;
    std::vector<ChemicalAtom> atoms;
    for (const auto& row : atom_rows) {
        const auto name = row.str(0);
        if (!by_name.emplace(name, static_cast<unsigned>(atoms.size())).second) {
            throw std::runtime_error(source + " has duplicate CCD atom " + name);
        }
        if (protonation == LigandProtonation::supplied && !row.has2(5)) {
            throw std::runtime_error(source + " needs an explicit formal charge for atom " + name);
        }
        const auto charge = row.has2(5) ? gemmi::cif::as_int(row[5]) : 0;
        atoms.push_back({position(row, 2), name, upper(row.str(1)), block.name,
                         charge, row.has2(6) && row.str(6) == "Y"});
    }
    auto bond_rows = block.find("_chem_comp_bond.",
        {"atom_id_1", "atom_id_2", "value_order", "?pdbx_aromatic_flag"});
    if (bond_rows.length() == 0 && atoms.size() > 1) {
        throw std::runtime_error(source + " has no CCD bonds");
    }
    std::vector<Bond> bonds;
    std::set<std::pair<unsigned, unsigned>> bond_endpoints;
    for (const auto& row : bond_rows) {
        const auto a = by_name.find(row.str(0)), b = by_name.find(row.str(1));
        if (a == by_name.end() || b == by_name.end() || a == b) {
            throw std::runtime_error(source + " has an invalid CCD bond");
        }
        if (!bond_endpoints.emplace(std::min(a->second, b->second),
                                    std::max(a->second, b->second)).second) {
            throw std::runtime_error(source + " has a duplicate CCD bond");
        }
        const auto order = upper(row.str(2));
        const bool aromatic = (row.has2(3) && row.str(3) == "Y") || order == "AROM";
        unsigned value = 1;
        if (order == "DOUB") value = 2;
        else if (order == "TRIP") value = 3;
        else if (order != "SING" && !aromatic) {
            throw std::runtime_error(source + " has unsupported bond order " + order);
        }
        bonds.push_back({a->second, b->second, value, aromatic});
    }
    if (protonation == LigandProtonation::supplied) {
        // The supplied-state donor rules inspect explicit bonds only. Catch
        // truncated CCD files before a missing donor becomes an acceptor.
        std::vector<int> valence(atoms.size());
        std::vector<bool> aromatic(atoms.size());
        for (const auto& bond : bonds) {
            valence[bond.a] += bond.order;
            valence[bond.b] += bond.order;
            if (bond.aromatic) aromatic[bond.a] = aromatic[bond.b] = true;
        }
        for (std::size_t i = 0; i < atoms.size(); ++i) {
            const auto& atom = atoms[i];
            if (atom.aromatic || aromatic[i]) continue;
            int minimum = 0;
            if (atom.element == "N") minimum = 3;
            if (atom.element == "O" || atom.element == "S" || atom.element == "SE") minimum = 2;
            if (minimum && atom.charge >= -1 && atom.charge <= 1 && valence[i] < minimum + atom.charge) {
                throw std::runtime_error(source + " needs explicit bonded hydrogens for supplied atom " + atom.name);
            }
        }
    }
    auto ligand = prepare_ligand(block.name, atoms, bonds, protonation);
    auto geometry = block.find("_docking_conformer.", {"id", "atom_id", "x", "y", "z"});
    if (geometry.length()) {
        if (geometry.length() > 8 * atoms.size())
            throw std::runtime_error(source + " has too many alternate conformer coordinates");
        std::map<unsigned, std::vector<Vec>> frames;
        std::map<unsigned, std::vector<bool>> seen;
        for (const auto& row : geometry) {
            const int frame = gemmi::cif::as_int(row[0]);
            const auto atom = by_name.find(row.str(1));
            if (frame < 1 || frame > 8 || atom == by_name.end())
                throw std::runtime_error(source + " has an invalid alternate conformer record");
            const auto index = atom->second;
            auto& points = frames[frame];
            auto& found = seen[frame];
            if (points.empty()) {
                points.resize(atoms.size());
                found.resize(atoms.size());
            }
            if (found[index]) throw std::runtime_error(source + " has repeated alternate conformer atom");
            points[index] = position(row, 2);
            found[index] = true;
        }
        for (const auto& [frame, points] : frames) {
            if (std::ranges::find(seen.at(frame), false) != seen.at(frame).end())
                throw std::runtime_error(source + " has an incomplete alternate conformer");
            for (const auto& bond : bonds) {
                const auto length = dock::length(points[bond.a] - points[bond.b]);
                if (length < 0.5f || length > 3.f)
                    throw std::runtime_error(source + " has invalid alternate conformer bond length");
            }
            ligand.alternate_geometries.push_back(points);
        }
    }
    return ligand;
}

} // namespace

Ligand read_ligand(const std::filesystem::path& path, LigandProtonation protonation) {
    auto document = gemmi::cif::read_file(path.string());
    return ligand_from_block(document.sole_block(), document.source, protonation);
}

Ligand read_archive_worker_ligand(const std::filesystem::path& path) {
    constexpr std::size_t maximum_atoms = 512;
    auto document = gemmi::cif::read_file(path.string());
    return ligand_from_block(document.sole_block(), document.source, LigandProtonation::from_file, maximum_atoms);
}

void read_ligand_batches(std::istream& input, const std::string& source, std::size_t batch_size,
                         const std::function<void(std::span<const Ligand>)>& consume,
                         LigandProtonation protonation) {
    gemmi::cif::pegtl::istream_input<> parser(input, 256 * 1024, source);
    std::vector<Ligand> batch;
    batch.reserve(batch_size);
    std::size_t index = 0;
    while (!parser.empty()) {
        gemmi::cif::Document document;
        document.source = source + " block " + std::to_string(++index);
        const auto offset = parser.byte();
        if (gemmi::cif::parse_one_block(document, parser) == offset || document.blocks.empty()) {
            throw std::runtime_error(document.source + " expected a CCD data block");
        }
        gemmi::cif::check_for_missing_values(document);
        gemmi::cif::check_for_duplicates(document);
        batch.push_back(ligand_from_block(document.sole_block(), document.source, protonation));
        parser.discard();
        if (batch.size() == batch_size) {
            consume(batch);
            batch.clear();
        }
    }
    if (input.bad() || (input.fail() && !input.eof())) {
        throw std::runtime_error("cannot read " + source);
    }
    if (index == 0) throw std::runtime_error(source + " contains no ligand data blocks");
    if (!batch.empty()) consume(batch);
}

void write_poses(const std::filesystem::path& path, const Ligand& ligand,
                 std::span<const Result> results, std::span<const float> packing_scores) {
    const bool archive = !packing_scores.empty();
    if (archive && (packing_scores.size() != results.size() ||
                    !std::ranges::all_of(packing_scores, [](float s) { return std::isfinite(s); }))) {
        throw std::runtime_error("invalid candidate packing scores");
    }
    std::ofstream output(path);
    if (!output) throw std::runtime_error("cannot write " + path.string());
    output.imbue(std::locale::classic());
    output << "data_docking\n#\nloop_\n_docking_pose.model_id\n_docking_pose.score\n";
    if (archive) output << "_docking_pose.packing_score\n";
    output << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (unsigned model = 0; model < results.size(); ++model) {
        output << model + 1 << ' ' << results[model].score;
        if (archive) output << ' ' << packing_scores[model];
        output << '\n';
    }
    output << "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
              "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
              "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
              "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
              "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
              "_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
              "_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n";
    // Archive coordinates must round-trip through mmCIF to the native floats.
    if (!archive) output << std::fixed << std::setprecision(4);
    const auto component = gemmi::cif::quote(ligand.id);
    unsigned serial = 0;
    for (unsigned model = 0; model < results.size(); ++model) {
        for (unsigned i = 0; i < ligand.atoms.size(); ++i) {
            const auto point = results[model].coordinates[i];
            const auto name = gemmi::cif::quote(ligand.names[i]);
            output << "HETATM " << ++serial << ' ' << ligand.elements[i] << ' ' << name
                   << " . " << component << " A 1 . ? " << point.x << ' ' << point.y << ' '
                   << point.z << " 1.0 0.0 1 " << component << " A " << name << ' ' << model + 1 << '\n';
        }
    }
    output << "#\n";
    output.close();
    if (!output) throw std::runtime_error("failed writing " + path.string());
}

} // namespace dock
