#!/usr/bin/env python3
"""Register and run a bounded PoseBusters v2 human/bovine redocking panel."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

import gemmi
from rdkit import Chem
from rdkit.Chem import Lipinski

from astex import case_ids as astex_ids, choose_case, save
from run import (
    ATOM_FIELDS, CASES, HERE, PROJECT, alternate_sites, executable_info,
    measure_case, read_ccd, rows, summarize,
)


DATA = HERE / "posebusters-v2-subpanel"
MANIFEST = HERE / "datasets" / "posebusters-v2-subpanel.json"
IDS = HERE / "datasets" / "posebusters-v2-ids.txt"
CACHE = PROJECT / "build-benchmark" / "posebusters-v2-candidates"
ALLOWED_TAXA = {"9606": "human", "9913": "bovine"}
SALT = "fixed-dock-posebusters-v2-human-bovine-1"
BINS = ((14, 21), (22, 28), (29, 36))
N_PER_BIN = 5
DATASET_SOURCE = "https://doi.org/10.1039/D3SC04185A"
ARCHIVE_SOURCE = "https://zenodo.org/records/8278563"


def read_block(path):
    return gemmi.cif.read_file(str(path)).sole_block()


def accessions(block):
    proteins = defaultdict(set)
    for entity, database, accession in rows(
        block, "_struct_ref.", ("entity_id", "db_name", "pdbx_db_accession")
    ):
        if database == "UNP" and accession:
            proteins[entity].add(accession.split("-", 1)[0])
    return proteins


def taxa(block):
    result = defaultdict(set)
    for prefix, field in (
        ("_entity_src_gen.", "pdbx_gene_src_ncbi_taxonomy_id"),
        ("_entity_src_nat.", "pdbx_ncbi_taxonomy_id"),
        ("_pdbx_entity_src_syn.", "ncbi_taxonomy_id"),
    ):
        for entity, taxon in rows(block, prefix, ("entity_id", field)):
            if taxon:
                result[entity].add(taxon)
    return result


def get_assets(pair):
    entry, ligand = pair
    for category, identifier, url in (
        ("structures", entry, f"https://files.rcsb.org/download/{entry}.cif"),
        ("components", ligand, f"https://files.rcsb.org/ligands/download/{ligand}.cif"),
    ):
        destination = CACHE / category / f"{identifier}.cif"
        if destination.is_file():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        # A thread-specific temporary path allows entries with a shared CCD ID.
        partial = destination.with_suffix(f".{entry}.partial")
        response = subprocess.run(["curl", "-fsSL", "--retry", "1", "--max-time", "15",
                                   url, "-o", str(partial)], capture_output=True, text=True)
        if response.returncode:
            return False
        with partial.open("rb") as file:
            if file.read(5) != b"data_":
                return False
        partial.replace(destination)
    return True


def candidate(entry, component, excluded_accessions, excluded_ligand_keys):
    structure = read_block(CACHE / "structures" / f"{entry}.cif")
    proteins = accessions(structure)
    sources = taxa(structure)
    if not any(sources[entity] <= ALLOWED_TAXA.keys() and sources[entity] for entity in proteins):
        return None
    ligand, _ = read_ccd(CACHE / "components" / f"{component}.cif")
    heavy = ligand.GetNumHeavyAtoms()
    ligand_bin = next((i for i, (lo, hi) in enumerate(BINS) if lo <= heavy <= hi), None)
    rotors = Lipinski.NumRotatableBonds(Chem.RemoveHs(ligand))
    key = Chem.MolToInchiKey(Chem.RemoveHs(ligand)).split("-", 1)[0]
    if ligand_bin is None or rotors > 7 or not key or key in excluded_ligand_keys:
        return None
    case = choose_case(entry, component, CACHE)
    sites = list(rows(structure, "_atom_site.", ATOM_FIELDS))
    model = sites[0][12]
    reference = list(alternate_sites([
        site for site in sites if site[12] == model and site[3] == component
        and site[4] == case.ligand_chain and site[1] not in ("H", "D")
        and (site[14], site[15]) == (case.ligand_sequence, case.ligand_insertion)
    ]))
    positions = [tuple(map(float, site[8:11])) for site in reference]
    box_center = tuple(statistics.mean(axis) for axis in zip(*positions))
    if any(abs(point[axis] - box_center[axis]) > 8 for point in positions for axis in range(3)):
        return None
    polymer = {entity for entity, type_ in rows(structure, "_entity_poly.", ("entity_id", "type"))
               if type_.startswith("polypeptide(")}
    chain_distance, chain_entities, chain_sizes = {}, {}, defaultdict(int)
    for site in sites:
        if site[12] != model or site[5] not in polymer or site[1] in ("H", "D"):
            continue
        if site[11] and float(site[11]) <= 0:
            continue
        point = tuple(map(float, site[8:11]))
        chain = site[4]
        chain_entities[chain] = site[5]
        chain_sizes[chain] += 1
        if all(abs(point[axis] - box_center[axis]) < 15 for axis in range(3)):
            dist = min(math.dist(point, other) for other in positions)
            chain_distance[chain] = min(dist, chain_distance.get(chain, math.inf))
    contacts = sorted((d, chain) for chain, d in chain_distance.items())
    if not contacts or contacts[0][0] > 4.0 or (len(contacts) > 1 and contacts[1][0] < 4.5):
        return None
    receptor = contacts[0][1]
    entity = chain_entities[receptor]
    if not proteins[entity] or proteins[entity] & excluded_accessions or chain_sizes[receptor] > 4200:
        return None
    if not sources[entity] or not sources[entity] <= ALLOWED_TAXA.keys():
        return None
    title = gemmi.cif.as_string(structure.find_value("_struct.title"))
    return {
        "entry": entry, "component": component, "title": title, "ligand_chain": case.ligand_chain,
        "ligand_sequence": case.ligand_sequence, "ligand_insertion": case.ligand_insertion,
        "receptor_chain": receptor, "taxon": sorted(sources[entity]),
        "uniprot_accessions": sorted(proteins[entity]), "ccd_connectivity_key": key,
        "heavy_atoms": heavy, "strict_rotors": int(rotors), "ligand_size_bin": ligand_bin,
        "receptor_heavy_sites": chain_sizes[receptor],
    }


def register():
    if MANIFEST.exists():
        raise RuntimeError(f"panel is already registered: {MANIFEST}")
    previous = {entry for entry, _ in astex_ids()} | {case.entry for case in CASES}
    previous_ccd = {ccd for _, ccd in astex_ids()} | {case.component for case in CASES}
    previous_accessions, previous_ligands = set(), set()
    for structure in sorted((HERE / "astex" / "structures").glob("*.cif")) + [
        HERE / "structures" / f"{case.entry}.cif" for case in CASES
    ]:
        for proteins in accessions(read_block(structure)).values():
            previous_accessions.update(proteins)
    for ligand_path in sorted((HERE / "astex" / "components").glob("*.cif")) + [
        HERE / "components" / f"{case.component}.cif" for case in CASES
    ]:
        try:
            molecule, _ = read_ccd(ligand_path)
            previous_ligands.add(Chem.MolToInchiKey(Chem.RemoveHs(molecule)).split("-", 1)[0])
        except (RuntimeError, ValueError):
            continue
    ids = IDS.read_text().splitlines()
    if len(ids) != 308 or len(set(ids)) != 308:
        raise ValueError("expected 308 distinct PoseBusters v2 PDB–CCD IDs")
    ordered = [(entry, ligand) for entry, ligand in
               (tuple(id_.split("_", 1)) for id_ in sorted(
                   ids, key=lambda id_: hashlib.sha256(f"{SALT}:{id_}".encode()).digest()))
               if entry not in previous and ligand not in previous_ccd]
    cases, coverage = [], defaultdict(int)
    for first in range(0, len(ordered), 20):
        chunk = ordered[first:first + 20]
        with ThreadPoolExecutor(max_workers=10) as pool:
            ready = list(pool.map(get_assets, chunk))
        for (entry, ligand), available in zip(chunk, ready):
            if not available:
                raise RuntimeError(f"could not fetch RCSB metadata for {entry}_{ligand}")
            try:
                case = candidate(entry, ligand, previous_accessions, previous_ligands)
            except (RuntimeError, ValueError, KeyError, OSError):
                continue
            if case is None or coverage[case["ligand_size_bin"]] == N_PER_BIN:
                continue
            coverage[case["ligand_size_bin"]] += 1
            previous_accessions.update(case["uniprot_accessions"])
            previous_ligands.add(case["ccd_connectivity_key"])
            cases.append(case)
            print(f"registered {entry}_{ligand}, {case['heavy_atoms']} heavy atoms, "
                  f"UniProt {','.join(case['uniprot_accessions'])}", flush=True)
            if len(cases) == N_PER_BIN * len(BINS):
                break
        if len(cases) == N_PER_BIN * len(BINS):
            break
    if len(cases) != N_PER_BIN * len(BINS):
        raise RuntimeError(f"found only {len(cases)} eligible cases")
    for case in cases:
        for folder, name in (("structures", case["entry"]), ("components", case["component"])):
            path = DATA / folder / f"{name}.cif"
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CACHE / folder / path.name, path)
            case[f"{folder}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "dataset": "PoseBusters v2", "paper": DATASET_SOURCE, "archive": ARCHIVE_SOURCE,
        "source_ids_sha256": hashlib.sha256(IDS.read_bytes()).hexdigest(), "sort_salt": SALT,
        "selection": (
            "Sort the 308 v2 identifiers by SHA-256 of salt:ID. Keep the first five eligible entries "
            "in each ligand-size tier, with unique UniProt accessions and ligand connectivity. "
            "Require a single contacting human or bovine polypeptide chain with at most 4200 heavy sites, "
            "an ideal CCD ligand with at most seven strict RDKit rotors and every reference atom observed. "
            "The nearest chain must contact within 4 Å and every other chain stay at least 4.5 Å away. "
            "Require each ligand heavy atom within 8 Å on each axis from the deposited centroid. "
            "Exclude Astex/development PDB IDs, CCD IDs, UniProt identifiers and available InChIKey connectivity. "
            "No docking or scoring results used."
        ),
        "ligand_heavy_atom_bins": BINS, "cases_per_bin": N_PER_BIN, "taxa": ALLOWED_TAXA,
        "cases": cases,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(MANIFEST)


def report_pair(output):
    paths = {engine: output / f"{engine}-results.json" for engine in ("fixed", "vina")}
    if not all(path.is_file() for path in paths.values()):
        return
    datasets = {e: json.loads(p.read_text()) for e, p in paths.items()}
    if (datasets["fixed"]["dataset_manifest_sha256"] != datasets["vina"]["dataset_manifest_sha256"]
            or datasets["fixed"]["settings"] != datasets["vina"]["settings"]):
        raise RuntimeError("reports use different panels or search settings")
    peers = {r["entry"]: r for r in datasets["vina"]["results"] if "wall_seconds" in r}
    pairs = [(f, peers[f["entry"]]) for f in datasets["fixed"]["results"]
             if "wall_seconds" in f and f["entry"] in peers]
    if not pairs:
        return
    summary = {
        "total": {e: report["totals"][e] for e, report in datasets.items()},
        "fixed_args": datasets["fixed"].get("fixed_args", []),
        "paired_cases": len(pairs),
        "paired_fixed_top1": sum(f["top1_rmsd"] < 2 for f, v in pairs),
        "paired_vina_top1": sum(v["top1_rmsd"] < 2 for f, v in pairs),
        "paired_fixed_any_of_nine": sum(min(f["pose_rmsd"][:9]) < 2 for f, v in pairs),
        "paired_vina_any_of_nine": sum(min(v["pose_rmsd"][:9]) < 2 for f, v in pairs),
        "median_case_paired_speedup": statistics.median(v["wall_seconds"] / f["wall_seconds"] for f, v in pairs),
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--engine", choices=("fixed", "vina"))
    parser.add_argument("--fixed", type=Path, default=PROJECT / "build/fixed-dock")
    parser.add_argument("--vina", type=Path, default=PROJECT / "build-benchmark/vina")
    parser.add_argument("--output", type=Path, default=PROJECT / "build-benchmark" / "posebusters-v2-subpanel")
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--fixed-arg", action="append", default=[],
                        help="Pass an argument to Fixed Dock. Repeat for each option and value.")
    args = parser.parse_args()
    if args.register:
        register()
        return
    if args.engine is None:
        parser.error("select --register or --engine")
    if args.modes < 1:
        parser.error("--modes must be positive")
    if args.fixed_arg and args.engine != "fixed":
        parser.error("--fixed-arg requires --engine fixed")
    args.threads, args.seeds, args.repeats = 4, [1], 1
    args.vina_exhaustiveness = 8
    preregistration = json.loads(MANIFEST.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"{args.engine}-results.json"
    report = {
        "dataset_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "binaries": {args.engine: executable_info(getattr(args, args.engine))},
        "settings": {
            "seed": 1, "threads": 4, "out_modes": args.modes, "vina_exhaustiveness": 8,
            "cube_angstrom": 20.0, "ligand_geometry": "CCD ideal", "threshold_angstrom": 2.0,
        },
        "results": [],
    }
    if args.engine == "fixed":
        report["fixed_args"] = args.fixed_arg
    for row in preregistration["cases"]:
        for folder, name in (("structures", row["entry"]), ("components", row["component"])):
            path = DATA / folder / f"{name}.cif"
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[f"{folder}_sha256"]:
                raise RuntimeError(f"registered input changed: {path}")
        case = replace(choose_case(row["entry"], row["component"], DATA), receptor_chain=row["receptor_chain"])
        if (case.ligand_chain, case.ligand_sequence, case.ligand_insertion) != (
            row["ligand_chain"], row["ligand_sequence"], row["ligand_insertion"]
        ):
            raise RuntimeError(f"registered ligand instance changed: {case.entry}")
        report["results"].extend(measure_case(args, case, (args.engine,)))
        save(output, report)
    print(json.dumps(summarize(report["results"]), indent=2))
    print(output)
    report_pair(args.output)


if __name__ == "__main__":
    main()
