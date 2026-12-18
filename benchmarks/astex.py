#!/usr/bin/env python3
"""Download and benchmark the 85 RCSB complexes in the PoseBench Astex manifest."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import gemmi
from rdkit import Chem

from run import (
    ATOM_FIELDS, HERE, PROJECT, Case, alternate_sites, executable_info, measure_case, rows, summarize,
)


DATA = HERE / "astex"
IDS = DATA / "posebench-ids.txt"
MANIFEST = "https://huggingface.co/datasets/BioinfoMachineLearning/astex_diverse_set/blob/main/test.csv"


def case_ids():
    identifiers = IDS.read_text().splitlines()
    if len(set(identifiers)) != 85 or len(identifiers) != 85:
        raise ValueError(f"expected 85 unique PDB_CCD IDs in {IDS}")
    for identifier in identifiers:
        if not re.fullmatch(r"[A-Z0-9]{4}_[A-Z0-9]{3}", identifier):
            raise ValueError(f"invalid PDB_CCD ID {identifier}")
        yield tuple(identifier.split("_"))


def download():
    files = {}
    for entry, component in case_ids():
        files[DATA / "structures" / f"{entry}.cif"] = f"https://files.rcsb.org/download/{entry}.cif"
        files[DATA / "components" / f"{component}.cif"] = f"https://files.rcsb.org/ligands/download/{component}.cif"

    def fetch(item):
        path, url = item
        if path.is_file() and valid_cif_header(path):
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".partial")
        result = subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "30", url, "-o", str(pending)],
            capture_output=True, text=True,
        )
        if result.returncode or not valid_cif_header(pending):
            return f"{path.name}: {result.stderr.strip() or 'invalid CIF response'}"
        pending.replace(path)
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        errors = [error for error in pool.map(fetch, files.items()) if error is not None]
    for error in errors:
        print(error, flush=True)
    print(f"{len(files) - len(errors)}/{len(files)} CIF files available", flush=True)


def valid_cif_header(path):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file.read(5) == b"data_"


def choose_case(entry, component, data_directory=DATA):
    ccd = gemmi.cif.read_file(str(data_directory / "components" / f"{component}.cif")).sole_block()
    names = {name for name, element in rows(ccd, "_chem_comp_atom.", ("atom_id", "type_symbol"))
             if element.upper() not in ("H", "D")}
    if not names:
        raise ValueError("CCD has no heavy atoms")
    block = gemmi.cif.read_file(str(data_directory / "structures" / f"{entry}.cif")).sole_block()
    all_sites = list(rows(block, "_atom_site.", ATOM_FIELDS))
    if not all_sites:
        raise ValueError("structure has no atom sites")
    model = all_sites[0][12]
    instances = defaultdict(list)
    for site in all_sites:
        if site[12] == model and site[3] == component and site[1].upper() not in ("H", "D"):
            instances[site[4], site[14], site[15]].append(site)
    candidates = []
    most_observed = 0
    for instance, sites in instances.items():
        selected = list(alternate_sites(sites))
        observed = {site[2] for site in selected}
        most_observed = max(most_observed, len(observed & names))
        if observed == names:
            occupancy = sum(float(site[11]) for site in selected)
            candidates.append((-occupancy, instance))
    if not candidates:
        raise ValueError(f"no complete ligand reference ({most_observed}/{len(names)} CCD heavy atoms observed)")
    _, (chain, sequence, insertion) = min(candidates)
    return Case(entry, component, chain, receptor_chain="", data_directory=data_directory,
                ligand_sequence=sequence, ligand_insertion=insertion)


def alternative_ligand(case, archive, destination):
    path = case.data_directory / "components" / f"{case.component}.cif"
    document = gemmi.cif.read_file(str(path))
    ccd = document.sole_block()
    ideal_fields = ("pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal")
    atoms = ccd.find("_chem_comp_atom.", ["atom_id", "type_symbol", *ideal_fields])
    if all(not gemmi.cif.is_null(atom[i]) for atom in atoms for i in range(2, 5)):
        return case

    key = f"{case.entry}_{case.component}"
    directory = f"astex_diverse_set/{key}"
    with ZipFile(archive) as data:
        crystal, start = (
            Chem.MolFromMolBlock(data.read(f"{directory}/{key}_{suffix}.sdf").decode().split("$$$$")[0],
                                 removeHs=False)
            for suffix in ("ligand", "ligand_start_conf")
        )
    if crystal is None or start is None:
        raise ValueError("PoseBusters SDF geometry could not be parsed")
    if any(atom.GetAtomicNum() == 1 for atom in crystal.GetAtoms()):
        raise ValueError("expected a heavy-only PoseBusters reference SDF")
    same_order = all(atom.GetAtomicNum() == start.GetAtomWithIdx(atom.GetIdx()).GetAtomicNum()
                     for atom in crystal.GetAtoms())
    same_bonds = all(start.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) is not None
                     for bond in crystal.GetBonds())
    if not same_order or not same_bonds:
        raise ValueError("PoseBusters crystal and start SDF atom orders differ")

    # Read deposited coordinates only to identify which SDF index corresponds
    # to each CCD name. The coordinates written below all come from the
    # independently generated benchmark starting conformer.
    receptor = gemmi.cif.read_file(str(case.data_directory / "structures" / f"{case.entry}.cif")).sole_block()
    site_rows = list(rows(receptor, "_atom_site.", ATOM_FIELDS))
    reference = list(alternate_sites([
        site for site in site_rows
        if site[12] == site_rows[0][12] and site[4] == case.ligand_chain
        and site[3] == case.component and site[1] not in ("H", "D")
        and (site[14], site[15]) == (case.ligand_sequence, case.ligand_insertion)
    ]))
    names = {}
    ref_coordinates = crystal.GetConformer().GetPositions()
    for site in reference:
        point = tuple(map(float, site[8:11]))
        index = min(range(len(ref_coordinates)), key=lambda i: math.dist(point, ref_coordinates[i]))
        if math.dist(point, ref_coordinates[index]) > 0.005:
            raise ValueError("PoseBusters reference and selected crystal instance differ")
        names[site[2]] = index
    if len(names) != crystal.GetNumAtoms() or len(set(names.values())) != len(names):
        raise ValueError("could not map CCD heavy atoms to unique PoseBusters SDF indices")

    hydrogen_names = {gemmi.cif.as_string(atom[0]) for atom in atoms if atom[1] in ("H", "D")}
    hydrogens = defaultdict(list)
    for a, b in rows(ccd, "_chem_comp_bond.", ("atom_id_1", "atom_id_2")):
        if a in hydrogen_names:
            hydrogens[b].append(a)
        if b in hydrogen_names:
            hydrogens[a].append(b)
    for parent, labels in hydrogens.items():
        sites = sorted(neighbor.GetIdx() for neighbor in start.GetAtomWithIdx(names[parent]).GetNeighbors()
                       if neighbor.GetAtomicNum() == 1)
        if len(sites) != len(labels):
            raise ValueError("PoseBusters start SDF and CCD hydrogen counts differ")
        names.update(zip(sorted(labels), sites))
    for atom in atoms:
        i = names[gemmi.cif.as_string(atom[0])]
        for axis, coordinate in enumerate(start.GetConformer().GetAtomPosition(i), 2):
            atom[axis] = f"{coordinate:.5f}"
    output = destination / f"{case.entry}-{case.component}-posebusters-start.cif"
    document.write_file(str(output))
    return replace(case, ligand_input=output)


def fail(entry, component, engine, seed, threads, error):
    print(f"{entry} {engine:5} seed {seed}  ERROR {error}", flush=True)
    return {"entry": entry, "component": component, "engine": engine, "seed": seed,
            "threads": threads, "error": str(error)}


def save(path, report):
    report["totals"] = summarize(report["results"])
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--engine", choices=("fixed", "vina"), default="fixed")
    parser.add_argument("--fixed", type=Path, default=PROJECT / "build/fixed-dock")
    parser.add_argument("--vina", type=Path, default=PROJECT / "build-benchmark/vina")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--case", nargs="+", metavar="PDB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--vina-exhaustiveness", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixed-arg", action="append", default=[])
    parser.add_argument("--fallback-start-archive", type=Path,
                        help="Use an independent PoseBusters starting conformer where CCD ideal coordinates are missing")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run with exactly the same settings")
    args = parser.parse_args()
    if min(*args.seeds, args.threads, args.modes, args.repeats, args.vina_exhaustiveness) < 1:
        parser.error("seeds, worker count and budgets must be positive")
    if args.download or args.download_only:
        download()
    if args.download_only:
        return
    cases = list(case_ids())
    if args.case:
        known = {entry for entry, _ in cases}
        if any(entry not in known for entry in args.case):
            parser.error("case not listed in the Astex manifest")
        cases = [(entry, component) for entry, component in cases if entry in args.case]
    args.output = (args.output or PROJECT / "build-benchmark" / f"astex-{args.engine}").resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "results.json"
    settings = {
        "dataset": "Astex Diverse Set, PoseBench ID list with RCSB structures and CCD references",
        "manifest_source": MANIFEST,
        "method": "First model, complete highest-occupancy ligand, deposited heavy-atom centroid, "
                  "all asymmetric-unit polypeptide chains and metals, CCD ideal input coordinates, "
                  "symmetry-corrected heavy-atom RMSD without alignment",
        "engine": args.engine, "binaries": {args.engine: executable_info(getattr(args, args.engine))},
        "threads": args.threads, "box_angstrom": [20.0] * 3, "modes": args.modes,
        "seeds": args.seeds, "repeats": args.repeats, "cases": [entry for entry, _ in cases],
        "fixed_args": args.fixed_arg, "vina_exhaustiveness": args.vina_exhaustiveness,
    }
    if args.fallback_start_archive:
        settings["fallback_start_archive"] = str(args.fallback_start_archive)
    if args.resume and report_path.is_file():
        report = json.loads(report_path.read_text())
        if report["settings"] != settings:
            parser.error("existing report settings differ from the requested run")
    else:
        report = {"settings": settings, "results": []}
    complete = {row["entry"] for row in report["results"]}
    for entry, component in cases:
        if entry in complete:
            continue
        try:
            case = choose_case(entry, component)
            if args.fallback_start_archive:
                case = alternative_ligand(case, args.fallback_start_archive, args.output)
            report["results"].extend(measure_case(args, case, (args.engine,)))
        except (RuntimeError, ValueError, OSError, KeyError) as error:
            report["results"].extend(fail(entry, component, args.engine, seed, args.threads, error)
                                     for seed in args.seeds)
        save(report_path, report)
    print(json.dumps(report["totals"], indent=2))
    print(report_path)


if __name__ == "__main__":
    main()
