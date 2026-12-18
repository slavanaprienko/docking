"""Report recurring residue contacts in saved Fixed Dock poses."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import astuple
from importlib import metadata
from itertools import groupby
import json
import math
from pathlib import Path
import shutil
import string
import subprocess
import tempfile

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.run import XYZ, pdb_atom, place, read_ccd_block, rows
from .inputs import heavy_graph
from .receptor import Residue, position, receptor_sites


NOTES = ["Distance uses heavy atoms in the prepared receptor and saved poses.",
         "Typed contacts use protein and ligand only. Metals appear in distances only.",
         "PLIP assigns its own chemistry. ProLIF uses PDB2PQR/PROPKA and RDKit.",
         "Fractions count successful poses per method. They are not binding probabilities."]


def load_rows(run, indices):
    with (run / "scores.tsv").open(newline="") as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    if [int(row["index"]) for row in table] != list(range(1, len(table) + 1)):
        raise ValueError("Unexpected ligand indices in scores.tsv")
    selected = [row for row in table if row["status"] == "docked"
                and (not indices or int(row["index"]) in indices)]
    if not selected or (indices and len(selected) != len(set(indices))):
        raise ValueError("Select a docked ligand by its one-based index in scores.tsv")
    return selected


def poses(run, row, library, modes):
    rel = row["pose_file"]
    path = (run / rel).resolve()
    if not rel:
        raise ValueError("This run has no saved pose file. Rerun without --scores-only")
    if not path.is_relative_to(run.resolve()):
        raise ValueError("Expected a pose file inside the run directory")
    name = "candidate_" + row["index"]
    graph = library.find_block(name)
    if graph is None:
        raise ValueError(f"Missing {name} in the prepared library")
    mol, lookup = read_ccd_block(graph)
    heavy = heavy_graph(mol)
    if len(lookup) != mol.GetNumAtoms() or heavy.GetNumAtoms() != int(row["heavy_atoms"]):
        raise ValueError(f"Inconsistent ligand atom count for {name}")
    block = gemmi.cif.read_file(str(path)).sole_block()
    coords = defaultdict(dict)
    fields = ("label_comp_id", "label_atom_id", "type_symbol", *XYZ, "pdbx_PDB_model_num")
    for comp, atom, element, x, y, z, model in rows(block, "_atom_site.", fields):
        points = coords[int(model)]
        if comp != name or atom not in lookup or atom in points:
            raise ValueError(f"Unexpected or duplicate pose atom {comp}/{atom}")
        expected = mol.GetAtomWithIdx(lookup[atom]).GetSymbol().upper()
        if expected != ("H" if element == "D" else element.upper()):
            raise ValueError(f"Element mismatch at {comp}/{atom}")
        point = tuple(map(float, (x, y, z)))
        if not all(map(math.isfinite, point)):
            raise ValueError("Nonfinite ligand coordinates")
        points[atom] = point
    if sorted(coords) != list(range(1, int(row["poses"]) + 1)):
        raise ValueError(f"Pose count does not match scores.tsv for {name}")
    heavy_names = [a.GetProp("ccd_name") for a in heavy.GetAtoms()]
    expected = set(heavy_names) if block.find_value("_fixed_dock_archive.heavy_only") == "yes" else lookup.keys()
    for model in sorted(coords)[:modes]:
        if coords[model].keys() != expected:
            raise ValueError(f"Incomplete pose for {name} model {model}")
        yield model, place(heavy, [coords[model][name] for name in heavy_names])


def distances(atoms, cutoff):
    xyz = np.array([position(s) for _, s in atoms])

    def identify(ligand):
        # Limit the temporary distance matrix for large receptors.
        points = ligand.GetConformer().GetPositions()
        nearest = {}
        for start in range(0, len(atoms), 1024):
            delta = xyz[start:start + 1024, None, :] - points
            d2 = np.einsum("ijk,ijk->ij", delta, delta)
            closest = d2.argmin(axis=1)
            for i in np.flatnonzero(d2.min(axis=1) <= cutoff * cutoff):
                res, site = atoms[start + i]
                j = int(closest[i])
                candidate = (float(d2[i, j]), site[2], ligand.GetAtomWithIdx(j).GetProp("ccd_name"))
                if res not in nearest or candidate < nearest[res]:
                    nearest[res] = candidate
        return [("nearby", r, a, b, round(math.sqrt(d2), 4)) for r, (d2, a, b) in sorted(nearest.items())]

    return identify


def protein_pdb(atoms):
    """Generate unambiguous temporary PDB IDs and a reverse map to both mmCIF IDs."""
    codes = string.ascii_uppercase[:-1]  # Z is reserved for the ligand
    lines, chains, numbers, reverse = [], {}, {}, {}
    for res, site in atoms:
        if res.kind != "protein":
            continue
        chain = res.label_chain
        if chain not in chains:
            if len(chains) == len(codes):
                raise ValueError("The temporary PDB supports at most 25 protein chains")
            chains[chain] = codes[len(chains)]
        number = numbers.setdefault(res, len(numbers) + 1)
        reverse[chains[chain], number] = res
        s = list(site)
        s[0], s[13], s[14], s[15] = "ATOM", chains[chain], str(number), ""
        s[8:11] = position(s)
        line = pdb_atom(s, len(lines) + 1).rstrip("\n")
        if len(line) != 78 or not line.isascii() or not line.isprintable():
            raise ValueError("A receptor atom cannot be represented in the temporary PDB")
        lines.append(line)
    return lines, reverse


def tagged(ligand):
    mol = Chem.Mol(ligand)
    for i, atom in enumerate(mol.GetAtoms(), 1):
        info = Chem.AtomPDBResidueInfo()
        name = atom.GetSymbol().upper() + str(i)
        if len(name) > 4:
            raise ValueError("Ligand too large for temporary PDB atom IDs")
        info.SetName(name.rjust(4) if len(name) == 4 else (" " + name).ljust(4))
        info.SetIsHeteroAtom(True)
        info.SetResidueName("LIG")
        info.SetChainId("Z")
        info.SetResidueNumber(901)
        atom.SetMonomerInfo(info)
    return mol


def plip_tool(atoms, work):
    from plip.exchange.report import StructureReport
    from plip.structure.preparation import PDBComplex

    rec, mapping = protein_pdb(atoms)

    def identify(ligand):
        offset = len(rec)
        if offset + ligand.GetNumAtoms() > 99999:
            raise ValueError("Complex exceeds the PDB atom limit")
        lines = rec + ["TER"]
        for s in Chem.MolToPDBBlock(tagged(ligand)).splitlines():
            if s.startswith("HETATM"):
                lines.append(s[:6] + f"{offset + int(s[6:11]):5d}" + s[11:])
            if s.startswith("CONECT"):
                serials = [int(s[i:i+5]) + offset for i in range(6, len(s), 5) if s[i:i+5].strip()]
                lines.append("CONECT" + "".join(f"{n:5d}" for n in serials))
        obj = PDBComplex()
        obj.output_path = str(work)
        obj.load_pdb("\n".join(lines + ["END", ""]), as_string=True)
        obj.analyze()
        nodes = StructureReport(obj).xmlreport.findall("./bindingsite")
        if len(nodes) != 1 or nodes[0].findtext("identifiers/hetid") != "LIG":
            raise ValueError("PLIP did not identify exactly one ligand")
        return [(item.tag, resolve(mapping, item.findtext("reschain"), int(item.findtext("resnr")),
                                   item.findtext("restype")), "", "", "")
                for section in nodes[0].find("interactions") for item in section]

    return identify


def resolve(mapping, chain, number, name):
    res = mapping[chain, number]
    aliases = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "ASH": "ASP", "GLH": "GLU",
               "CYX": "CYS", "CYM": "CYS", "LYN": "LYS"}
    if aliases.get(name, name) != aliases.get(res.residue, res.residue):
        raise ValueError(f"Inconsistent residue identity at {chain}/{number}")
    return res


def prolif_tool(atoms, work, executable, ph):
    import prolif

    rec, mapping = protein_pdb(atoms)
    path = shutil.which(executable)
    if path is None:
        raise ValueError("Supply --pdb2pqr PATH or put pdb2pqr on PATH")
    (work / "protein.pdb").write_text("\n".join(rec + ["END", ""]))
    result = subprocess.run([str(Path(path).resolve()), "--ff=AMBER", "--keep-chain",
                             "--titration-state-method=propka", f"--with-ph={ph}",
                             "--pdb-output=pqr.pdb", "protein.pdb", "protein.pqr"],
                            cwd=work, capture_output=True, text=True, timeout=300)
    if result.returncode or not (work / "pqr.pdb").is_file():
        raise ValueError("PDB2PQR failed. " + result.stderr.strip()[-300:])
    mol = Chem.MolFromPDBFile(str(work / "pqr.pdb"), sanitize=True, removeHs=False)
    if mol is None:
        raise ValueError("RDKit could not parse the protonated protein")
    seen = set()
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        key = info.GetChainId(), info.GetResidueNumber()
        resolve(mapping, *key, info.GetResidueName().strip())
        seen.add(key)
    if seen != mapping.keys():
        raise ValueError("PDB2PQR changed the protein residue set")
    protein = prolif.Molecule.from_rdkit(mol)
    fp = prolif.Fingerprint(count=True)

    def identify(ligand):
        lig = prolif.Molecule.from_rdkit(Chem.AddHs(tagged(ligand), addCoords=True, addResidueInfo=True))
        interactions = fp.generate(lig, protein, metadata=True)
        return [(kind, resolve(mapping, res.chain, res.number, res.name), "", "", "")
                for (_, res), features in interactions.items()
                for kind, events in features.items() for _ in events]

    return identify


def _versions():
    versions = {}
    for dist in ("gemmi", "rdkit", "plip", "prolif", "pdb2pqr", "propka"):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return versions


def analyze(args):
    if getattr(args, "ensemble", None) is not None:
        return analyze_ensemble(args)
    prep = args.run / "prepared"
    if not all((prep / name).is_file() for name in ("library.cif", "receptor.cif")):
        raise ValueError("Rerun docking with --keep-prepared and --modes 1 or more")
    selected = load_rows(args.run, args.index)
    info = json.loads((args.run / "run.json").read_text())
    atoms = receptor_sites(prep / "receptor.cif", info["label_chain"])
    library = gemmi.cif.read_file(str(prep / "library.cif"))
    issues = []
    totals = Counter()
    failures = Counter()
    folder = args.out_dir
    folder.mkdir(parents=True)
    fields = list(Residue.__annotations__)
    with tempfile.TemporaryDirectory() as temp, \
            (folder / "interactions.tsv").open("w", newline="") as out, \
            (folder / "frequencies.tsv").open("w", newline="") as freq:
        events, frequencies = (csv.writer(f, delimiter="\t", lineterminator="\n") for f in (out, freq))
        events.writerow(["index", "id", "model", "method", "interaction", *fields,
                         "receptor_atom", "ligand_atom", "distance_A"])
        frequencies.writerow(["index", "id", "method", "interaction", *fields,
                              "poses_with_contact", "poses_analyzed", "fraction"])
        methods = {"distance": distances(atoms, args.cutoff)}
        for name, setup in (("plip", lambda: plip_tool(atoms, Path(temp))),
                            ("prolif", lambda: prolif_tool(atoms, Path(temp), args.pdb2pqr, args.ph))):
            if not getattr(args, name):
                continue
            try:
                methods[name] = setup()
            except Exception as error:
                issues.append(dict(method=name, stage="setup", error=f"{type(error).__name__} {error}"))

        for row in selected:
            counts, completed = Counter(), Counter()
            for model, ligand in poses(args.run, row, library, args.modes):
                for method, identify in methods.items():
                    try:
                        entries = identify(ligand)
                    except Exception as error:
                        if method == "distance":
                            raise
                        issues.append(dict(method=method, stage="pose", index=int(row["index"]),
                                           model=model, error=f"{type(error).__name__} {error}"))
                        failures[method] += 1
                        continue
                    completed[method] += 1
                    totals[method] += 1
                    # One vote per pose even if several atom pairs make the same interaction.
                    counts.update({(method, kind, res) for kind, res, *_ in entries})
                    for kind, res, *details in sorted(entries):
                        events.writerow([row["index"], row["id"], model, method, kind, *astuple(res), *details])
            for (method, kind, res), count in sorted(counts.items()):
                frequencies.writerow([row["index"], row["id"], method, kind, *astuple(res),
                                      count, completed[method], f"{count/completed[method]:.6f}"])
    report = dict(ligands=len(selected), label_chain=info["label_chain"], cutoff_A=args.cutoff,
                  protein_heavy_atoms=sum(r.kind == "protein" for r, _ in atoms),
                  metal_atoms=sum(r.kind == "metal" for r, _ in atoms),
                  requested_methods=["distance"] + [m for m in ("plip", "prolif") if getattr(args, m)],
                  prolif_protein_pH=args.ph if args.prolif else None, analyzed_poses=dict(totals),
                  failed_poses=dict(failures), errors=issues, python_packages=_versions(), notes=NOTES)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def _source_methods(args, source, receptor, work, stats, failures, errors):
    atoms = receptor_sites(receptor, source["label_chain"])
    stats.update(protein_heavy_atoms=sum(r.kind == "protein" for r, _ in atoms),
                 metal_atoms=sum(r.kind == "metal" for r, _ in atoms))
    methods = {"distance": distances(atoms, args.cutoff)}
    for method, setup in (("plip", lambda p: plip_tool(atoms, p)),
                          ("prolif", lambda p: prolif_tool(atoms, p, args.pdb2pqr, args.ph))):
        if not getattr(args, method):
            continue
        location = work / f"source-{source['source']}" / method
        location.mkdir(parents=True)
        try:
            methods[method] = setup(location)
        except Exception as error:
            count = stats["selected_poses"]
            errors.append(dict(method=method, stage="setup", source=source["source"],
                               error_type=type(error).__name__, error=str(error), affected_poses=count))
            failures[method] += count
            stats["failed_poses"][method] += count
    return methods


def analyze_ensemble(args):
    """Profile each selected pose against its verified generating receptor."""
    from .ensemble_contacts import ensemble_poses, load_ensemble

    info, sources, ligands, entries, sdf = load_ensemble(args.ensemble)
    indices = set(args.index or ligands)
    if not indices or not indices <= ligands.keys():
        raise ValueError("Select a ranked ligand by its one-based index in ensemble.tsv")
    selected = [row for row in entries if row["index"] in indices and (args.modes is None or row["rank"] <= args.modes)]
    selected_counts = Counter(row["source"] for row in selected)
    stats = {
        number: dict(source=number, run=source["run"], receptor=source["receptor"], label_chain=source["label_chain"],
                     receptor_sha256=source["receptor_sha256"], selected_poses=selected_counts[number],
                     analyzed_poses=Counter(), failed_poses=Counter())
        for number, (source, _) in sources.items()
    }
    errors, totals, failures, methods = [], Counter(), Counter(), {}
    fields = list(Residue.__annotations__)
    destination = args.out_dir
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    selection = {(row["index"], row["rank"]) for row in selected}
    poses_in_order = ensemble_poses(sdf, info["ensemble_sdf_sha256"], entries, ligands)
    wanted = ((row, mol) for row, mol in poses_in_order if (row["index"], row["rank"]) in selection)

    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        folder = work / "report"
        folder.mkdir()
        with (folder / "interactions.tsv").open("w", encoding="utf-8", newline="") as out, \
                (folder / "frequencies.tsv").open("w", encoding="utf-8", newline="") as freq:
            events, frequencies = (csv.writer(f, delimiter="\t", lineterminator="\n") for f in (out, freq))
            events.writerow(["index", "id", "source", "source_model", "rank", "method", "interaction", *fields,
                             "receptor_atom", "ligand_atom", "distance_A"])
            frequencies.writerow(["index", "id", "source", "method", "interaction", *fields,
                                  "poses_with_contact", "poses_analyzed", "fraction"])
            for index, group in groupby(wanted, key=lambda pair: pair[0]["index"]):
                counts, completed = Counter(), Counter()
                for row, ligand in group:
                    source = row["source"]
                    if source not in methods:
                        mapping, receptor = sources[source]
                        methods[source] = _source_methods(args, mapping, receptor, work, stats[source], failures, errors)
                    for method, identify in methods[source].items():
                        try:
                            entries_found = identify(ligand)
                        except Exception as error:
                            if method == "distance":
                                raise
                            errors.append(dict(method=method, stage="pose", source=source, index=index,
                                               rank=row["rank"], source_model=row["source_model"],
                                               error_type=type(error).__name__, error=str(error)))
                            failures[method] += 1
                            stats[source]["failed_poses"][method] += 1
                            continue
                        completed[source, method] += 1
                        totals[method] += 1
                        stats[source]["analyzed_poses"][method] += 1
                        counts.update({(source, method, kind, res) for kind, res, *_ in entries_found})
                        for kind, res, *details in sorted(entries_found):
                            events.writerow([index, row["id"], source, row["source_model"], row["rank"], method,
                                             kind, *astuple(res), *details])
                for (source, method, kind, res), count in sorted(counts.items()):
                    denominator = completed[source, method]
                    frequencies.writerow([index, ligands[index]["id"], source, method, kind, *astuple(res),
                                          count, denominator, f"{count/denominator:.6f}"])
        report = dict(
            ligands=len(indices), selected_poses=len(selected), coordinate_frame=info["coordinate_frame"],
            ensemble_sdf_sha256=info["ensemble_sdf_sha256"], ensemble_tsv_sha256=info["ensemble_tsv_sha256"],
            sources=list(stats.values()), poses=selected,
            missing=[row for row in info["missing"] if row["index"] in indices], cutoff_A=args.cutoff,
            requested_methods=["distance"] + [m for m in ("plip", "prolif") if getattr(args, m)],
            prolif_protein_pH=args.ph if args.prolif else None, analyzed_poses=dict(totals),
            failed_poses=dict(failures), errors=errors, python_packages=_versions(),
            notes=[*NOTES, "Frequencies are calculated separately for each generating receptor and ligand."],
        )
        (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if destination.exists() or destination.is_symlink():
            raise ValueError("Choose a new output directory")
        folder.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--run", type=Path, help="A docking run made with --keep-prepared")
    inputs.add_argument("--ensemble", type=Path, help="A saved ensemble with verified source receptors")
    parser.add_argument("--index", type=int, nargs="+", help="One or more ligand indices (default all with poses)")
    parser.add_argument("--modes", type=int, help="Maximum saved rank per ligand (default all)")
    parser.add_argument("--cutoff", type=float, default=4., help="Heavy-atom proximity in Å (default 4)")
    parser.add_argument("--plip", action="store_true", help="Add PLIP interaction types")
    parser.add_argument("--prolif", action="store_true", help="Add ProLIF interactions using PDB2PQR/PROPKA")
    parser.add_argument("--ph", type=float, default=7., help="Protein pH for ProLIF (default 7)")
    parser.add_argument("--pdb2pqr", default="pdb2pqr", help="PDB2PQR executable for ProLIF")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for the report")
    args = parser.parse_args()
    if args.modes is not None and args.modes < 1:
        parser.error("Use --modes 1 or more")
    if not 0 <= args.ph <= 14 or not math.isfinite(args.cutoff) or args.cutoff <= 0:
        parser.error("Use a pH from 0 to 14 and a positive, finite cutoff")
    if args.out_dir.exists():
        parser.error("Choose a new output directory")
    try:
        report = analyze(args)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
    print(f"Analyzed {report['analyzed_poses']['distance']} poses across {report['ligands']} ligands. "
          f"Results in {args.out_dir}")
    if report["errors"]:
        print(f"{len(report['errors'])} tool errors. See summary.json for details.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
