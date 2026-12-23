"""Select a diverse extension from the published Wierbowski cross-docking pairs.

Selection uses identifiers and training membership only. Prepare the frozen
extension on an evaluator host, where the aligned experimental ligands remain.
"""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile


PAIR_SHA = "751146cdd7964f2d05cc94f8013bb6310431fd04b8f21d63e2535f5e0fdc5ee9"
ARCHIVE_SHA = "166ade36ad9a761c797bd4c85bfca19125b24dd3da4584e60d79ebe69c380f02"
FIELDS = ("target", "pocket", "receptor", "query", "protein_file", "query_file", "site_file")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order(*parts):
    return hashlib.sha256(("wierbowski-extension-17/" + "/".join(parts)).encode()).digest()


def select(args):
    if digest(args.pairs) != PAIR_SHA:
        raise ValueError("Unexpected Wierbowski pair list")
    root = args.frontier
    training = {path.name[:4].upper() for path in (root / "combined-corpus").iterdir()}
    training.update(row["entry"].upper() for row in json.loads(
        Path("benchmarks/pose_ranking/development.json").read_text())["items"])
    with Path("benchmarks/pose_refinement/physics/training.csv").open() as stream:
        training.update(row["pdb"].upper() for row in csv.DictReader(stream))
    # The full prepared external corpus is a conservative superset of actual
    # fitted training/validation complexes. Include all earlier panel endpoints.
    excluded = training | set(json.loads((root / "train-excluded.json").read_text()))
    excluded.update((root / "aligndock/exclude.txt").read_text().splitlines())
    with args.original.open() as stream:
        original = list(csv.DictReader(stream))
    old_keys = {row["target"] for row in original}
    excluded.update(row[name].upper() for row in original for name in ("receptor", "query"))
    excluded = {key.strip().upper() for key in excluded}

    groups = defaultdict(list)
    for index, line in enumerate(args.pairs.read_text().splitlines()):
        protein, query, site = line.split()[:3]
        key = f"w{index:04d}"
        pocket = protein.split("/")[1]
        files = [Path("wierbowski_cd") / pocket / Path(name).name for name in (protein, query, site)]
        receptor, ligand = files[0].name[:4].upper(), files[1].name[:4].upper()
        if receptor == ligand or files[2].name[:4].upper() != receptor:
            raise ValueError(f"Unmatched cross-docking pair {key}")
        if key not in old_keys and not {receptor, ligand} & excluded:
            groups[pocket].append(dict(zip(FIELDS, (key, pocket, receptor, ligand, *map(str, files)), strict=True)))

    # Interleave pockets, preferring fresh query and receptor structures within
    # each pocket. The ordering is fixed before any prediction is generated.
    def diverse(rows):
        remaining = list(rows)
        receptors, queries = set(), set()
        while remaining:
            choice = min(remaining, key=lambda row: (row["query"] in queries, row["receptor"] in receptors,
                                                       order(row["target"])))
            remaining.remove(choice)
            receptors.add(choice["receptor"])
            queries.add(choice["query"])
            yield choice

    ranked = {pocket: list(diverse(rows)) for pocket, rows in groups.items()}
    pockets = sorted(ranked, key=lambda pocket: order(pocket))
    rows = [ranked[pocket][i] for i in range(max(map(len, ranked.values())))
            for pocket in pockets if i < len(ranked[pocket])]
    if len(rows) < args.count:
        raise ValueError("Insufficient eligible published pairs")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "candidates.csv").open("w") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "excluded-endpoints.txt").write_text("\n".join(sorted(excluded)) + "\n")
    report = dict(pair_sha256=PAIR_SHA, original_cases=len(original), desired_cases=args.count,
                  eligible_cases=len(rows), eligible_pockets=len(pockets), training_endpoints=len(training),
                  excluded_endpoints=len(excluded), candidate_sha256=digest(args.output / "candidates.csv"),
                  exclusion_sha256=digest(args.output / "excluded-endpoints.txt"))
    (args.output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def extract_files(archive, entries, destination):
    required = {row[field] for row in entries for field in FIELDS[4:]}
    missing = {name for name in required if not (destination / name).is_file()}
    if not missing:
        return
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected Wierbowski data archive")
    with tarfile.open(archive, "r|gz") as bundle:
        for item in bundle:
            name = item.name.removeprefix("./")
            if name in missing and item.isfile():
                path = destination / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bundle.extractfile(item).read())
                missing.remove(name)
    if missing:
        raise ValueError(f"Archive lacks {len(missing)} requested source files")


def prepare(args):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    selection = json.loads((args.output / "selection.json").read_text())
    candidate_file = args.output / "candidates.csv"
    if digest(candidate_file) != selection["candidate_sha256"]:
        raise ValueError("Candidate roster has changed since selection")
    with candidate_file.open() as stream:
        candidates = list(csv.DictReader(stream))
    source = args.output / "archive"
    # Extract the frozen candidate files in one pass; they stay on the verifier.
    extract_files(args.archive, candidates, source)
    roster, ledger = [], []
    for row in candidates:
        if len(roster) == selection["desired_cases"]:
            break
        key = row["target"]
        rec, lig, marker = (source / row[field] for field in FIELDS[4:])
        status = "included"
        try:
            query = Chem.SDMolSupplier(str(lig))[0]
            donor = Chem.SDMolSupplier(str(marker))[0]
            if query is None or donor is None:
                raise ValueError("unreadable ligand graph")
            smiles = Chem.MolToSmiles(query)
            if smiles == Chem.MolToSmiles(donor):
                ledger.append(dict(**row, status="identical ligand graph"))
                continue
            if len(Chem.GetMolFrags(query)) != 1 or len(Chem.GetMolFrags(donor)) != 1:
                ledger.append(dict(**row, status="disconnected ligand graph"))
                continue
            query = Chem.AddHs(Chem.MolFromSmiles(smiles))
            params = AllChem.ETKDGv3()
            params.randomSeed, params.numThreads, params.maxIterations = 17, 1, 250
            if AllChem.EmbedMolecule(query, params):
                params.useRandomCoords = True
                if AllChem.EmbedMolecule(query, params):
                    raise ValueError("embedding failed")
            destination = args.output / "inputs" / key
            destination.mkdir(parents=True, exist_ok=True)
            Chem.MolToMolFile(Chem.RemoveHs(query), str(destination / "query.sdf"))
            points = np.array([list(donor.GetConformer().GetAtomPosition(atom.GetIdx()))
                               for atom in donor.GetAtoms() if atom.GetAtomicNum() > 1])
            low, high = points.min(0), points.max(0)
            (destination / "box.json").write_text(json.dumps([((low + high) / 2).tolist(),
                                                              np.maximum(20., high - low + 8.).tolist()]))
            (destination / "protein.pdb").write_bytes(rec.read_bytes())
            (destination / "site.sdf").write_bytes(marker.read_bytes())
            answer = args.output / "answers" / key
            answer.mkdir(parents=True, exist_ok=True)
            (answer / "truth.sdf").write_bytes(lig.read_bytes())
        except (ValueError, RuntimeError, AttributeError) as error:
            status = f"preparation failed: {error}"
        roster.append(dict(**row, status=status))
        ledger.append(roster[-1])
    if len(roster) != selection["desired_cases"]:
        raise ValueError("Too few eligible cases after graph screening")
    for filename, rows in (("roster.csv", roster), ("ledger.csv", ledger)):
        with (args.output / filename).open("w") as stream:
            writer = csv.DictWriter(stream, (*FIELDS, "status"), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(cases=len(roster), prepared=sum(row["status"] == "included" for row in roster),
                          pockets=len({row["pocket"] for row in roster}), roster_sha256=digest(args.output / "roster.csv"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    selector = commands.add_parser("select")
    selector.add_argument("--pairs", type=Path, required=True)
    selector.add_argument("--frontier", type=Path, default=Path("build/frontier"))
    selector.add_argument("--original", type=Path, default=Path("benchmarks/cpu/subset.csv"))
    selector.add_argument("--count", type=int, default=178)
    selector.add_argument("--output", type=Path, required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--archive", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "select":
        select(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
