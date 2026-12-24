"""Score extension receipts on the isolated evaluator and export CPU outcomes."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cpu.extension.pdbqt import predicted_molecule
from benchmarks.cpu.extension.run import atomic_json, digest, predicted_path, read_roster
from benchmarks.cpu.launch import METHODS


HERE = Path(__file__).resolve().parents[1]
with (HERE.parent / "independent/outcomes.csv").open() as stream:
    FLAGS = tuple(next(csv.reader(stream))[6:])
if len(FLAGS) != 20:
    raise RuntimeError("Unexpected CPU physical-check schema")
FIELDS = ("panel", "batch", "site", "case", "cpu", "engine", "status", "seconds",
          "rmsd_angstrom", "within_2A", "valid_top1", "evaluation_error", *FLAGS)


def posex_query_graph(query_path, predicted_path):
    """Original PoseX classic-control mapping: atomic numbers and connectivity."""
    from rdkit import Chem

    def graph(molecule):
        builder = Chem.RWMol()
        for atom in molecule.GetAtoms():
            builder.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        for bond in molecule.GetBonds():
            builder.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
        return builder.GetMol()

    query = Chem.SDMolSupplier(str(query_path))[0]
    prediction = Chem.SDMolSupplier(str(predicted_path), sanitize=False, removeHs=False)[0]
    if query is None or prediction is None:
        raise ValueError("Unreadable PoseX query or first prediction")
    prediction = Chem.RemoveHs(prediction, sanitize=False)
    if prediction.GetNumAtoms() != query.GetNumAtoms() or prediction.GetNumBonds() != query.GetNumBonds():
        raise ValueError("PoseX prediction and query graph sizes differ")
    match = graph(prediction).GetSubstructMatch(graph(query))
    if len(match) != query.GetNumAtoms():
        raise ValueError("PoseX prediction cannot be mapped to the query graph")
    for i, j in enumerate(match):
        query.GetConformer().SetAtomPosition(i, prediction.GetConformer().GetAtomPosition(j))
    return query


def first_pose(source, directory, *, pdbqt=None, posex=False):
    """Read the first reported model, preserving the prepared PDBQT atom map."""
    from rdkit import Chem

    engine = directory.name
    path = predicted_path(directory, engine)
    if engine in ("vina", "qvina2"):
        if pdbqt is None:
            pdbqt = directory.parent.parent.parent / "pdbqt" / directory.parent.name
        return predicted_molecule(source / "query.sdf", pdbqt / "query.pdbqt", path)
    if posex:
        return posex_query_graph(source / "query.sdf", path)
    molecule = Chem.SDMolSupplier(str(path))[0]
    if molecule is None:
        raise ValueError("Unreadable first reported SDF pose")
    return molecule


def make_buster():
    from importlib.metadata import version
    from posebusters import PoseBusters
    from rdkit import rdBase

    if version("posebusters") != "0.4.4" or rdBase.rdkitVersion != "2024.09.1":
        raise ValueError("Use isolated PoseBusters 0.4.4 and RDKit 2024.09.1")
    buster = PoseBusters(config="redock", top_n=None, max_workers=0)
    buster.config["loading"]["mol_true"]["load_all"] = True
    config = json.dumps(buster.config, sort_keys=True, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    if hashlib.sha256((config + "\n").encode()).hexdigest() != "72e8ae64aab94a3d3c3ac533aca0fe93840e9837c22a599c9490b332c637c998":
        raise ValueError("PoseBusters configuration differs from the pinned CPU protocol")
    return buster


def score_one(source, directory, truth, pdbqt, buster):
    from rdkit import Chem
    import pandas as pd

    result = json.loads((directory / "result.json").read_text())
    if result["status"] != 0:
        return dict(joint=False, geometry=False, error="preparation" if result.get("stage") == "preparation" else "engine")
    try:
        predicted = predicted_path(directory, directory.name)
        if result.get("prediction_sha256") and digest(predicted) != result["prediction_sha256"]:
            raise ValueError("Prediction differs from inference receipt")
        molecule = first_pose(source, directory, pdbqt=pdbqt)
        molecule.SetProp("_Name", "")
        with TemporaryDirectory() as tmp:
            pred = Path(tmp) / "prediction.sdf"
            Chem.MolToMolFile(molecule, str(pred))
            record = dict(mol_pred=str(pred), mol_true=str(truth), mol_cond=str(source / "protein.pdb"))
            row = buster.bust_table(pd.DataFrame([record]), full_report=True).iloc[0]
            flags = {flag: bool(pd.notna(row[flag]) and row[flag]) for flag in FLAGS}
            rmsd = float(row.rmsd) if pd.notna(row.rmsd) and math.isfinite(float(row.rmsd)) else None
            geometry = rmsd is not None and 0 <= rmsd <= 2.
            return dict(rmsd=rmsd, geometry=geometry, joint=geometry and all(flags.values()), flags=flags)
    except Exception as error:
        return dict(joint=False, geometry=False, error=repr(error))


def site_type(panel, row, source):
    if panel == "Astex":
        return "occupied" if row.get("occupied") == "1" or (source / "site.sdf").exists() else "apo"
    if panel == "PoseBusters-v2":
        return "crystal-centered"
    return "independent"


def case_panel(panel, row):
    if panel == "PoseX-extension":
        cohort = row.get("cohort", "").strip().lower()
        if cohort not in ("human", "nonhuman"):
            raise ValueError(f"Invalid PoseX extension cohort for {row['target']}")
        return f"PoseX-extension-{cohort}"
    return panel


def export(rows, root, runs, methods, panel, batch, output):
    """Combine complete inference and isolated evaluator receipts."""
    outcomes = []
    missing = []
    for row in rows:
        key = row["target"]
        for engine in methods:
            directory = runs / "runs" / key / engine
            result_path, score_path = directory / "result.json", directory / "score.json"
            if not result_path.is_file() or not score_path.is_file():
                missing.append(f"{key}/{engine}")
                continue
            result, score = json.loads(result_path.read_text()), json.loads(score_path.read_text())
            if (result["target"], result["engine"]) != (key, engine):
                raise ValueError("Inference receipt identity differs")
            status = int(result["status"])
            flags = score.get("flags", score.get("pb_flags", {}))
            if flags and set(flags) != set(FLAGS):
                raise ValueError(f"Unexpected physical-check flags for {key}/{engine}")
            rmsd = score.get("rmsd")
            geometry = rmsd is not None and 0 <= rmsd <= 2.
            joint = geometry and len(flags) == len(FLAGS) and all(flags.values())
            if (status and joint) or ("joint" in score and bool(score["joint"]) != joint):
                raise ValueError(f"Inconsistent evaluator outcome for {key}/{engine}")
            kind = ("preparation_failure" if result.get("stage") == "preparation" else "engine_failure") if status else (
                "evaluation_failure" if score.get("error") else "")
            hardware = result.get("cpu_model", result.get("cpu"))
            if not isinstance(hardware, str) or not hardware.strip() or hardware.strip().isdigit():
                raise ValueError(f"Missing CPU hardware model for {key}/{engine}")
            cohort = case_panel(panel, row)
            outcomes.append(dict(panel=cohort, batch=batch, site=site_type(cohort, row, root / "inputs" / key),
                                 case=key, cpu=hardware, engine=engine, status=status,
                                 seconds=result["seconds"], rmsd_angstrom=rmsd,
                                 within_2A=int(geometry), valid_top1=int(joint), evaluation_error=kind,
                                 **{flag: int(flags[flag]) if flag in flags and flags[flag] is not None else ""
                                    for flag in FLAGS}))
    if missing:
        raise ValueError(f"Missing {len(missing)} inference/evaluation receipts, first: {missing[:8]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(outcomes, key=lambda row: (row["panel"], row["case"], row["engine"])))
    temporary.replace(output)
    return len(outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing frozen inference inputs and roster")
    parser.add_argument("--runs", type=Path, help="Directory containing runs/ and pdbqt/ (defaults to root)")
    parser.add_argument("--answers", type=Path, help="Isolated directory containing CASE/truth.sdf")
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "research-trim"), default=list(METHODS))
    parser.add_argument("--panel", required=True)
    parser.add_argument("--batch", default="extension")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-only", action="store_true", help="Export independently produced score.json receipts")
    mode.add_argument("--score-only", action="store_true", help="Write score receipts without exporting outcomes")
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--lane", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    runs = (args.runs or root).resolve()
    roster = args.roster or root / "roster.csv"
    rows = read_roster(roster)
    if not 0 <= args.lane < args.lanes:
        parser.error("Score lane must be within the lane count")
    if args.lanes > 1 and not args.score_only:
        parser.error("Use --score-only for parallel evaluation lanes, then --export-only to combine them")
    if not args.export_only:
        if args.answers is None:
            parser.error("An isolated answers directory is required for physical evaluation")
        buster = make_buster()
        for index, row in enumerate(rows):
            if index % args.lanes != args.lane:
                continue
            key = row["target"]
            source = root / "inputs" / key
            for engine in args.methods:
                directory = runs / "runs" / key / engine
                path = directory / "score.json"
                if path.is_file() or not (directory / "result.json").is_file():
                    continue
                result = score_one(source, directory, args.answers / key / "truth.sdf", runs / "pdbqt" / key, buster)
                atomic_json(path, result)
                print(key, engine, result.get("rmsd"), result["joint"], result.get("error", ""), flush=True)
    if args.score_only:
        return
    destination = args.output or runs / "outcomes.csv"
    count = export(rows, root, runs, args.methods, args.panel, args.batch, destination)
    print("exported", count, "CPU outcomes", destination)


if __name__ == "__main__":
    main()
