"""Check equivalent aromatic atom assignments on the saved CPU predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from gzip import GzipFile
from hashlib import sha256
from io import TextIOWrapper
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from benchmarks.pareto.nine import CHECK_SETTINGS, METHODS
from benchmarks.pareto.score import answer_dir, checked_prediction
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.pareto.study import finite, read, require

COLUMNS = ("panel", "case", "method", "pose", "rmsd_angstrom", "aromatic_rmsd_angstrom")


def distances(source, prediction, answer, context):
    """Keep the original reference selection and evaluate the same coordinates twice."""
    from docking_benchmarks.aromatic import aromatic_rmsd
    from docking_benchmarks.poses import first_pose, posex_frame
    from posebusters.modules.rmsd import check_rmsd
    from posebusters.tools.loading import safe_load_mol, safe_supply_mols
    from rdkit import Chem

    mol = first_pose(source, prediction, posex=context is not None, corrected=True)
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        if context is not None:
            pred, truth, _ = posex_frame(source, mol, directory, context)
        else:
            pred, truth = directory / "prediction.sdf", answer / source.name / "truth.sdf"
            mol.SetProp("_Name", "")
            Chem.MolToMolFile(mol, str(pred))
        options = dict(cleanup=False, sanitize=False, add_hs=False, assign_stereo=False, load_all=True)
        first = next(iter(safe_supply_mols(pred, indices=[0], **options)))
        true = safe_load_mol(path=truth, **options)
        raw = check_rmsd(first, true)["results"]["rmsd"]
        return finite(raw), finite(aromatic_rmsd(pred, truth))


def evaluate(opts, panel, rows):
    from docking_benchmarks.evaluate import references

    results = []
    answer = answer_dir(opts.benchmark, panel)
    with references(answer, panel, rows) as context:
        for row in rows:
            key = row["target"]
            source = opts.inputs / panel / "inputs" / key
            calls = json.loads((opts.study / "receipts" / panel / (key + ".json")).read_text())
            for code in opts.methods:
                path = opts.study / "predictions" / panel / code / (key + ".sdf")
                try:
                    block = checked_prediction(path, calls[code], code)
                    require(block, "Missing first pose in the registered comparison")
                    raw, alt = distances(source, path, answer, context)
                except Exception as error:
                    raise ValueError(f"Failed comparison for {panel}/{key}/{code}") from error
                results.append((panel, key, code, sha256(block.encode()).hexdigest(), raw, alt))
    return results


def read_distances(path, trim, cases, codes):
    """Bind the alternate RMSD to the original first pose and its standard RMSD."""
    result = {code: {} for code in codes}
    for row in read(path):
        require(tuple(row) == COLUMNS, "Unexpected aromatic audit layout")
        key, code = (row["panel"], row["case"]), row["method"]
        require(code in result and key in cases and key not in result[code], "Unpaired aromatic audit")
        old = trim[code][key]
        require(old.pose and row["pose"] == old.pose, "Different pose for the aromatic calculation")
        require(old.rmsd is not None and abs(finite(row["rmsd_angstrom"]) - old.rmsd) <= 1e-8,
                f"Different standard RMSD at {key}/{code}")
        result[code][key] = finite(row["aromatic_rmsd_angstrom"])
    require(all(items.keys() == cases.keys() for items in result.values()), "Incomplete aromatic audit")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("benchmark", "inputs", "study", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=4)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--methods", nargs="+", default=CHECK_SETTINGS)
    group.add_argument("--all-settings", dest="methods", action="store_const", const=METHODS,
                       help="Replay every Trim setting in the 30-configuration time study")
    args = p.parse_args()
    if not (args.study / "finished").is_file() or args.output.exists():
        p.error("Use completed measurements and a new output file")
    if args.workers < 1 or len(set(args.methods)) != len(args.methods):
        p.error("Provide distinct methods and a positive worker count")
    sys.path.insert(0, str(args.benchmark.resolve()))
    from docking_benchmarks.evaluate import validate_roster
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()  # Verify the independent scorer's environment.
    spec = json.loads((args.study / "study.json").read_text())
    require(set(args.methods) <= set(spec["treatments"]), "Unknown treatment")
    jobs, records = [], []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for panel in ("posex", "posex-added", *(k for k in PANELS if not k.startswith("posex"))):
            root = args.inputs / panel
            require(sha(root / "panel.json") == spec["panel_sha256"][panel], "Inputs changed")
            rows = validate_roster(root, panel)
            n = min(args.workers, len(rows))
            for i in range(n):
                jobs.append(pool.submit(evaluate, args, panel, rows[i::n]))
        for job in as_completed(jobs):
            records.extend(job.result())
            print("Measured", len(records), "first poses", flush=True)
    require(len(records) == 2772 * len(args.methods), "Missing primary cases")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream, GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as z:
        with TextIOWrapper(z, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(sorted(records))


if __name__ == "__main__":
    main()
