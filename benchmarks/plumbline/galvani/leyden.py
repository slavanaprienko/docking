"""Leyden reproduces the fixed AMBER and oriented H equation for one query.

The two commands separate the receptor-only calculation from the docking
request. Keep all files in a prepared folder together. Search sees the
source receptor. The extra atom fields enter after nomination.
"""

from argparse import ArgumentParser
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from shutil import copyfileobj, which
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.pareto.stage import sha
from benchmarks.plumbline.waterline import SEARCH
from docking.inputs import receptor_input
from docking.plumbline.engine import BINARY, Input
from docking.refine._prepared import reuse_receptor
from . import bank, charges, native, predict, prepare, reservoir, sample


HERE = Path(__file__).parent
WEIGHTS = HERE.parent / "weights"
MODEL = "recalibrated_network"
SCHEMA = "galvani-fixed-1"


@contextmanager
def new_folder(path):
    if path.exists():
        raise FileExistsError("Choose a new output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / "out"
        output.mkdir()
        yield output
        if path.exists():
            raise FileExistsError("Output appeared while the calculation was running")
        output.rename(path)


def record(folder, data):
    (folder / "report.json").write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def build(receptor, destination, amber, reduce="reduce", *, chain=None):
    """Compute fixed partial charges and oriented H without a pKa calculation."""
    start = perf_counter()
    binary = which(str(reduce))
    if binary is None:
        raise FileNotFoundError("Provide the Reduce executable with --reduce")
    if sha(amber) != charges.AMBER99:
        raise ValueError("Expected AMBER.DAT from PDB2PQR 3.8.0")
    original = sha(receptor)
    compressed = receptor.suffix.lower() == ".gz"
    suffix = (Path(receptor.stem) if compressed else receptor).suffix.lower()
    if suffix == ".ent":
        suffix = ".pdb"
    if suffix not in (".cif", ".pdb", ".mmcif"):
        raise ValueError("Expected a PDB or mmCIF receptor")
    with new_folder(destination) as out:
        path = out / ("receptor" + suffix)
        with (
            (gzip.open if compressed else open)(receptor, "rb") as src,
            path.open("wb") as dst,
        ):
            copyfileobj(src, dst)
        source = sha(path)
        if sha(receptor) != original or (not compressed and source != original):
            raise ValueError("Source changed while preparing the receptor")
        label = None
        if chain is not None:
            with TemporaryDirectory() as work:
                _, label = receptor_input(path, Path(work), chain)
        pdb, _, model, skipped = prepare.identity(path, label)
        atoms = prepare.parse_atoms(pdb)
        order = {k: i for i, k in enumerate(prepare.residues(atoms))}
        oriented = prepare.hydrogens(pdb, atoms, order, binary, "orient")
        protein = bank.Protein(
            prepare.digest(pdb.encode()),
            atoms,
            {"orient": oriented},
            {k: "unused" for k in ("pka", "build", "flip")},
        )
        env, info = reservoir.representation(protein, amber)
        if "oriented_h" not in env or bool(env["available"]):
            raise ValueError("Unexpected hydrogen or charge calculation")
        fields = out / "fields.npz"
        np.savez_compressed(fields, **env)
        record(
            out,
            dict(
                schema=SCHEMA,
                file=path.name,
                receptor=source,
                chain=chain,
                label_chain=label,
                canonical=protein.key,
                fields=sha(fields),
                amber=charges.AMBER99,
                reduce=sha(Path(binary)),
                protein_model=model,
                excluded_groups=skipped,
                residues=len(order),
                polar_h=len(env["oriented_h"]),
                incomplete=info["incomplete"],
                seconds=round(perf_counter() - start, 6),
            ),
        )


def read_cache(folder):
    stamp = json.loads((folder / "report.json").read_text())
    if (
        stamp.get("schema") != SCHEMA
        or stamp["file"] not in ("receptor.cif", "receptor.pdb", "receptor.mmcif")
        or stamp["amber"] != charges.AMBER99
    ):
        raise ValueError("Expected the fixed-charge receptor cache")
    fields = folder / "fields.npz"
    path = folder / stamp["file"]
    if sha(path) != stamp["receptor"] or sha(fields) != stamp["fields"]:
        raise ValueError("The source receptor or cached fields have changed")
    with np.load(fields, allow_pickle=False) as data:
        return path, dict(data), stamp


def equation():
    """Use only the archived weights. Training pairs are never needed."""
    data = HERE / "evidence"
    report = json.loads((data / "validation.json").read_bytes())
    path = data / "models.json"
    if sha(path) != report["fitted"]:
        raise ValueError("Different calibration")
    fitted = json.loads(path.read_bytes())
    source = fitted["spec"]["source"]
    weights = native.models(WEIGHTS)
    order = tuple(weights["lugsail"].weights)
    if (
        tuple(source["contact"]) != order
        or any(source[k] != v for k, v in SEARCH.items())
        or source["weights"] != {k: sha(WEIGHTS / (k + ".json")) for k in weights}
    ):
        raise ValueError("Search or model differs from the calibration")
    eq = predict.compile_equations(fitted["models"], order)[MODEL]
    return eq, weights, report["fitted"], source["search"]


def dock(folder, ligand, center, size, destination):
    start = perf_counter()
    receptor, env, stamp = read_cache(folder)
    eq, weights, calibration, binary = equation()
    if not BINARY.is_file():
        raise FileNotFoundError("Build docking-pose-archive before docking")
    graph_input = sha(ligand)
    with new_folder(destination) as out, TemporaryDirectory() as work, reuse_receptor():
        case = Input.prepare(
            receptor,
            ligand,
            center,
            size,
            Path(work),
            stamp.get("chain"),
            cofactors=True,
        )
        pool = case.search(**SEARCH, force=weights["force"])
        wall = case.obstacles.penalty(case.graph, pool["poses_A"])
        arrays = sample.design(case, pool, weights, env, wall)
        decisions = predict.vote(
            case.graph, arrays, {MODEL: eq}, methods=("meridian", MODEL)
        )
        index, point, failed = decisions[MODEL]
        if failed:
            raise ValueError("Required protein fields were missing")
        result = out / "pose.sdf"
        adjusted = case.write(result, point[None], [0], guard=True, strain_guard=True)
        if sha(receptor) != stamp["receptor"] or sha(ligand) != graph_input:
            raise ValueError("An input changed during docking")
        record(
            out,
            dict(
                model=MODEL,
                parameters=521,
                calibration=calibration,
                receptor=stamp["receptor"],
                fields=stamp["fields"],
                ligand=graph_input,
                box=[list(center), list(size)],
                search=SEARCH,
                binary=sha(BINARY),
                same_binary_as_study=sha(BINARY) == binary,
                candidates=len(pool["poses_A"]),
                nominees=len(arrays["ids"]),
                selected=int(index),
                strain_adjustment=bool(adjusted),
                ligand_charge_fallback=bool(arrays["ligand_fallback"]),
                output=sha(result),
                seconds=round(perf_counter() - start, 6),
            ),
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Cache fixed charges and optimized H")
    p.add_argument("receptor", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--amber", type=Path, required=True)
    p.add_argument("--reduce", default="reduce")
    p = commands.add_parser("dock", help="Dock one molecule using a cached receptor")
    p.add_argument("prepared", type=Path)
    p.add_argument("ligand", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--center", nargs=3, type=float, required=True)
    p.add_argument("--size", nargs=3, type=float, required=True)
    a = parser.parse_args()
    if a.command == "prepare":
        build(a.receptor, a.destination, a.amber, a.reduce)
    else:
        dock(a.prepared, a.ligand, a.center, a.size, a.destination)
