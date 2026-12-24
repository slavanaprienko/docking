"""Prepare frozen extension inputs for research search without evaluator data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph, ligand_records, prepare_record, receptor_input
from docking.site import site_box, site_coordinates


PANELS = ("posex", "wierbowski", "tide")
INPUTS = ("protein.pdb", "query.sdf", "site.sdf", "box.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_roster(panel, root):
    if (root / "answers").exists():
        raise ValueError(f"Use an inference-only directory for {panel}")
    with (root / "roster.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    keys = set()
    for row in rows:
        key = row["target"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in keys:
            raise ValueError(f"Invalid or duplicate extension target {key!r}")
        keys.add(key)
        cohort = row.get("cohort")
        if panel == "posex" and cohort not in ("human", "nonhuman"):
            raise ValueError(f"Invalid PoseX cohort {cohort!r}")
        name = f"posex-{cohort}" if panel == "posex" else panel
        source = root / "inputs" / key
        files = {filename: digest(source / filename) for filename in INPUTS if (source / filename).is_file()}
        # All three extension protocols are occupied-site cross-docks. A
        # missing marker must not silently change a case to box-only docking.
        occupied = row.get("site", "1").strip().lower() not in ("0", "false", "apo")
        yield dict(panel=name, key=key, source_panel=panel, site=occupied,
                   original_status=row["status"], source_row=row, source_sha256=files)


def box(path):
    center, size = json.loads(path.read_text())
    if (len(center) != 3 or len(size) != 3 or not all(math.isfinite(float(v)) for v in [*center, *size])
            or any(float(value) <= 0 for value in size)):
        raise ValueError("Invalid frozen box")
    return list(map(float, center)), list(map(float, size))


def prepare_one(request):
    row, source, output = request
    target = output / "allowed" / row["panel"] / row["key"]
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = output / "preparation" / row["panel"] / (row["key"] + ".json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if receipt.is_file():
        old = json.loads(receipt.read_text())
        if old["source_sha256"] != row["source_sha256"] or old["original_status"] != row["original_status"]:
            raise ValueError("Existing preparation belongs to different input files")
        if old["status"] == "included" and any(digest(target / name) != value for name, value in old["prepared_sha256"].items()):
            raise ValueError("Existing prepared input checksum differs")
        return old
    if target.exists():
        index = 1
        abandoned = receipt.parent / f"{row['key']}.interrupted-{index}"
        while abandoned.exists():
            index += 1
            abandoned = receipt.parent / f"{row['key']}.interrupted-{index}"
        target.rename(abandoned)
    result = dict(row, status="preparation_failed", center=None, size=None, error=None)
    start = time.perf_counter()
    try:
        if row["original_status"] != "included":
            raise ValueError(f"Original frozen status: {row['original_status']}")
        for name, expected in row["source_sha256"].items():
            if digest(source / name) != expected:
                raise ValueError(f"Frozen input changed: {name}")
        if row["site"]:
            center, size = site_box(source / "site.sdf")
            points, elements = site_coordinates(source / "site.sdf", with_elements=True)
        else:
            center, size = box(source / "box.json")
        with TemporaryDirectory(dir=target.parent, prefix=".prepare-") as work:
            work = Path(work)
            receptor, chain = receptor_input(source / "protein.pdb", work, None)
            if chain is not None:
                raise ValueError("Unexpected explicit chain in frozen input preparation")
            records = list(ligand_records(source / "query.sdf"))
            if len(records) != 1 or records[0].error:
                raise ValueError(records[0].error if len(records) == 1 else "Expected one independent query record")
            ligand, method = prepare_record(records[0], work, 1, False, "auto")
            graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
            if graph.GetNumConformers() != 1 or not np.isfinite(graph.GetConformer().GetPositions()).all():
                raise ValueError("Prepared query lacks finite CCD coordinates")
            rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
            prepared = work / "output"
            prepared.mkdir()
            shutil.copyfile(receptor, prepared / "receptor.cif")
            shutil.copyfile(ligand, prepared / "ligand.cif")
            with Chem.SDWriter(str(prepared / "poses.sdf")) as writer:
                writer.write(graph)
            if row["site"]:
                np.savez_compressed(prepared / "marker.npz", points=np.asarray(points), elements=np.asarray(elements))
            hashes = {path.name: digest(path) for path in prepared.iterdir()}
            prepared.rename(target)
        result.update(status="included", center=center, size=size, rotors=rotors,
                      preparation=method, prepared_sha256=hashes)
    except (ValueError, RuntimeError, KeyError, IndexError, OSError, TypeError) as error:
        result["error"] = str(error)
    result["preparation_seconds"] = time.perf_counter() - start
    atomic_json(receipt, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="append", required=True, metavar="NAME=ROOT")
    parser.add_argument("--output", type=Path, required=True, help="Separate frontier root, never the original benchmark root")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Use at least one worker")
    roots = {}
    for value in args.panel:
        label, separator, path = value.partition("=")
        if not separator or label not in PANELS or label in roots:
            parser.error("Use distinct posex, wierbowski or tide panel roots")
        roots[label] = Path(path).resolve()
    output = args.output.resolve()
    if any(output == root or output in root.parents or root in output.parents for root in roots.values()):
        parser.error("Use a separate research output outside the frozen inputs")
    rows = [row for label, root in roots.items() for row in read_roster(label, root)]
    if not rows:
        parser.error("No frozen extension cases")
    plan = dict(format="frontier-extension-v1", source_rosters={name: digest(root / "roster.csv") for name, root in roots.items()}, rows=rows)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "preparation-plan.json"
    if path.is_file() and json.loads(path.read_text()) != plan:
        parser.error("Existing research root belongs to a different frozen preparation plan")
    if not path.exists() and any(output.iterdir()):
        parser.error("Choose an empty research output directory")
    atomic_json(path, plan)
    (output / "allowed").mkdir(exist_ok=True)
    requests = [(row, roots[row["source_panel"]] / "inputs" / row["key"], output) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(prepare_one, requests, chunksize=1))
    # Preserve unsuccessful preparation rows in each consumer's roster.
    for path in (output / "allowed/roster.json", output / "keel-boxes.json", output / "tessera-boxes.json"):
        atomic_json(path, results)
    print(json.dumps(dict(requested=len(results), included=sum(row["status"] == "included" for row in results))))


if __name__ == "__main__":
    main()
