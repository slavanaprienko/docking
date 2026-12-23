"""Select independent native-environment winners from saved search shortlists and their union."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import flotilla, precision
from docking.refine.choice._site_inputs import Receptor


ROOT = Path("build/frontier")
NATIVE = Path("build/libdocking-rigid.dylib").resolve()


def read_arms(arms):
    parsed = {}
    for option in arms:
        label, separator, path = option.partition("=")
        directory, alias, filename = path.rpartition(":")
        if not alias:
            directory, filename = path, label
        if (not separator or not directory or label == "union" or label in parsed
                or not re.fullmatch(r"[A-Za-z0-9_-]+", label)
                or not re.fullmatch(r"[A-Za-z0-9_-]+", filename)):
            raise ValueError("Use a unique --arm LABEL=DIRECTORY[:FILE_STEM] for each arm")
        parsed[label] = (Path(directory).resolve(), filename)
    if len(parsed) < 2:
        raise ValueError("Flotilla requires at least two saved shortlist arms")
    return parsed


def read_unions(options, arms):
    unions = {}
    for option in options:
        name, separator, members = option.partition("=")
        labels = members.split(",")
        if (not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in arms
                or name == "union" or name in unions or len(labels) < 2
                or len(set(labels)) != len(labels) or any(label not in arms for label in labels)):
            raise ValueError("Use --union NAME=ARM,ARM with a unique name and at least two distinct existing arms")
        unions[name] = labels
    return unions


def read_gate(path, model):
    receipt = json.loads(path.read_text())
    if (receipt.get("version") != 1 or receipt.get("scale_floor") != flotilla.GATE_SCALE_FLOOR
            or receipt.get("model_sha256") != hashlib.sha256(model.read_bytes()).hexdigest()):
        raise ValueError("Flotilla gate does not match the ranking model and score schema")
    rules = receipt["rules"]
    for mode in ("site", "box"):
        rule = rules[mode]
        threshold = rule["threshold"]
        if (rule["metric"] not in ("absolute", "standardized")
                or threshold is not None and (type(threshold) not in (int, float)
                                               or not np.isfinite(threshold) or threshold < 0)):
            raise ValueError(f"Invalid Flotilla gate threshold for {mode}")
    return rules


def read_incumbent(arms, label, panel, key, ids):
    root, filename = arms[label]
    receipt = json.loads((root / panel / key / "result.json").read_text())
    if receipt.get("status") != 0:
        raise ValueError("Incumbent search did not finish successfully")
    arm = receipt[filename]
    rank = arm.get("selections", {}).get("ballast", arm.get("chosen"))
    if (type(rank) is not int or not 1 <= rank <= len(ids)
            or "chosen" in arm and arm["chosen"] != rank):
        raise ValueError("Incumbent receipt does not identify a valid Ballast shortlist index")
    return int(ids[rank - 1]), rank


def read_shortlists(arms, panel, key, graph):
    molecules, coordinates, rows = [], [], {}
    unique = {}
    for label, (root, filename) in arms.items():
        path = root / panel / key / "shortlist" / f"{filename}.sdf"
        ids = []
        for molecule in Chem.SDMolSupplier(str(path)):
            if molecule is None:
                raise ValueError(f"Unreadable molecule in {path}")
            match = molecule.GetSubstructMatch(graph, useChirality=True)
            if len(match) != graph.GetNumAtoms() or molecule.GetNumAtoms() != graph.GetNumAtoms():
                raise ValueError(f"Saved pose changed the query ligand graph in {path}")
            mol = Chem.RenumberAtoms(molecule, list(match))
            xyz = np.ascontiguousarray(mol.GetConformer().GetPositions(), dtype=np.float64)
            if not np.isfinite(xyz).all():
                raise ValueError(f"Nonfinite coordinates in {path}")
            # Shared exact poses receive a single score. Normalize signed zero
            # so the same XYZ geometry has the same union identity.
            xyz[xyz == 0.] = 0.
            identity = xyz.tobytes()
            if identity not in unique:
                unique[identity] = len(molecules)
                molecules.append(mol)
                coordinates.append(xyz)
            ids.append(unique[identity])
        if not ids:
            raise ValueError(f"Empty shortlist {path}")
        rows[label] = np.asarray(ids, dtype=np.intp)
    return molecules, np.stack(coordinates), rows


def run(request):
    row, arms, unions, gate, incumbent_arm, model, native_path, root, output = request
    panel, key = row["panel"], row["key"]
    source = root / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        elements = np.asarray([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        marker, marker_elements = None, None
        if row["site"]:
            with np.load(source / "marker.npz") as data:
                marker, marker_elements = data["points"], data["elements"]
        molecules, xyz, rows = read_shortlists(arms, panel, key, graph)
        if gate is not None:
            incumbent, incumbent_rank = read_incumbent(arms, incumbent_arm, panel, key, rows[incumbent_arm])
        native = precision.library(native_path)
        values = flotilla.features(receptor, ligand, names, xyz, native=native, elements=elements,
                                   marker=marker, marker_elements=marker_elements)
        score = flotilla.predict(model, values)
        # The shared Fender writer imports PyTorch, which can initialize a
        # different OpenMP runtime on macOS. Load LightGBM before the writer.
        from synthesize import placed, write_and_correct
        import torch

        torch.set_num_threads(1)
        for label, members in unions.items():
            rows[label] = np.unique(np.concatenate([rows[member] for member in members]))
        rows["union"] = np.arange(len(xyz))
        rec = Receptor.from_cif(receptor)
        chosen, written = {}, {}

        def write(index, name):
            if index in written:
                for suffix in ("", "-fender"):
                    (destination / f"{name}{suffix}.sdf").write_bytes(
                        (destination / f"{written[index]}{suffix}.sdf").read_bytes())
            else:
                write_and_correct(placed(molecules[index], xyz[index]), graph, rec, destination, name)
                written[index] = name

        for label, ids in rows.items():
            rank = flotilla.choose(values[ids], score[ids], xyz[ids])
            index = int(ids[rank])
            write(index, label + "-flotilla")
            chosen[label] = dict(rank=rank + 1, union_index=index, score=float(score[index]), count=len(ids))
        for name, members in {**unions, "union": list(arms)}.items():
            winning_index = chosen[name]["union_index"]
            chosen[name]["sources"] = {label: (np.flatnonzero(rows[label] == winning_index) + 1).tolist()
                                        for label in members if winning_index in rows[label]}
        result = dict(status=0, selections=chosen)
        if gate is not None:
            mode = "site" if row["site"] else "box"
            rule = gate[mode]
            gated = {}
            for label, ids in rows.items():
                candidate = chosen[label]["union_index"]
                margins = flotilla.gate_margins(score, incumbent, candidate, ids)
                replace = candidate != incumbent and flotilla.gate_accepts(rule, margins)
                index = candidate if replace else incumbent
                write(index, label + "-flotilla-gated")
                rank = np.flatnonzero(ids == index)
                gated[label] = dict(union_index=index, rank=int(rank[0]) + 1 if len(rank) else None,
                                    candidate_index=candidate, replaced=replace, margins=margins,
                                    score=float(score[index]))
            result.update(incumbent=dict(arm=incumbent_arm, rank=incumbent_rank, union_index=incumbent,
                                         score=float(score[incumbent])), gate_rule=rule, gated=gated)
        result["seconds"] = time.perf_counter() - start
        receipt.write_text(json.dumps(result))
        return panel, key, "ok", {label: info["rank"] for label, info in chosen.items()}
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True, metavar="LABEL=DIRECTORY[:FILE_STEM]")
    parser.add_argument("--union", action="append", default=[], metavar="NAME=ARM,ARM")
    parser.add_argument("--gate", type=Path, help="Use a calibrated external-family confidence gate")
    parser.add_argument("--incumbent-arm", default="control", help="Arm whose Ballast choice is the incumbent")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "synthesis-flotilla")
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--panels", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    try:
        arms = read_arms(args.arm)
        unions = read_unions(args.union, arms)
        gate = read_gate(args.gate, args.model) if args.gate is not None else None
        if gate is not None and args.incumbent_arm not in arms:
            raise ValueError("Incumbent arm must be among the supplied search arms")
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    if not 1 <= args.workers <= 256 or args.limit < 0:
        parser.error("Invalid worker or case limit")
    roster = args.roster or (next(iter(arms.values()))[0] / "roster.json")
    rows = json.loads(roster.read_text())
    if args.panels:
        rows = [row for row in rows if row["panel"] in args.panels]
    rows.sort(key=lambda row: hashlib.sha256(("flotilla-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    metadata = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                    arms={label: [str(directory), filename] for label, (directory, filename) in arms.items()},
                    unions=unions,
                    root=str(args.root.resolve()), native=str(args.native.resolve()))
    if gate is not None:
        metadata.update(gate_sha256=hashlib.sha256(args.gate.read_bytes()).hexdigest(), incumbent_arm=args.incumbent_arm)
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Existing Flotilla output was created with different inputs")
    manifest.write_text(json.dumps(metadata, indent=2))
    (args.output / "roster.json").write_text(json.dumps(rows))
    (args.output / "finished").unlink(missing_ok=True)
    requests = [(row, arms, unions, gate, args.incumbent_arm, args.model.resolve(), args.native.resolve(),
                 args.root.resolve(), args.output.resolve())
                for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
