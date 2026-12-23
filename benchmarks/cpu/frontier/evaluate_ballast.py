"""Select among saved poses using only the prepared receptor, ligand and site."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os

import gemmi
import numpy as np
from rdkit import Chem
import torch

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, binnacle, precision, quay


ROOT = Path("build/frontier")
INPUT = ROOT / "allowed"
CACHE = ROOT / "ballast-features"
NATIVE = Path("build/libdocking-rigid.dylib").resolve()


def prepare(row, kind):
    directory = INPUT / row["panel"] / row["key"]
    folder = directory if kind == "full" else directory / "released"
    cache = CACHE / row["panel"] / row["key"] / f"{kind}.npz"
    if cache.exists():
        with np.load(cache) as data:
            return dict(data)
    if not (folder / "poses.sdf").is_file():
        return None
    receptor, ligand = directory / "receptor.cif", directory / "ligand.cif"
    graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
    names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
    elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
    molecules = list(Chem.SDMolSupplier(str(folder / "poses.sdf")))
    if not molecules or any(mol is None for mol in molecules):
        raise ValueError("Invalid saved SDF")
    positions = []
    for molecule in molecules:
        match = molecule.GetSubstructMatch(graph, useChirality=True)
        if len(match) != len(names) or molecule.GetNumAtoms() != len(names):
            raise ValueError("Saved pose has a different ligand graph")
        positions.append(molecule.GetConformer().GetPositions()[np.asarray(match)])
    xyz = np.stack(positions)
    ranking = json.loads((folder / "ranking.jsonl").read_text().splitlines()[0])
    energy = np.asarray(ranking["original_energy"])
    if len(energy) != len(xyz):
        raise ValueError("Saved energies and poses have different counts")
    native = precision.library(NATIVE)
    atom, edges = binnacle.atom_features(receptor, ligand, names, xyz, native=native)
    interactions = precision.physics.encode(receptor, ligand, names, xyz, native=native).matrix()
    atom_shift = np.asarray(ranking.get("atom_adjustment", np.zeros(len(xyz))))
    movement = np.asarray(ranking.get("displacement_A", np.zeros(len(xyz))))
    marker, marker_elements = None, None
    if row["site"]:
        with np.load(directory / "marker.npz") as data:
            marker, marker_elements = data["points"], data["elements"]
    features = quay.shortlist_features(xyz, elements, energy, interactions,
                                       atom_shift, movement, marker, marker_elements)
    result = dict(atom_features=atom.astype(np.float16), edges=edges, features=features)
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".tmp.npz")
    np.savez_compressed(partial, **result)
    partial.replace(cache)
    return result


def run(request):
    row, model, output = request
    torch.set_num_threads(1)
    panel, key = row["panel"], row["key"]
    target = output / panel / key / "selection.json"
    if target.exists():
        return panel, key, "cached"
    target.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for kind in ("full", "released"):
        try:
            data = prepare(row, kind)
            if data is None:
                continue
            if len(data["features"]) == 1:
                picked = 0
            else:
                picked = ballast.choose(model, data["atom_features"], data["edges"],
                                         data["features"], site=row["site"])
            result[kind] = dict(rank=picked + 1)
        except Exception as error:
            result[kind] = dict(error=repr(error))
    target.write_text(json.dumps(result))
    return panel, key, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = json.loads((INPUT / "roster.json").read_text())
    rows.sort(key=lambda row: hashlib.sha256(("ballast-eval-17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    output = ROOT / ("ballast-eval" + args.suffix)
    requests = [(row, args.model, output) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
