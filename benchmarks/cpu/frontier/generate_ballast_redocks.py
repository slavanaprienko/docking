"""Create native search shortlists for box-only training on external redocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import hashlib
import json

import gemmi
import numpy as np

from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import precision, quay
from docking.refine.choice import _native
from docking.refine.choice._environment import AtomEnvironment
from train_quay import binary, blocked, corpus, independent_ligand, ligand_info, model_path, native_path, ranker, root


OUTPUT = root / "ballast-redocks"
OUTPUT.mkdir(exist_ok=True)


def run(key):
    destination = OUTPUT / f"{key}.npz"
    if destination.exists():
        return key, "cached"
    assert key[:4] not in blocked
    try:
        directory = corpus / key
        original = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(directory / "ligand.cif")).sole_block())[0])
        reference, elements = ligand_info(key)
        with np.load(directory / "coordinates.npz") as data:
            name_index = {name: i for i, name in enumerate(data["ccd_names"])}
        ids = [name_index[atom.GetProp("ccd_name")] for atom in original.GetAtoms()]
        reference = reference[ids]
        elements = elements[ids]
        assert np.array_equal(elements, [atom.GetAtomicNum() for atom in original.GetAtoms()])
        ligand = independent_ligand(key, original)
        if ligand is None:
            return key, "embedding"
        receptor = directory / "receptor.cif"
        # Training complexes supply a known pocket box, while the starting
        # conformer and native search are independent of the crystal coordinates.
        low, high = reference.min(0), reference.max(0)
        budget = "full" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 5 == 0 else "quarter"
        pool = predict(binary, receptor, ligand, (low + high) / 2, np.maximum(20, high - low + 8),
                       seed=17, ranker=ranker, budget=budget)
        result = precision.predict(receptor, ligand, pool, model_path, native_path, threads=1)
        if len(result.xyz) != 9 or result.diagnostics.get("fallback") is not None:
            return key, "small"
        names = tuple(pool["ccd_names"])
        expected = tuple(f"{atom.GetSymbol().upper()}{i + 1}" for i, atom in enumerate(original.GetAtoms()))
        if names != expected:
            raise ValueError("Independent conformer changed ligand atom order")
        native = precision.library(native_path)
        mat = precision.physics.encode(receptor, ligand, names, result.xyz, native=native).matrix()
        features = quay.shortlist_features(result.xyz, elements, result.input_energy, mat,
                                           np.asarray(result.diagnostics["atom_adjustment"]),
                                           np.asarray(result.diagnostics["displacement_A"]))
        environment = AtomEnvironment.from_files(receptor, ligand)
        atom = _native.transform(_native.kernels(native), environment, result.xyz, names, 1)
        edges = environment.ligand.edges
        if not np.isfinite(atom).all() or np.max(np.abs(atom)) >= 64000:
            raise ValueError("Invalid local atom-environment features")
        rmsd = np.full(len(result.xyz), np.inf)
        # The experimentally observed coordinates enter only here, as labels.
        for match in original.GetSubstructMatches(original, uniquify=False, useChirality=True, maxMatches=128):
            delta = result.xyz - reference[np.asarray(match)]
            rmsd = np.minimum(rmsd, np.sqrt(np.square(delta).sum(2).mean(1)))
        family = json.loads((directory / "preparation.json").read_text())["accession"].split("-")[0]
        partial = destination.with_suffix(".tmp.npz")
        np.savez_compressed(partial, atom_environment=atom.astype(np.float16), edges=edges,
                            short_box=features, shortlist_rmsd=rmsd.astype(np.float32), family=family,
                            budget=budget)
        partial.replace(destination)
        return key, "ok", budget, int(rmsd[0] <= 2), int(rmsd.min() <= 2)
    except Exception as error:
        return key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in corpus.iterdir():
        if path.name[:4] in blocked or not (path / "preparation.json").is_file():
            continue
        family = json.loads((path / "preparation.json").read_text())["accession"].split("-")[0]
        groups[family].append(path.name)
    for keys in groups.values():
        keys.sort(key=lambda key: hashlib.sha256(("box-redock-17" + key).encode()).digest())
    # Interleave accessions so early checkpoints cover many targets.
    families = sorted(groups, key=lambda family: hashlib.sha256(family.encode()).digest())
    roster = [groups[family][i] for i in range(max(map(len, groups.values())))
              for family in families if i < len(groups[family])]
    roster = roster[args.offset:args.offset + args.limit] if args.limit else roster[args.offset:]
    print("redocking", len(roster), "complexes", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, roster, chunksize=2):
            print(*result, flush=True)
