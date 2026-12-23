"""Generate complete independent native archives and cheap Sieve training features."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.ligand_preparation import write_ccd
from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import precision, rosette, sieve


ROOT = Path("build/frontier")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids(path):
    text = path.read_text()
    values = json.loads(text) if text.lstrip().startswith("[") else text.split()
    if any(not isinstance(value, str) or len(value) != 4 for value in values):
        raise ValueError(f"Expected a PDB endpoint list in {path}")
    return {value.upper() for value in values}


def identities(path):
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    return data["training"] + data["validation"]


def roster(paths, corpus, blocked, limit):
    groups, outcomes = defaultdict(list), Counter()
    unique = {pair for path in paths for pair in identities(path)}
    families = {}
    for pair in sorted(unique):
        query, donor = pair.split("__")
        if query[:4] in blocked or donor[:4] in blocked:
            outcomes["excluded_benchmark_endpoint"] += 1
            continue
        if query[:4] == donor[:4] or query.split("_", 1)[1] == donor.split("_", 1)[1]:
            outcomes["not_independent"] += 1
            continue
        for key in (query, donor):
            if key not in families:
                prepared = corpus / key / "preparation.json"
                families[key] = json.loads(prepared.read_text())["accession"].split("-")[0] if prepared.is_file() else None
        if not families[query] or families[query] != families[donor]:
            outcomes["missing_or_different_family"] += 1
            continue
        groups[families[query]].append(pair)
        outcomes["eligible"] += 1
    def key(value):
        return hashlib.sha256(("sieve-full-17/" + value).encode()).digest()
    for rows in groups.values():
        rows.sort(key=key)
    families = sorted(groups, key=key)
    ordered = [dict(pair=groups[family][index], family=family) for index in range(max(map(len, groups.values()), default=0))
               for family in families if index < len(groups[family])]
    return ordered[:limit] if limit else ordered, dict(outcomes)


def independent_ligand(graph, cache, key):
    """Regenerate query geometry from its molecular graph, as in Quay training."""
    path = cache / (key + ".cif")
    if path.is_file():
        return path
    molecule = Chem.AddHs(graph)
    molecule.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed, params.numThreads, params.maxIterations = 17, 1, 250
    if AllChem.EmbedMolecule(molecule, params):
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(molecule, params):
            raise ValueError("Independent conformer embedding failed")
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        AllChem.MMFFOptimizeMolecule(molecule, maxIters=200)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        prepared = write_ccd(molecule, Path(tmp), 1)
        prepared.replace(path)
    return path


def label_rmsd(xyz, reference, graph):
    """Symmetry-aware heavy-atom RMSD in the independently aligned donor frame."""
    matches = graph.GetSubstructMatches(graph, uniquify=False, useChirality=True, maxMatches=4096)
    if not matches or len(matches) == 4096:
        raise ValueError("Unresolved query automorphism enumeration")
    rmsd = np.full(len(xyz), np.inf)
    for match in matches:
        delta = xyz - reference[np.asarray(match)]
        rmsd = np.minimum(rmsd, np.sqrt(np.square(delta).sum(2).mean(1)))
    if not np.isfinite(rmsd).all():
        raise ValueError("Nonfinite external training label")
    return rmsd.astype(np.float32)


def generation(request):
    row, arm, args = request
    pair, family = row["pair"], row["family"]
    query, donor = pair.split("__")
    target = args.output / "archives" / (pair + "." + arm + ".npz")
    if target.is_file():
        return pair, arm, "cached"
    try:
        os.environ["DOCKING_CROSSDOCK_CORPUS"] = str(args.corpus)
        alignment = importlib.import_module("benchmarks.cpu.frontier.train_sextant")
        marker, marker_elements = alignment.ligand_info(donor)
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(args.corpus / query / "ligand.cif")).sole_block())[0])
        donor_graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(args.corpus / donor / "ligand.cif")).sole_block())[0])
        if Chem.MolToSmiles(graph) == Chem.MolToSmiles(donor_graph):
            raise ValueError("Independent donor and query graphs match")
        elements = np.asarray([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        ligand = independent_ligand(graph, args.output / "ligands", query)
        receptor = args.corpus / donor / "receptor.cif"
        low, high = marker.min(0), marker.max(0)
        center, size = (low + high) / 2, np.maximum(20, high - low + 8)
        with tempfile.TemporaryDirectory() as tmp:
            field = Path(tmp) / "marker.txt"
            if arm == "site":
                field.write_text("\n".join(" ".join(map(str, [*point, int(z)])) for point, z in zip(marker, marker_elements)) + "\n")
            pool = predict(args.binary, receptor, ligand, center, size, seed=17, ranker=args.ranker, timeout=args.timeout,
                           threads=1, budget="full", site_field=field if arm == "site" else None,
                           site_strength=1.6, site_extra=arm == "site")
        xyz, energy, evidence, preference, names, base, ranked = precision.validate(pool)
        expected = tuple(f"{atom.GetSymbol().upper()}{i + 1}" for i, atom in enumerate(graph.GetAtoms()))
        if tuple(names) != expected:
            raise ValueError("Independent conformer changed atom order")
        ordinary = precision.candidates(evidence, preference)
        prior = rosette.Rosette(marker, marker_elements).adjustment(xyz, elements) if arm == "site" else None
        features = sieve.features(xyz, elements, energy, evidence, preference, receptor, ligand, tuple(names),
                                  marker=marker if arm == "site" else None,
                                  marker_elements=marker_elements if arm == "site" else None, site_adjustment=prior)
        # Reference protein and ligand coordinates enter only the label path.
        aligned = alignment.aligned_marker(donor, query)
        if aligned is None:
            raise ValueError("External pair no longer satisfies local alignment")
        reference, ref_elements = aligned
        with np.load(args.corpus / query / "coordinates.npz") as data:
            lookup = {name: i for i, name in enumerate(data["ccd_names"])}
        indices = [lookup[atom.GetProp("ccd_name")] for atom in graph.GetAtoms()]
        if not np.array_equal(elements, ref_elements[indices]):
            raise ValueError("Aligned label atom elements differ")
        rmsd = label_rmsd(xyz, reference[indices], graph)
        partial = target.with_suffix(".partial.npz")
        np.savez_compressed(partial, **pool, features=features, rmsd=rmsd, ordinary=ordinary,
                            family=family, arm=arm, pair=pair, feature_version=sieve.VERSION)
        partial.replace(target)
        return pair, arm, "ok", len(xyz), int(rmsd[ordinary].min() <= 2), int(rmsd.min() <= 2)
    except Exception as error:
        return pair, arm, "failed", repr(error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, action="append", help="Frozen external Quay pair manifest(s)")
    parser.add_argument("--exclude", type=Path, required=True, action="append", help="New inference-panel endpoint lists")
    parser.add_argument("--corpus", type=Path, default=ROOT / "combined-corpus")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("build/docking-pose-archive"))
    parser.add_argument("--ranker", type=Path, default=Path("benchmarks/weights/pose-pool.fdpose"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=1200, help="Pair count, interleaved across accessions; 0 uses all")
    parser.add_argument("--arm", choices=("site", "box", "both"), default="both")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if args.limit < 0 or args.workers < 1 or args.timeout < 1:
        parser.error("Invalid generation budget")
    args.corpus, args.output, args.binary, args.ranker = (path.resolve() for path in (args.corpus, args.output, args.binary, args.ranker))
    exclusions = [ROOT / "train-excluded.json", ROOT / "aligndock/exclude.txt", *args.exclude]
    blocked = set().union(*(ids(path) for path in exclusions))
    cases, outcomes = roster(args.pairs, args.corpus, blocked, args.limit)
    if not cases:
        parser.error("No eligible external training pairs")
    arms = ("site", "box") if args.arm == "both" else (args.arm,)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(format=sieve.VERSION, pairs=cases, arms=arms, blocked=sorted(blocked),
                exclusions={str(path): digest(path) for path in exclusions}, manifests={str(path): digest(path) for path in args.pairs},
                outcomes=outcomes, seed=17, search_budget="full", timeout=args.timeout)
    plan = json.loads(json.dumps(plan))
    path = args.output / "training-plan.json"
    if path.is_file() and json.loads(path.read_text()) != plan:
        parser.error("Existing training plan differs; choose a new directory")
    path.write_text(json.dumps(plan, indent=2) + "\n")
    print("external training pairs", len(cases), "families", len({row["family"] for row in cases}), "arms", arms, outcomes, flush=True)
    if args.plan_only:
        return
    engine = dict(binary=digest(args.binary), ranker=digest(args.ranker))
    receipt = args.output / "native.json"
    if receipt.is_file() and json.loads(receipt.read_text()) != engine:
        parser.error("Existing archives use different native weights or executable")
    receipt.write_text(json.dumps(engine, indent=2) + "\n")
    for name in ("archives", "ligands"):
        (args.output / name).mkdir(exist_ok=True)
    (args.output / "finished").unlink(missing_ok=True)
    with (args.output / "generation.jsonl").open("a") as log, ProcessPoolExecutor(args.workers) as workers:
        for result in workers.map(generation, [(row, arm, args) for row in cases for arm in arms], chunksize=1):
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
