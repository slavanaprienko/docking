"""Generate matched ordinary/Weft shortlists on external flexible cross-docking pairs."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import gemmi
import numpy as np
from rdkit.Chem import rdMolDescriptors

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import weft_rank
from train_flotilla import ROOT, blocked_endpoints, validation_family


def digest(key):
    return hashlib.sha256(key.encode()).digest()


def accession(corpus, key):
    return json.loads((corpus / key / "preparation.json").read_text())["accession"].split("-")[0]


def query_info(corpus, key):
    graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(corpus / key / "ligand.cif")).sole_block())[0])
    return accession(corpus, key), int(rdMolDescriptors.CalcNumRotatableBonds(graph))


def interleave(groups):
    return [group[index] for index in range(max(map(len, groups), default=0)) for group in groups if index < len(group)]


def choose_roster(root, corpus, limit, minimum_rotors, budget, full_fraction):
    """Select from existing external pair identities, accession, and query topology only."""
    blocked = blocked_endpoints(root)
    groups = defaultdict(lambda: defaultdict(list))
    query_cache, donor_cache = {}, {}
    for path in sorted((root / "quay").glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        parts = path.stem.split("__")
        if len(parts) != 2 or any(key[:4].upper() in blocked for key in parts):
            continue
        query, donor = parts
        try:
            if query not in query_cache:
                query_cache[query] = query_info(corpus, query)
            family, rotors = query_cache[query]
            if rotors < minimum_rotors:
                continue
            if donor not in donor_cache:
                donor_cache[donor] = accession(corpus, donor)
            if donor_cache[donor] != family:
                continue
            if not all((corpus / key / filename).is_file() for key, filename in
                       ((query, "coordinates.npz"), (donor, "coordinates.npz"), (donor, "receptor.cif"))):
                continue
        except (OSError, ValueError, RuntimeError, KeyError):
            continue
        fraction = int.from_bytes(digest("weft-pair-budget17" + path.stem)[:8], "big") / 2**64
        groups[family][query].append(dict(pair=path.stem, family=family, rotors=rotors,
                                          budget="full" if fraction < full_fraction else budget,
                                          validation=validation_family(family)))
    families = []
    for family in sorted(groups, key=lambda value: digest("weft-pair-family17" + value)):
        queries = groups[family]
        lists = [sorted(queries[key], key=lambda row: digest("weft-pair-donor17" + row["pair"]))
                 for key in sorted(queries, key=lambda value: digest("weft-pair-query17" + value))]
        families.append(interleave(lists))
    roster = interleave(families)
    return roster[:limit] if limit else roster


def verify_row(row, root, corpus, minimum_rotors, blocked):
    key = row["pair"]
    query, donor = key.split("__")
    if (any(endpoint[:4].upper() in blocked or Path(endpoint).name != endpoint for endpoint in (query, donor))
            or not (root / "quay" / (key + ".npz")).is_file()):
        raise ValueError("External paired roster contains an excluded or absent query/donor")
    family, rotors = query_info(corpus, query)
    if (family != row["family"] or accession(corpus, donor) != family or rotors != row["rotors"]
            or rotors < minimum_rotors or row["validation"] != validation_family(family)
            or row["budget"] not in ("quarter", "half", "full")):
        raise ValueError("External paired roster metadata does not match its prepared structures")


def initialize(corpus, root):
    os.environ["DOCKING_CROSSDOCK_CORPUS"] = str(corpus)
    # Use the same independent conformer and external alignment helpers as
    # Quay, with an explicit corpus and the shared independent-ligand cache.
    import train_quay

    train_quay.ligand_cache = root / "quay-ligands"
    train_quay.ligand_cache.mkdir(parents=True, exist_ok=True)


def external_labels(original, query, donor, corpus, arms, aligned_marker):
    target = aligned_marker(donor, query)
    if target is None:
        raise ValueError("External reference cannot be aligned into the donor receptor")
    reference, elements = target
    with np.load(corpus / query / "coordinates.npz", allow_pickle=False) as data:
        lookup = {str(name): i for i, name in enumerate(data["ccd_names"])}
    order = [lookup[atom.GetProp("ccd_name")] for atom in original.GetAtoms()]
    reference = reference[order]
    expected = np.asarray([atom.GetAtomicNum() for atom in original.GetAtoms()])
    if not np.array_equal(elements[order], expected):
        raise ValueError("External aligned reference and prepared query atom order differ")
    matches = original.GetSubstructMatches(original, uniquify=False, useChirality=True, maxMatches=128)
    for arm in arms.values():
        xyz = arm["xyz"]
        rmsd = np.full(len(xyz), np.inf)
        for match in matches:
            rmsd = np.minimum(rmsd, np.sqrt(np.square(xyz - reference[np.asarray(match)]).sum(2).mean(1)))
        if not np.isfinite(rmsd).all():
            raise ValueError("External symmetry-aware RMSD is nonfinite")
        arm["rmsd"] = rmsd.astype(np.float32)


def run(request):
    row, root, corpus, out, models, config, limit = request
    pair = row["pair"]
    destination = out / (pair + ".npz")
    if destination.is_file():
        return pair, "cached"
    start = time.perf_counter()
    try:
        query, donor = pair.split("__")
        from train_quay import aligned_marker, independent_ligand, ligand_info

        original = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(corpus / query / "ligand.cif")).sole_block())[0])
        ligand = independent_ligand(query, original)
        if ligand is None:
            raise ValueError("Independent query conformer generation failed")
        names = tuple(f"{atom.GetSymbol().upper()}{i + 1}" for i, atom in enumerate(original.GetAtoms()))
        elements = np.asarray([atom.GetAtomicNum() for atom in original.GetAtoms()])
        marker, marker_elements = ligand_info(donor)
        receptor = corpus / donor / "receptor.cif"
        low, high = marker.min(0), marker.max(0)
        binary, native, model_dir, quay_model, checkpoints, ranker = models
        arms, diagnostics = weft_rank.generate(receptor, ligand, names, elements, marker, marker_elements,
                                              (low + high) / 2., np.maximum(20., high - low + 8.), binary=binary,
                                              native_path=native, model_dir=model_dir, quay_model=quay_model,
                                              ballast_models=checkpoints, ranker=ranker, budget=row["budget"], limit=limit)
        # External query crystal coordinates enter only the label calculation.
        external_labels(original, query, donor, corpus, arms, aligned_marker)
        pool = weft_rank.pair_features(arms, diagnostics, row["rotors"], row["budget"])
        rmsd = np.concatenate([arms[label]["rmsd"] for label in weft_rank.ARMS])[pool.original_indices]
        weft_rank.save_pair(destination, arms, diagnostics, names, row["rotors"], row["budget"], row["family"], config=config)
        return pair, "ok", len(diagnostics["selected"]), int(rmsd[pool.incumbent] <= 2.), int(rmsd[pool.weft_incumbent] <= 2.), int(rmsd.min() <= 2.), round(time.perf_counter() - start, 1)
    except Exception as error:
        return pair, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--limit", type=int, default=2500)
    parser.add_argument("--min-rotors", type=int, default=4)
    parser.add_argument("--budget", choices=("quarter", "half", "full"), default="quarter")
    parser.add_argument("--full-fraction", type=float, default=0.)
    parser.add_argument("--weft-limit", type=int, default=4)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--native", type=Path, default=Path("build/libdocking-rigid.dylib"))
    parser.add_argument("--models", type=Path, default=Path("benchmarks/weights/refinement"))
    parser.add_argument("--ranker", type=Path, default=Path("benchmarks/weights/pose-pool.fdpose"))
    parser.add_argument("--quay", type=Path)
    parser.add_argument("--ballast", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if (args.limit < 0 or args.min_rotors < 0 or not 0 <= args.full_fraction <= 1
            or not 0 <= args.weft_limit <= 4 or not 1 <= args.workers <= 256):
        parser.error("Invalid paired search or roster options")
    args.root = args.root.resolve()
    corpus = (args.corpus or args.root / "combined-corpus").resolve()
    out = (args.output or args.root / "weft-pairs").resolve()
    out.mkdir(parents=True, exist_ok=True)
    roster_path = out / "roster.json"
    if args.roster is not None:
        roster = json.loads(args.roster.read_text())
        blocked = blocked_endpoints(args.root)
        for row in roster:
            verify_row(row, args.root, corpus, args.min_rotors, blocked)
    elif roster_path.exists():
        roster = json.loads(roster_path.read_text())
        blocked = blocked_endpoints(args.root)
        for row in roster:
            verify_row(row, args.root, corpus, args.min_rotors, blocked)
    else:
        roster = choose_roster(args.root, corpus, args.limit, args.min_rotors, args.budget, args.full_fraction)
    if not roster or len({row["pair"] for row in roster}) != len(roster):
        raise ValueError("Missing or repeated paired external cases")
    if roster_path.exists() and json.loads(roster_path.read_text()) != roster:
        raise ValueError("Paired output directory already belongs to another roster")
    roster_path.write_text(json.dumps(roster, indent=2))
    print("paired roster", len(roster), "families", len({row["family"] for row in roster}),
          "held-out", sum(row["validation"] for row in roster), flush=True)
    if args.plan_only:
        return
    if args.binary is None or args.quay is None or len(args.ballast) != 2 or len({path.resolve() for path in args.ballast}) != 2:
        parser.error("Generation requires native binary, Quay and two distinct Ballast checkpoints")
    models = (args.binary.resolve(), args.native.resolve(), args.models.resolve(), args.quay.resolve(),
              tuple(path.resolve() for path in args.ballast), args.ranker.resolve())
    binary, native, _, quay_model, checkpoints, ranker = models
    config = dict(fingerprints=weft_rank.fingerprints(binary, native, quay_model, checkpoints, ranker),
                  seed=17, weft_limit=args.weft_limit)
    manifest = out / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing paired archive belongs to a different native/learned search configuration")
    manifest.write_text(json.dumps(config, indent=2))
    requests = [(row, args.root, corpus, out, models, config, args.weft_limit) for row in roster]
    failures = []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(corpus, args.root)) as pool:
        for result in pool.map(run, requests, chunksize=1):
            if result[1] == "failed":
                failures.append(result)
            print(*result, flush=True)
    (out / "failures.json").write_text(json.dumps(failures, indent=2))


if __name__ == "__main__":
    main()
