#!/usr/bin/env python3
"""Search a supplied pocket broadly and rerank the saved poses with a local model."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import gemmi


CANDIDATE_LIMIT = 64
SEARCH = (
    "--starts", "512", "--box-restart", "160", "--conformers", "48",
    "--orientations", "192", "--steps", "96", "--diverse-conformers",
)


def distinct_order(order, ids, atoms, by_model, limit):
    coordinates = [atoms[f"Cartn_{axis}"] for axis in "xyz"]
    selected = []
    accepted_points = []
    for i in order:
        points = [tuple(float(column[row]) for column in coordinates) for row in by_model[ids[i]]
                  if atoms["type_symbol"][row] not in ("H", "D")]
        if any(sum(math.dist(a, b)**2 for a, b in zip(points, previous, strict=True))
               < 1.5**2 * len(points) for previous in accepted_points):
            continue
        accepted_points.append(points)
        selected.append(i)
        if len(selected) == limit:
            break
    return selected


def rerank(source, logits, limit):
    document = gemmi.cif.read_file(str(source))
    block = document.sole_block()
    poses = block.get_mmcif_category("_fixed_dock_pose.", raw=True)
    ids = poses.get("model_id", [])
    if not ids or ids != [str(i) for i in range(1, len(ids) + 1)]:
        raise ValueError("Expected consecutive Fixed Dock model IDs")
    if (not isinstance(logits, list) or len(logits) != len(ids)
            or any(type(logit) not in (int, float) or not math.isfinite(logit) for logit in logits)):
        raise ValueError("The ranker must return one finite mean logit per model")

    # Preserve some weight for the native score when the model favors a
    # candidate far down its ordering.
    ranks = poses.get("native_rank", ids)
    combined = [logit - 0.5 * math.log(int(rank)) for rank, logit in zip(ranks, logits, strict=True)]
    order = sorted(range(len(ids)), key=combined.__getitem__, reverse=True)
    atoms = block.get_mmcif_category("_atom_site.", raw=True)
    by_model = defaultdict(list)
    for i, model in enumerate(atoms.get("pdbx_PDB_model_num", [])):
        by_model[model].append(i)
    if by_model.keys() != set(ids):
        raise ValueError("The pose and atom model IDs differ")
    order = distinct_order(order, ids, atoms, by_model, limit) if "engine" in poses else order[:limit]
    new_ids = [str(i) for i in range(1, len(order) + 1)]
    reranked = {name: [column[i] for i in order] for name, column in poses.items()}
    reranked.update(model_id=new_ids, native_rank=[ranks[i] for i in order],
                    ranker_logit=[repr(logits[i]) for i in order],
                    ranking_score=[repr(combined[i]) for i in order])
    block.set_mmcif_category("_fixed_dock_pose.", reranked, raw=True)

    atom_order = [row for i in order for row in by_model[ids[i]]]
    atoms = {name: [column[i] for i in atom_order] for name, column in atoms.items()}
    atoms["id"] = [str(i) for i in range(1, len(atom_order) + 1)]
    atoms["pdbx_PDB_model_num"] = [new_id for new_id, i in zip(new_ids, order, strict=True)
                                  for _ in by_model[ids[i]]]
    block.set_mmcif_category("_atom_site.", atoms, raw=True)
    return document


def model_logits(executable, request):
    completed = subprocess.run([executable, "--stream"], input=json.dumps(request) + "\n",
                               check=True, text=True, stdout=subprocess.PIPE)
    reply = json.loads(completed.stdout)
    if not isinstance(reply, dict):
        raise ValueError("The ranker must return a JSON object")
    if "error" in reply:
        raise ValueError(f"Local ranker rejected the query: {reply['error']}")
    return reply.get("mean_logits")


def write_result(document, destination):
    pending = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=".dock-accuracy-", delete=False) as file:
            pending = Path(file.name)
        document.write_file(str(pending))
        os.replace(pending, destination)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-dock", default="fixed-dock", help="Fixed Dock executable with box restarts")
    parser.add_argument("--vina", help="Also generate poses with this AutoDock Vina executable")
    parser.add_argument("--ranker", required=True, help="Local two-view ranker with the --stream JSON protocol")
    parser.add_argument("--receptor", required=True, type=Path)
    parser.add_argument("--ligand", required=True, type=Path)
    parser.add_argument("--chain")
    parser.add_argument("--center", required=True, nargs=3)
    parser.add_argument("--size", required=True, nargs=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--grid-cache", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.modes <= CANDIDATE_LIMIT:
        parser.error(f"--modes must be between 1 and {CANDIDATE_LIMIT}")
    if args.vina and not 1 <= args.seed <= 2**31 - 1:
        parser.error("--vina requires a seed between 1 and 2147483647")
    receptor, ligand, output = (path.resolve() for path in (args.receptor, args.ligand, args.out))
    for path in (receptor, ligand):
        if output == path or (output.exists() and path.exists() and output.samefile(path)):
            parser.error("--out must differ from the receptor and ligand inputs")

    try:
        with TemporaryDirectory(prefix="fixed-dock-accuracy-") as directory:
            directory = Path(directory)
            candidates = directory / "candidates.cif"
            command = [args.fixed_dock, "--receptor", str(receptor), "--ligand", str(ligand),
                       "--center", *args.center, "--size", *args.size, "--seed", str(args.seed),
                       "--modes", str(CANDIDATE_LIMIT), "--out", str(candidates), *SEARCH]
            for option, value in (("--chain", args.chain), ("--threads", args.threads),
                                  ("--grid-cache", args.grid_cache)):
                if value is not None:
                    command.extend((option, str(value)))
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            candidate_limit = CANDIDATE_LIMIT
            if args.vina:
                from vina_candidates import VINA_MODES, merge_vina, vina_search

                vina = vina_search(args.vina, receptor, ligand, args.chain, args.center, args.size,
                                   args.seed, args.threads, directory)
                merged = directory / "merged.cif"
                merge_vina(candidates, vina, ligand).write_file(str(merged))
                candidates = merged
                candidate_limit += VINA_MODES
            request = dict(receptor=str(receptor), ligand=str(ligand), poses=str(candidates),
                           limit=candidate_limit)
            if args.chain is not None:
                request["chain"] = args.chain
            logits = model_logits(args.ranker, request)
            write_result(rerank(candidates, logits, args.modes), output)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"dock-accuracy: {error}\n")


if __name__ == "__main__":
    main()
