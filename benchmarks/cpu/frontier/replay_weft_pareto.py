"""Convert matched Pareto Quay shortlists to label-free Weft pair archives and optionally select poses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import weft_rank


ROOT = Path("build/frontier")


def read_json(path):
    return json.loads(path.read_text())


def verify_configs(control, weft, root, training, native, checkpoints):
    ordinary = read_json(control / "configuration.json")
    alternate = read_json(weft / "configuration.json")
    if (ordinary.get("weft") or not alternate.get("weft") or ordinary.get("loom") or alternate.get("loom")
            or ordinary["seed"] != alternate["seed"] or ordinary["seed"] != training["seed"]
            or ordinary["budget"] != alternate["budget"] or ordinary["root"] != alternate["root"]):
        raise ValueError("Pareto sources are not matched ordinary/Weft searches on the same allowed root, seed and budget")
    if ordinary["budget"] not in ("quarter", "half", "full"):
        raise ValueError("Invalid saved native search budget")
    # evaluate_pareto serializes these six ordered core inputs before any
    # optional Spinnaker or Rigging checkpoint. Extra profiles do not change
    # the original Quay/base shortlist used by this replay.
    left = list(ordinary["input_sha256"].values())[:6]
    right = list(alternate["input_sha256"].values())[:6]
    expected = training["fingerprints"]
    if len(left) != 6 or left != right:
        raise ValueError("Matched Pareto sources differ in native binary, native library or checkpoint hashes")
    if left[1] != weft_rank.sha256(native):
        raise ValueError("Replay native feature library differs from the saved searches")
    if ([expected["ranker"], expected["quay"], *expected["ballast"]] != left[2:]
            or [weft_rank.sha256(path) for path in checkpoints] != expected["ballast"]):
        raise ValueError("Saved or replay checkpoint hashes differ from paired external training")
    if not (control / "finished").is_file() or not (weft / "finished").is_file():
        raise ValueError("Both Pareto sources must have completed before paired replay")
    return dict(budget=ordinary["budget"], seed=ordinary["seed"], recorded_root=ordinary["root"],
                replay_root=str(root), core_sha256=left, training_binary_match=left[0] == expected["binary"],
                training_native_match=left[1] == expected["native"],
                control_configuration_sha256=weft_rank.sha256(control / "configuration.json"),
                weft_configuration_sha256=weft_rank.sha256(weft / "configuration.json"),
                training_configuration=training, historical_case_hashes_available=False), alternate


def matched_rows(control, weft, configuration, minimum, panels, limit):
    def index(directory):
        rows = read_json(directory / "roster.json")
        result = {(row["panel"], row["key"]): row for row in rows}
        if len(rows) != len(result):
            raise ValueError(f"Repeated case in saved roster {directory}")
        return result

    left, right = index(control), index(weft)
    matched = []
    for identity, row in right.items():
        if not row["site"] or panels and row["panel"] not in panels:
            continue
        rotors = row.get("rotors")
        if rotors is not None and (rotors < minimum or rotors < configuration["weft_min_rotors"]
                                   or configuration.get("weft_max_rotors") is not None and rotors > configuration["weft_max_rotors"]):
            continue
        if identity not in left:
            raise ValueError(f"Ordinary roster is missing matched Weft case {identity}")
        other = left[identity]
        if (not other["site"] or not all(np.array_equal(np.asarray(row[key]), np.asarray(other[key])) for key in ("center", "size"))
                or "rotors" in other and rotors is not None and other["rotors"] != rotors):
            raise ValueError(f"Saved searches disagree on the matched site, box or ligand scope for {identity}")
        matched.append(row)
    return matched[:limit] if limit else matched


def graph_signature(molecule):
    atoms = tuple((atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope()) for atom in molecule.GetAtoms())
    bonds = sorted((min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
                    str(bond.GetBondType())) for bond in molecule.GetBonds())
    return atoms, bonds


def read_arm(directory, graph, rotors, budget, *, conditioned):
    receipt_path = directory / "result.json"
    ranking_path = directory / "shortlist/ranking.json"
    sdf_path = directory / "shortlist/poses.sdf"
    receipt, ranking = read_json(receipt_path), read_json(ranking_path)
    method = receipt.get("conditioning_method", "weft" if "weft_generation" in receipt else None)
    if (receipt["status"] != 0 or not receipt["site"] or receipt["budget"] != budget or receipt["rotors"] != rotors
            or bool(receipt["weft_eligible"]) != conditioned
            or method != ("weft" if conditioned else None)):
        raise ValueError(f"Unexpected saved search status or conditioning in {directory}")
    base = receipt["quay"]
    if (base["raw_poses"] != weft_rank.POSES or base.get("fallback") is not None or ranking.get("fallback") is not None
            or ranking.get("quay") is not True or ranking.get("spinnaker", False) or ranking.get("wide_rank", False)):
        raise ValueError(f"Saved base shortlist is not the ordinary nine-mode Quay profile in {directory}")
    rank = base["chosen"]
    if (type(rank) is not int or not 1 <= rank <= weft_rank.POSES
            or base.get("selections", {}).get("ballast", rank) != rank
            or receipt.get("poses", base).get("chosen") != rank):
        raise ValueError(f"Saved base Ballast selection disagrees with its receipt in {directory}")
    energy = np.asarray(ranking["original_energy"], dtype=np.float32)
    adjustment = np.asarray(ranking["atom_adjustment"], dtype=np.float64)
    displacement = np.asarray(ranking["displacement_A"], dtype=np.float64)
    if any(value.shape != (weft_rank.POSES,) or not np.isfinite(value).all() for value in (energy, adjustment, displacement)):
        raise ValueError(f"Saved base shortlist metadata differs from its nine modes in {directory}")

    signature = graph_signature(graph)
    poses = []
    for molecule in Chem.SDMolSupplier(str(sdf_path)):
        if molecule is None or molecule.GetNumAtoms() != graph.GetNumAtoms() or molecule.GetNumBonds() != graph.GetNumBonds():
            raise ValueError(f"Saved pose does not match the query graph in {sdf_path}")
        # The Pareto writer preserves CCD atom order. Do not remap an already
        # matching graph using a possibly different symmetric correspondence.
        if graph_signature(molecule) != signature:
            match = molecule.GetSubstructMatch(graph, useChirality=True)
            if len(match) != graph.GetNumAtoms():
                raise ValueError(f"Saved pose changed the query graph in {sdf_path}")
            molecule = Chem.RenumberAtoms(molecule, list(match))
            if graph_signature(molecule) != signature:
                raise ValueError(f"Saved pose changed the exact query atom order in {sdf_path}")
        poses.append(molecule.GetConformer().GetPositions())
    xyz = np.asarray(poses, dtype=np.float64)
    if xyz.shape != (weft_rank.POSES, graph.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Expected nine finite saved query poses in {sdf_path}")
    diagnostics = receipt["weft_generation"] if conditioned else None
    if diagnostics is not None and diagnostics.get("conformers", len(diagnostics["selected"])) != len(diagnostics["selected"]):
        raise ValueError(f"Invalid saved Weft conformer receipt in {directory}")
    provenance = dict(shortlist_sha256=weft_rank.sha256(sdf_path), ranking_sha256=weft_rank.sha256(ranking_path),
                      receipt_sha256=weft_rank.sha256(receipt_path), recorded_ballast_rank=rank)
    return dict(xyz=xyz, energy=energy, atom_adjustment=adjustment, displacement_A=displacement,
                chosen=np.asarray(rank - 1, dtype=np.int32), raw_count=np.asarray(receipt["candidates"], dtype=np.int32)), diagnostics, provenance


def recompute(receptor, ligand, names, elements, marker, marker_elements, arms, native, checkpoints):
    from docking.refine import ballast, binnacle, precision, quay

    # Both arms contain the same query graph in the same receptor frame. One
    # native pass over the geometry union avoids duplicate receptor preparation.
    unique, coordinates, indices = {}, [], {}
    for label in weft_rank.ARMS:
        ids = []
        for pose in arms[label]["xyz"]:
            identity = np.ascontiguousarray(pose).tobytes()
            if identity not in unique:
                unique[identity] = len(coordinates)
                coordinates.append(pose)
            ids.append(unique[identity])
        indices[label] = np.asarray(ids, dtype=np.intp)
    xyz = np.stack(coordinates)
    atom, edges = binnacle.atom_features(receptor, ligand, names, xyz, native=native)
    physical = precision.physics.encode(receptor, ligand, names, xyz, native=native).matrix()
    recomputed = {}
    for label, arm in arms.items():
        ids = indices[label]
        local = atom[ids]
        context = quay.shortlist_features(arm["xyz"], elements, arm["energy"], physical[ids],
                                          arm["atom_adjustment"], arm["displacement_A"], marker, marker_elements)
        box = quay.shortlist_features(arm["xyz"], elements, arm["energy"], physical[ids],
                                      arm["atom_adjustment"], arm["displacement_A"])
        rankings = [ballast.scores(model, local, edges, context, site=True) for model in checkpoints]
        selected = ballast.ensemble_choice(rankings)
        if not all(np.isfinite(score).all() and np.isfinite([penalty, threshold]).all() for score, penalty, threshold in rankings):
            raise ValueError("Nonfinite replay Ballast scores")
        arm.update(xyz=arm["xyz"].astype(np.float32), atom_environment=local.astype(np.float16), edges=edges,
                   shortlist=context, short_box=box, ballast_scores=np.stack([score for score, _, _ in rankings]),
                   ballast_penalties=np.asarray([penalty for _, penalty, _ in rankings], dtype=np.float64),
                   ballast_thresholds=np.asarray([threshold for _, _, threshold in rankings], dtype=np.float64),
                   native_context=np.zeros((weft_rank.POSES, len(weft_rank.NATIVE_NAMES)), dtype=np.float32),
                   recomputed_chosen=np.asarray(selected, dtype=np.int32))
        recomputed[label] = selected + 1
    return recomputed


def run(request):
    row, control, weft, root, output, training, native_path, checkpoints, budget, model, report, minimum = request
    panel, key = row["panel"], row["key"]
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    pair_path, conversion_path = destination / "pair.npz", destination / "conversion.json"
    start = time.perf_counter()
    try:
        if model is not None:
            # Initialize the tree runtime before importing Torch-dependent
            # scoring or the existing Fender writer on macOS.
            weft_rank.load(str(model))
            if report["rule"]["metric"] == "gate":
                weft_rank.load(str(model.with_name(model.stem + "-gate.txt")), True)
        if not pair_path.is_file() or not conversion_path.is_file() or read_json(conversion_path).get("status") != 0:
            source = root / "allowed" / panel / key
            receptor, ligand = source / "receptor.cif", source / "ligand.cif"
            graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
            rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
            if rotors < minimum or "rotors" in row and row["rotors"] != rotors:
                raise ValueError("Saved query rotor count disagrees with the allowed ligand")
            names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
            elements = np.asarray([atom.GetAtomicNum() for atom in graph.GetAtoms()])
            with np.load(source / "marker.npz", allow_pickle=False) as data:
                marker, marker_elements = data["points"], data["elements"]
            ordinary, _, left = read_arm(control / panel / key, graph, rotors, budget, conditioned=False)
            alternate, diagnostics, right = read_arm(weft / panel / key, graph, rotors, budget, conditioned=True)
            if len(diagnostics["selected"]) > training["weft_limit"]:
                raise ValueError("Saved Weft generated more conformers than the trained search configuration permits")
            diagnostics["identical_search"] = not diagnostics["selected"] and np.array_equal(ordinary["xyz"], alternate["xyz"])
            arms = dict(control=ordinary, weft=alternate)
            from docking.refine import precision
            import torch

            torch.set_num_threads(1)
            native = precision.library(native_path)
            recomputed = recompute(receptor, ligand, names, elements, marker, marker_elements, arms, native, checkpoints)
            pool = weft_rank.pair_features(arms, diagnostics, rotors, budget)
            weft_rank.save_pair(pair_path, arms, diagnostics, names, rotors, budget, config=training)
            provenance = dict(status=0, rotors=rotors, budget=budget, union_count=len(pool.xyz),
                              allowed_input_sha256={name: weft_rank.sha256(source / name)
                                                    for name in ("receptor.cif", "ligand.cif", "marker.npz")},
                              control=left, weft=right, recomputed_ballast_ranks=recomputed,
                              native_context_available=False, seconds=time.perf_counter() - start)
            conversion_path.write_text(json.dumps(provenance, indent=2))
        if model is not None:
            from evaluate_weft_pairs import run as evaluate

            return evaluate((row, root, output, model, report, None, output, budget, minimum))
        return panel, key, "ok", read_json(conversion_path)["union_count"]
    except Exception as error:
        conversion_path.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--weft", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, help="External paired-search generation configuration")
    parser.add_argument("--model", type=Path, help="Optionally apply the trained ranker and gate immediately")
    parser.add_argument("--ballast", type=Path, action="append", required=True)
    parser.add_argument("--native", type=Path, default=Path("build/libdocking-rigid.dylib"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-rotors", type=int, default=4)
    parser.add_argument("--panels", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if len(args.ballast) != 2 or len({path.resolve() for path in args.ballast}) != 2:
        parser.error("Replay requires the two original Ballast ensemble checkpoints in their trained order")
    if not 1 <= args.workers <= 256 or args.limit < 0 or args.min_rotors < 0:
        parser.error("Invalid replay scope or worker count")
    root, output = args.root.resolve(), args.output.resolve()
    control, weft = args.control.resolve(), args.weft.resolve()
    model, report = None, None
    if args.model is not None:
        model = args.model.resolve()
        report = read_json(model.with_suffix(".json"))
        if report["version"] != 1 or report["model_sha256"] != weft_rank.sha256(model):
            raise ValueError("Paired ranker differs from its external training receipt")
        if report["rule"]["metric"] == "gate" and report["gate_sha256"] != weft_rank.sha256(model.with_name(model.stem + "-gate.txt")):
            raise ValueError("Paired gate differs from its external training receipt")
    training = (read_json(args.training_config) if args.training_config is not None else
                report["search_configuration"] if report is not None else read_json(root / "weft-pairs/configuration.json"))
    if report is not None and training != report["search_configuration"]:
        raise ValueError("Explicit external training configuration differs from the paired model receipt")
    checkpoints = tuple(path.resolve() for path in args.ballast)
    config, weft_config = verify_configs(control, weft, root, training, args.native.resolve(), checkpoints)
    rows = matched_rows(control, weft, weft_config, args.min_rotors, args.panels, args.limit)
    if not rows:
        raise ValueError("No matched flexible occupied queries available for saved replay")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "conversion-configuration.json"
    config.update(control=str(control), weft=str(weft), min_rotors=args.min_rotors)
    if manifest.exists() and read_json(manifest) != config:
        raise ValueError("Existing paired replay output belongs to different saved searches")
    manifest.write_text(json.dumps(config, indent=2))
    if report is not None:
        prediction = output / "prediction-configuration.json"
        settings = dict(model_sha256=report["model_sha256"], gate_sha256=report["gate_sha256"])
        if prediction.exists() and read_json(prediction) != settings:
            raise ValueError("Existing paired replay predictions belong to a different model")
        prediction.write_text(json.dumps(settings, indent=2))
    (output / "roster.json").write_text(json.dumps(rows))
    print("matched saved Quay pairs", len(rows), "budget", config["budget"],
          "training binary/native matches", config["training_binary_match"], config["training_native_match"], flush=True)
    requests = [(row, control, weft, root, output, training, args.native.resolve(), checkpoints, config["budget"],
                 model, report, args.min_rotors) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (output / "conversion-finished").touch()
    if model is not None:
        (output / "finished").touch()


if __name__ == "__main__":
    main()
