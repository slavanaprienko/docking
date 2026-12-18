#!/usr/bin/env python3
"""Prepare, qualify, and screen a reusable Fixed Dock pocket."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
from hashlib import file_digest
from itertools import zip_longest
import json
from math import ceil
from pathlib import Path
import shutil
import subprocess

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import rankdata

from calibrate_pocket import (
    contact_triplet_arguments, dock, export_features, ligand_model, load_ligand, read_poses, run_command,
    train_native, water_arguments,
)
from dock_calibration import ResidualPercentile
from pocket_contact_templates import learn_contact_triplets, write_contact_triplets
from pocket_structure import Contacts, Frame, Structure, align_to_anchor, contact_recovery, ligand_roles, residue
from pose_reference import compare, deposited_poses
from posebusters_panel import accessions
from run import place, rows


SPLITS = {"train", "tune", "test"}
DEFAULT_REQUIREMENTS = {
    "pose_success": 0.50, "contact_recall": 0.60, "anchor_recall": 0.50, "auroc": 0.75,
    "early_enrichment": 1.50, "test_actives": 3, "test_negatives": 10,
}


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identifier(value):
    if not isinstance(value, str) or not value or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in value):
        raise ValueError(f"Invalid campaign identifier {value!r}")
    return value


def xyz(value, label):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must be a finite three-vector")
    return vector


@dataclass
class State:
    name: str
    pocket: dict
    structure: Structure
    frame: Frame
    contacts: Contacts
    hydration: dict | None = None


@dataclass
class Observation:
    split: str
    ligand: tuple
    anchors: np.ndarray
    footprints: list
    atom_footprints: list
    roles: dict
    required: set
    decoys: list


@dataclass
class Profile:
    name: str
    state: State
    weights: Path
    normalizer: dict | None = None
    compound_normalizer: dict | None = None


def native_box(binary, pocket, weight, cache, threads):
    command = [str(binary), "--receptor", pocket["receptor"], "--center", *map(str, pocket["center"]),
               "--size", *map(str, pocket["size"]), "--score-weights", str(weight),
               "--grid-cache", str(cache), "--threads", str(threads)]
    if pocket.get("chain"):
        command.extend(("--chain", pocket["chain"]))
    if pocket.get("hotspots"):
        command.extend(("--hotspots", pocket["hotspots"]))
    command.extend(water_arguments(pocket))
    command.extend(contact_triplet_arguments(pocket))
    return command


def build_catalog(spec, base, anchor, center):
    target = spec["accession"].upper()
    archive = set()
    for entry in spec["paths"]:
        path = base / entry
        if path.is_dir():
            archive.update(file.resolve() for file in path.rglob("*.cif") if file.is_file())
        elif path.is_file():
            archive.add(path.resolve())
        else:
            raise ValueError(f"Missing local archive path {path}")
    entries, unaligned, skipped = [], [], []
    atom_positions = {}
    size = xyz(spec["size"], "Catalog size")
    for path in sorted(archive):
        try:
            block = gemmi.cif.read_file(str(path)).sole_block()
        except (RuntimeError, ValueError) as exc:
            skipped.append(dict(path=str(path), error=str(exc)))
            continue
        matched = {entity for entity, ids in accessions(block).items() if target in ids}
        resolution = gemmi.cif.as_number(block.find_value("_refine.ls_d_res_high") or "?")
        chains = [chain for chain, entity in rows(block, "_struct_asym.", ("id", "entity_id"))
                  if entity in matched]
        for chain in chains:
            try:
                structure = Structure.read(path, chain)
                frame = align_to_anchor(anchor, structure.trace(chain), center)
                if frame.ca_rmsd > 2.:
                    raise ValueError(f"Pocket Cα RMSD {frame.ca_rmsd:.2f} Å")
            except (RuntimeError, ValueError) as exc:
                unaligned.append(dict(path=str(path), chain=chain, error=str(exc)))
                continue
            local_center = frame.from_anchor(center)
            inventory = structure.inventory(local_center, np.abs(frame.rotation) @ size)
            record = dict(entry=block.name, path=str(path), chain=chain, sha256=digest(path),
                          resolution_A=resolution if np.isfinite(resolution) else None,
                          alignment_rmsd_A=frame.ca_rmsd, box_center=local_center.tolist(), **inventory)
            record["bound_candidates"] = sum(c["kind"] == "bound_candidate" for c in inventory["nearby_components"])
            entries.append(record)
            aligned = frame.to_anchor(np.array([[float(v) for v in s[8:11]] for s in structure.protein]))
            atom_positions[str(path), chain] = {
                (frame.residue_map.get(residue(s), residue(s)), s[2]): p
                for s, p in zip(structure.protein, aligned, strict=True) if np.linalg.norm(p - center) <= 9.
            }
    clusters = []
    ordered = sorted(entries, key=lambda x: (x["resolution_A"] or float("inf"), x["alignment_rmsd_A"], x["entry"]))
    for item in ordered:
        atom_map = atom_positions[item["path"], item["chain"]]
        member = dict(entry=item["entry"], chain=item["chain"], path=item["path"])
        for reference, group in clusters:
            previous = atom_positions[reference["path"], reference["chain"]]
            common = atom_map.keys() & previous.keys()
            if (bool(item["bound_candidates"]) != bool(reference["bound_candidates"])
                    or len(common) < 0.70 * max(len(atom_map), len(previous)) or not common):
                continue
            gap = np.array([atom_map[k] - previous[k] for k in sorted(common)])
            if np.sqrt(np.square(gap).sum(axis=1).mean()) <= 0.85:
                group.append(member)
                break
        else:
            clusters.append((item, [member]))
    ligands = sorted({c["component"] for x in entries for c in x["nearby_components"] if c["kind"] == "bound_candidate"})
    return dict(accession=target, scanned_files=len(archive), candidates=entries,
                pocket_component_ids=ligands, clusters=[dict(representative=members[0], members=members)
                                                      for _, members in clusters],
                unaligned=unaligned, unreadable=skipped)


def catalog(args):
    anchor = Structure.read(args.receptor, args.chain).trace(args.chain)
    spec = dict(accession=args.accession, paths=args.archive, size=args.size)
    found = build_catalog(spec, Path.cwd(), anchor, xyz(args.center, "Pocket center"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError(f"Catalog output already exists ({args.output})")
    write_json(args.output, found)
    print(f"{len(found['candidates'])} aligned receptor chains found in {found['scanned_files']} local files")


def review_catalog(args):
    data = json.loads(args.catalog.read_text())
    anchor = Structure.read(args.receptor, args.chain).trace(args.chain)
    center = xyz(args.center, "Pocket center")
    models, failures, observations = {}, [], []
    supports = defaultdict(set)
    precise = defaultdict(set)
    waters = []
    for code in data["pocket_component_ids"]:
        path = args.components / f"{code}.cif"
        try:
            graph, _ = ligand_model(path)
            key = Chem.MolToInchiKey(graph)[:14]
            if not key or len(Chem.GetMolFrags(graph)) != 1:
                raise ValueError("The compound is disconnected or has no chemical identity")
            models[code] = graph, key, ligand_roles(graph)
        except (RuntimeError, ValueError, KeyError, OSError) as error:
            failures.append(dict(component=code, reason=str(error)))
    for entry in data["candidates"]:
        path, chain = Path(entry["path"]), entry["chain"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Catalog source changed ({path})")
        structure = Structure.read(path, chain)
        frame = align_to_anchor(anchor, structure.trace(chain), center)
        pocket_waters = [frame.to_anchor(np.asarray(location["centroid"]))
                         for location in entry["nearby_components"] if location["kind"] == "water"]
        waters.extend((entry["entry"], bool(entry["bound_candidates"]), point)
                      for point in pocket_waters if np.linalg.norm(point - center) <= 9.)
        if not entry["bound_candidates"]:
            continue
        block = gemmi.cif.read_file(str(path)).sole_block()
        for item in entry["nearby_components"]:
            code = item["component"]
            if item["kind"] != "bound_candidate" or code not in models:
                continue
            graph, connectivity, roles = models[code]
            source = dict(structure=str(path), chain=chain, component=code, ligand_chain=item["label_asym_id"],
                          auth_seq_id=item["auth_seq_id"], ins_code=item["ins_code"])
            try:
                poses, incomplete = deposited_poses(block, graph, code, source["ligand_chain"],
                                                     source["auth_seq_id"], source["ins_code"])
            except (RuntimeError, ValueError, KeyError) as error:
                failures.append(dict(**source, reason=str(error)))
                continue
            native = np.array([pose.GetConformer().GetPositions() for pose in poses.values()])
            origin = native.reshape(-1, 3).mean(axis=0)
            contacts = Contacts(structure, frame, origin, np.max(np.abs(native - origin), axis=(0, 1)) * 2)
            alternatives = {}
            for label, positions in zip(poses, frame.to_anchor(native), strict=True):
                fingerprint = contacts.fingerprint(positions, roles)
                atoms = contacts.atom_fingerprint(positions, roles)
                alternatives[label] = dict(residue_contacts=sorted(fingerprint), atom_anchors=sorted(atoms))
                for pair in fingerprint:
                    supports[pair].add(connectivity)
                for site, partner, role, _ in atoms:
                    precise[site, partner, role].add(connectivity)
            observations.append(dict(observation=source, ligand=str(args.components / f"{code}.cif"),
                                     entry=entry["entry"], connectivity=connectivity,
                                     resolution_A=entry["resolution_A"], alternatives=alternatives,
                                     incomplete_alternatives=incomplete))
    result = dict(accession=data["accession"], catalog_sha256=digest(args.catalog),
                  observed_complexes=observations, excluded=failures,
                  distinct_ligands=len({row["connectivity"] for row in observations}),
                  residue_support=[dict(residue=site, contact=kind, compounds=len(keys))
                                   for (site, kind), keys in sorted(supports.items(), key=lambda item: -len(item[1]))],
                  atom_support=[dict(site=site, partner=partner, ligand_role=role, compounds=len(keys))
                                for (site, partner, role), keys in sorted(precise.items(), key=lambda item: -len(item[1]))])
    result["hydration_sites"] = consensus_waters(waters)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError(f"Review output already exists ({args.output})")
    write_json(args.output, result)
    print(f"{len(observations)} complete co-crystal instances, {result['distinct_ligands']} distinct ligands")


def consensus_waters(positions):
    """Cluster observed waters and count independent depositions supporting each site."""
    centers, entries, counts = [], [], []
    for entry, holo, point in positions:
        if centers:
            distance = np.linalg.norm(np.array(centers) - point, axis=1)
            index = int(distance.argmin())
            if distance[index] <= 1.0:
                counts[index] += 1
                centers[index] += (point - centers[index]) / counts[index]
                entries[index][holo].add(entry)
                continue
        centers.append(point.copy())
        counts.append(1)
        entries.append({False: {entry} if not holo else set(), True: {entry} if holo else set()})
    sites = [dict(position=point.tolist(), bound_structures=len(e[True]), ligand_free_structures=len(e[False]),
                  distinct_structures=len(e[True] | e[False]))
             for point, e in zip(centers, entries, strict=True) if len(e[True] | e[False]) >= 3]
    return sorted(sites, key=lambda site: -site["distinct_structures"])


def prepare_states(args, spec, base):
    center = xyz(spec["center"], "Pocket center")
    size = xyz(spec["size"], "Pocket size")
    if (size <= 0).any() or not spec["states"]:
        raise ValueError("Provide a positive box size and at least one receptor state")
    states = {}
    for entry in spec["states"]:
        name = identifier(entry["id"])
        if name in states:
            raise ValueError(f"Duplicate receptor state {name}")
        source = base / entry["receptor"]
        path = args.output / "states" / name / "receptor.cif"
        path.parent.mkdir(parents=True)
        chain = entry.get("chain", "")
        if "pH" in entry:
            pH = float(entry["pH"])
            if args.protonate is None or not 0 <= pH <= 14:
                raise ValueError("A state pH requires --protonate and a pH from 0 to 14")
            run_command([str(args.protonate), str(source), "--chain", chain,
                         "--pH", str(pH), "--out", str(path)])
        else:
            shutil.copyfile(source, path)
        structure = Structure.read(path, chain)
        trace = structure.trace(entry.get("align_chain", chain))
        if not states:
            anchor = trace
            frame = Frame(np.eye(3), np.zeros(3), len(trace[0]))
        else:
            frame = align_to_anchor(anchor, trace, center)
            if frame.ca_rmsd > 2.:
                raise ValueError(f"Pocket alignment for {name} is {frame.ca_rmsd:.2f} Å")
        point = frame.from_anchor(center)
        # Preserve the whole requested box when its axes rotate between states.
        extent = np.abs(frame.rotation) @ size
        pocket = dict(receptor=str(path), chain=chain, center=point.tolist(), size=extent.tolist())
        contacts = Contacts(structure, frame, point, extent)
        hydration = None
        inventory = structure.inventory(point, extent)
        if "water_sites" in entry:
            weight, bridge = float(entry.get("water_weight", 1.)), float(entry.get("water_bridge", 0.))
            if not 0. <= weight <= 4. or not 0. <= bridge <= 1.:
                raise ValueError(f"Invalid hydration weights for {name}")
            water_source = base / entry["water_sites"]
            water_path = path.with_name("hydration.waters")
            shutil.copyfile(water_source, water_path)
            inventory["hydration"] = dict(source=str(water_source), sha256=digest(water_path),
                                          weight=weight, bridge=bridge)
            if weight > 0.:
                hydration = dict(water_sites=str(water_path), water_weight=weight, water_bridge=bridge)
        elif "water_weight" in entry or "water_bridge" in entry:
            raise ValueError(f"Hydration weights for {name} require water_sites")
        states[name] = State(name, pocket, structure, frame, contacts, hydration)
        write_json(path.parent / "inventory.json",
                   {**inventory, "receptor_source": str(source),
                    "source_sha256": digest(source), "pH": entry.get("pH"),
                    "alignment_ca": frame.ca_count, "alignment_rmsd_A": frame.ca_rmsd,
                    "rotation_to_anchor": frame.rotation.tolist(), "shift_to_anchor": frame.shift.tolist()})
    return states, anchor, center


def load_observations(spec, base, states, anchor, center):
    observed = {}
    for entry in spec.get("ligands", []):
        name = identifier(entry["id"])
        split = entry["split"]
        if name in observed or split not in SPLITS:
            raise ValueError(f"Repeated ligand or invalid partition for {name}")
        if "observation" in entry:
            source = entry["observation"]
            path = base / source["structure"]
            chain = source["chain"]
            structure = Structure.read(path, chain)
            frame = align_to_anchor(anchor, structure.trace(chain), center)
            if frame.ca_rmsd > 2.:
                raise ValueError(f"Observed complex for {name} does not align to this pocket")
            ligand = base / entry["ligand"]
            graph, names = ligand_model(ligand)
            block = gemmi.cif.read_file(str(path)).sole_block()
            refs, _ = deposited_poses(block, graph, source["component"], source["ligand_chain"],
                                      source.get("auth_seq_id"), source.get("ins_code", ""))
            native = np.array([mol.GetConformer().GetPositions() for mol in refs.values()])
            ref_center = native.reshape(-1, 3).mean(axis=0)
            predictor = Contacts(structure, frame, ref_center, np.max(np.abs(native - ref_center), axis=(0, 1)) * 2)
        else:
            state = states[entry["state"]]
            ligand, graph, names, native = load_ligand(entry, base)
            frame, predictor = state.frame, state.contacts
        roles = ligand_roles(graph)
        refs = frame.to_anchor(native)
        known = [predictor.fingerprint(pose, roles) for pose in refs]
        atom_known = [predictor.atom_fingerprint(pose, roles) for pose in refs]
        required = {tuple(pair) for pair in entry.get("required_contacts", [])}
        if required and not any(required <= footprint for footprint in known):
            raise ValueError(f"Required contacts for {name} are absent from the observed structure")
        observed[name] = Observation(split, (ligand, graph, names, refs), refs, known, atom_known, roles, required,
                                     [base / decoy for decoy in entry.get("compound_decoys", [])])
    return observed


def load_controls(spec, base, observed):
    controls = {}
    partitions, scaffolds = {}, {}

    def enroll(graph, split, active):
        stereo = Chem.MolToInchiKey(graph)[:14]
        if not stereo:
            raise ValueError("A calibration compound has no identifiable heavy-atom graph")
        if partitions.setdefault(stereo, (split, active)) != (split, active):
            raise ValueError(f"Compound {stereo} crosses partitions or has conflicting labels")
        if active:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=graph) or stereo
            if scaffolds.setdefault(scaffold, split) != split:
                raise ValueError(f"An active scaffold crosses campaign partitions ({scaffold})")
        return stereo

    for obs in observed.values():
        enroll(obs.ligand[1], obs.split, True)
        for path in obs.decoys:
            enroll(ligand_model(path)[0], obs.split, False)
    assay_identities = set()
    for entry in spec.get("controls", []):
        name = identifier(entry["id"])
        split, label = entry["split"], entry["label"]
        if name in controls or split not in ("tune", "test") or label not in ("active", "inactive", "decoy"):
            raise ValueError(f"Repeated control or invalid label/partition for {name}")
        source = base / entry["ligand"]
        graph, _ = ligand_model(source)
        key = enroll(graph, split, label == "active")
        if key in assay_identities:
            raise ValueError(f"Repeated control connectivity for {name}")
        assay_identities.add(key)
        controls[name] = dict(path=source, split=split, label=label, heavy=graph.GetNumHeavyAtoms())
    return controls


def learn_hotspots(path, state, compatible, observed):
    clusters = {}
    for ligand, (_, _, _, points) in compatible.items():
        refs = state.frame.to_anchor(points)
        for pose in refs:
            for site, partner, role, _, point in state.contacts.anchor_points(pose, observed[ligand].roles):
                modes = clusters.setdefault((site, partner, role), [])
                match = next((members for members in modes
                              if np.linalg.norm(np.mean(list(members.values()), axis=0) - point) < 0.85), None)
                if match is None:
                    modes.append({ligand: point})
                else:
                    match.setdefault(ligand, point)
    grouped = [(site, partner, role, members) for (site, partner, role), modes in clusters.items()
               for members in modes]
    grouped.sort(key=lambda row: (row[1] != "Metal", -len(row[3]), row[0], row[2]))
    if not grouped:
        return
    manifest = []
    with path.open("x") as stream:
        stream.write("FDHOTSPOTS1\n")
        for site, partner, role, members in grouped[:8]:
            point = state.frame.from_anchor(np.mean(list(members.values()), axis=0))
            width, strength = (0.6, 1.6) if partner == "Metal" else (0.85, 0.9)
            stream.write(f"{role} {point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {width} {strength}\n")
            manifest.append(dict(site=site, partner=partner, type=role, position=point.tolist(),
                                 width=width, strength=strength, supporting_ligands=list(members)))
    write_json(path.with_suffix(".json"), manifest)


def fit_profiles(args, spec, states, observed):
    profiles, compatibility = {}, {}
    contact_files = {}
    for state in states.values():
        profiles[state.name + "-prior"] = Profile(state.name + "-prior", state, args.prior)
        job = argparse.Namespace(**vars(args))
        job.output = args.output / "states" / state.name / "fit"
        compatible, decoys, evidence = {}, {}, {}
        for name, obs in observed.items():
            if obs.split != "train":
                continue
            ligand, graph, names, _ = obs.ligand
            points = state.frame.from_anchor(obs.anchors)
            features, inside = export_features(job, state.pocket, Path(), ligand, points)
            retain = inside & (features[:, 0] <= spec.get("maximum_training_steric", 8.))
            evidence[name] = {"steric": features[:, 0].tolist(), "retained": int(retain.sum())}
            if retain.any():
                compatible[name] = ligand, graph, names, points[retain]
                decoys[name] = obs.decoys
        compatibility[state.name] = evidence
        if compatible:
            job.output.mkdir()
            try:
                path, _, _ = train_native(job, state.pocket, Path(), compatible, decoys)
            except ValueError as exc:
                evidence["fit_error"] = str(exc)
            else:
                key = state.name + "-fitted"
                profiles[key] = Profile(key, state, path)
            if spec.get("learn_hotspots", False):
                sites = job.output.parent / "training.hotspots"
                learn_hotspots(sites, state, compatible, observed)
                if sites.exists():
                    key = state.name + "-hotspots"
                    anchored = replace(state, pocket={**state.pocket, "hotspots": str(sites)})
                    source = profiles.get(state.name + "-fitted", profiles[state.name + "-prior"])
                    profiles[key] = Profile(key, anchored, source.weights)
        if spec.get("learn_contact_triplets", False):
            triplets = learn_contact_triplets(state, observed)
            if triplets:
                path = job.output.parent / "training.triplets"
                write_contact_triplets(path, triplets, directional=spec.get("contact_directions", True))
                write_json(path.with_suffix(".json"), triplets)
                contact_files[state.name] = str(path)
    for key, profile in tuple(profiles.items()):
        state = profile.state
        if state.hydration:
            name = key + "-water"
            hydrated = replace(state, pocket={**state.pocket, **state.hydration})
            profiles[name] = replace(profile, name=name, state=hydrated)
    for key, profile in tuple(profiles.items()):
        state = profile.state
        if state.name in contact_files:
            name = key + "-contacts"
            guided = replace(state, pocket={**state.pocket, "contact_triplets": contact_files[state.name]})
            profiles[name] = replace(profile, name=name, state=guided)
    return profiles, compatibility


def table(path):
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            energy = float(row["score"])
            if not np.isfinite(energy):
                raise ValueError(f"Missing finite native score for ligand {row['index']}")
            yield int(row["index"]), row["ligand"], int(row["heavy_atoms"]), energy


def batch_scores(args, pocket, weights, cache, source, destination, list_input=False):
    command = native_box(args.binary, pocket, weights, cache, args.threads)
    command.extend(("--ligand-list" if list_input else "--ligand-batch", str(source),
                    "--starts", str(args.starts), "--box-restart", str(args.box_restart),
                    "--seed", str(args.seeds[0]), "--modes", "1", "--scores-out", "-"))
    with destination.open("x") as scores, destination.with_suffix(".log").open("x") as logs:
        process = subprocess.run(command, stdout=scores, stderr=logs)
    if process.returncode:
        raise RuntimeError(f"Native batch docking failed ({destination.with_suffix('.log')})")


def standardize(energy, heavy, scale):
    return (-energy - scale["intercept"] - scale["slope"] * (heavy - scale["center"])) / scale["spread"]


def assay_batch(args, profile, controls, split):
    members = [(name, c) for name, c in controls.items() if c["split"] == split]
    if not members:
        return {}
    folder = args.output / split / profile.name
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "ligands.txt"
    source.write_text("".join(str(c["path"]) + "\n" for _, c in members))
    destination = folder / "assay.tsv"
    batch_scores(args, profile.state.pocket, profile.weights, args.output / "grid-cache", source, destination, True)
    raw = list(table(destination))
    if len(raw) != len(members) or any(i != index or n != c["heavy"]
                                      for index, ((_, c), (i, _, n, _)) in enumerate(zip(members, raw), 1)):
        raise ValueError(f"Native assay output does not match its input list for {profile.name}")
    if split == "tune":
        negatives = [(n, -energy) for (_, c), (_, _, n, energy) in zip(members, raw) if c["label"] != "active"]
        if len(negatives) >= 3:
            profile.normalizer = score_normalizer(negatives, 1.)
    return {name: (n, energy) for (name, _), (_, _, n, energy) in zip(members, raw)}


def score_normalizer(negatives, size_adjustment):
    heavy, favorable = np.asarray(negatives, dtype=float).T
    calib = ResidualPercentile.fit(heavy, favorable)
    slope = size_adjustment * calib.slope
    residuals = (calib.residuals if size_adjustment == 1. else
                 favorable - calib.intercept - slope * (heavy - calib.center))
    return dict(center=calib.center, intercept=calib.intercept, slope=slope,
                spread=max(0.5, float(residuals.std())))


def calibrate_compound_ranking(profile, tune_scores, controls, size_adjustment):
    if size_adjustment == 1.:
        return
    negatives = [(n, -score) for name, (n, score) in tune_scores.items() if controls[name]["label"] != "active"]
    if len(negatives) >= 3:
        profile.compound_normalizer = score_normalizer(negatives, size_adjustment)


def poses_for_split(args, profile, observed, split):
    folder = args.output / split / profile.name
    folder.mkdir(parents=True, exist_ok=True)
    found = {}
    for name, obs in observed.items():
        if obs.split != split:
            continue
        ligand, graph, names, refs = obs.ligand
        reference = {i: place(graph, pose) for i, pose in enumerate(refs)}
        for seed in args.seeds:
            path = folder / f"pose-{name}-{seed}.cif"
            dock(args, profile.state.pocket, Path(), ligand, seed, profile.weights, path)
            scores, points = read_poses(path, names)
            poses = profile.state.frame.to_anchor(points)
            distances = compare([place(graph, pose) for pose in poses], reference)
            ranked = []
            for score, pose, metric in zip(scores, poses, distances, strict=True):
                fingerprint = profile.state.contacts.fingerprint(pose, obs.roles)
                recall = contact_recovery(obs.footprints[metric["best_alternate"]], fingerprint)
                observed_anchors = obs.atom_footprints[metric["best_alternate"]]
                fitted_anchors = profile.state.contacts.atom_fingerprint(pose, obs.roles)
                anchors = len(observed_anchors & fitted_anchors) / len(observed_anchors) if observed_anchors else None
                ranked.append(dict(energy=float(score), heavy=len(names), rmsd=metric["rmsd_A"],
                                   recall=recall, anchor_recall=anchors, required=obs.required <= fingerprint,
                                   severe_clashes=profile.state.contacts.severe_clashes(pose, obs.roles)))
            found[name, seed] = ranked
    return found


def evaluate(strategy, profiles, observations, assay, controls, split, requirements):
    def calibrated(profile, heavy, energy, compound=False):
        model = profiles[profile]
        scale = (model.compound_normalizer if compound and model.compound_normalizer else model.normalizer)
        return standardize(energy, heavy, scale) if scale else -energy

    metrics = {}
    details = []
    keys = set().union(*(observations[key].keys() for key in strategy))
    for name, seed in sorted(keys):
        pool = [(calibrated(key, item["heavy"], item["energy"]), key, rank, item)
                for key in strategy for rank, item in enumerate(observations[key][name, seed])]
        ranked = sorted(pool, key=lambda item: (-item[0], item[2], item[1]))
        first = ranked[0][3]
        passed = (first["rmsd"] < 2. and first["recall"] >= requirements["contact_recall"]
                  and first["required"] and first["severe_clashes"] == 0)
        if first["anchor_recall"] is not None:
            passed = passed and first["anchor_recall"] >= requirements["anchor_recall"]
        details.append(dict(ligand=name, seed=seed, first=first, profile=ranked[0][1], pass_pose=passed,
                            best9_rmsd=min(row[3]["rmsd"] for row in ranked[:9])))
    metrics["pose_success"] = sum(row["pass_pose"] for row in details) / len(details) if details else None
    metrics["ranked_poses"] = details
    members = [(name, control) for name, control in controls.items() if control["split"] == split]
    scores = np.array([max(calibrated(key, *assay[key][name], compound=True) for key in strategy)
                       for name, _ in members])
    metrics.update(assay_metrics(members, scores))
    return metrics


def assay_metrics(members, scores):
    """Evaluate favorable scores with fractional credit for ties at the top tenth."""
    labels = np.array([c["label"] == "active" for _, c in members], dtype=bool)
    positive, negative = int(labels.sum()), len(labels) - int(labels.sum())
    metrics = dict(actives=positive, negatives=negative, auroc=None, early_enrichment=None,
                   control_scores=[dict(id=name, label=c["label"], score=float(score))
                                   for (name, c), score in zip(members, scores, strict=True)])
    if positive and negative:
        ranks = rankdata(scores)
        auc = (ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative)
        k = ceil(len(scores) * 0.1)
        cutoff = np.sort(scores)[-k]
        above, tied = scores > cutoff, scores == cutoff
        early = labels[above].sum() + labels[tied].sum() * (k - above.sum()) / tied.sum()
        metrics.update(auroc=float(auc), early_enrichment=float(early / k / labels.mean()))
    return metrics


def assay_checks(qualification, requirements):
    return {
        "enough_test_actives": qualification.get("actives", 0) >= requirements["test_actives"],
        "enough_test_negatives": qualification.get("negatives", 0) >= requirements["test_negatives"],
        "auroc": qualification.get("auroc") is not None and qualification["auroc"] >= requirements["auroc"],
        "early_enrichment": (qualification.get("early_enrichment") is not None
                             and qualification["early_enrichment"] >= requirements["early_enrichment"]),
    }


def select_strategy(profiles, poses, activity, controls, requirements, training):
    def metrics(strategy):
        result = evaluate(strategy, profiles, poses, activity, controls, "tune", requirements)
        training_metrics = evaluate(strategy, profiles, training, {}, {}, "train", requirements)
        result["training_pose_success"] = training_metrics["pose_success"]
        return result

    def rank(result):
        # Jointly optimize pose recovery and early screening. Break ties by AUROC.
        pose, enrichment, auc = (result[key] for key in ("pose_success", "early_enrichment", "auroc"))
        qualities = [v for v in (pose, None if enrichment is None else min(enrichment / 3, 1.), auc)
                     if v is not None]
        score = float(np.mean(qualities)) if qualities else 0.
        if pose is None and result["training_pose_success"] is not None:
            score = 0.8 * score + 0.2 * result["training_pose_success"]
        return score, auc or 0.

    candidates = [((key,), metrics((key,))) for key in profiles]
    top = max(candidates, key=lambda entry: rank(entry[1]))
    ensemble = list(top[0])
    if all(profile.normalizer is not None for profile in profiles.values()):
        chosen_states = {profiles[key].state.name for key in ensemble}
        while len(ensemble) < 3:
            additions = [(tuple(ensemble + [key]), metrics(tuple(ensemble + [key])))
                         for key, profile in profiles.items() if profile.state.name not in chosen_states]
            candidates.extend(additions)
            if not additions:
                break
            best = max(additions, key=lambda entry: rank(entry[1]))
            if rank(best[1]) <= rank(top[1]):
                break
            top = best
            ensemble = list(top[0])
            chosen_states.add(profiles[ensemble[-1]].state.name)
    return top[0], [{"profiles": keys, "metrics": outcome} for keys, outcome in candidates]


def prepare(args):
    args.output = args.output.resolve()
    args.binary = args.binary.resolve()
    args.pose_terms = args.pose_terms.resolve()
    args.prior = args.prior.resolve()
    spec = json.loads(args.manifest.read_text())
    args.size_adjustment = float(spec.get("size_adjustment", 1.))
    if not 0. <= args.size_adjustment <= 1.:
        raise ValueError("size_adjustment must be between 0 and 1")
    requirements = {**DEFAULT_REQUIREMENTS, **spec.get("requirements", {})}
    if (set(requirements) != set(DEFAULT_REQUIREMENTS)
            or any(not np.isfinite(v) or v < 0 for v in requirements.values())
            or any(requirements[key] > 1 for key in ("pose_success", "contact_recall", "anchor_recall", "auroc"))
            or min(requirements["test_actives"], requirements["test_negatives"]) < 1):
        raise ValueError("Invalid campaign qualification thresholds")
    args.output.mkdir(parents=True, exist_ok=False)
    base = args.manifest.resolve().parent
    states, anchor, center = prepare_states(args, spec, base)
    if "archive" in spec:
        write_json(args.output / "catalog.json",
                   build_catalog({**spec["archive"], "size": spec["size"]}, base, anchor, center))
    observed = load_observations(spec, base, states, anchor, center)
    controls = load_controls(spec, base, observed)
    profiles, compatibility = fit_profiles(args, spec, states, observed)
    tune_assay = {key: assay_batch(args, profile, controls, "tune") for key, profile in profiles.items()}
    tune_poses = {key: poses_for_split(args, profile, observed, "tune") for key, profile in profiles.items()}
    training_poses = {key: poses_for_split(args, profile, observed, "train") for key, profile in profiles.items()}
    strategy, tuning = select_strategy(profiles, tune_poses, tune_assay, controls, requirements, training_poses)
    baseline = next(iter(profiles))
    for key in set(strategy) | {baseline}:
        calibrate_compound_ranking(profiles[key], tune_assay[key], controls, args.size_adjustment)

    cache = args.output / "grid-cache"
    sealed = []
    for key in strategy:
        profile = profiles[key]
        path = args.output / "states" / profile.state.name / "qualified-candidate.fdweights"
        shutil.copyfile(profile.weights, path)
        profile.weights = path
        sealed.append(dict(name=key, pocket=profile.state.pocket, weights=str(path),
                           normalizer=profile.normalizer, weights_sha256=digest(path),
                           receptor_sha256=digest(profile.state.pocket["receptor"])))
        if profile.compound_normalizer is not None:
            sealed[-1]["compound_normalizer"] = profile.compound_normalizer
        if profile.state.pocket.get("hotspots"):
            sealed[-1]["hotspots_sha256"] = digest(profile.state.pocket["hotspots"])
        if profile.state.pocket.get("water_sites"):
            sealed[-1]["water_sites_sha256"] = digest(profile.state.pocket["water_sites"])
        if profile.state.pocket.get("contact_triplets"):
            sealed[-1]["contact_triplets_sha256"] = digest(profile.state.pocket["contact_triplets"])
        run_command(native_box(args.binary, profile.state.pocket, path, cache, args.threads) + ["--prepare-maps"])
    recipe = dict(schema=1, binary=str(args.binary), binary_sha256=digest(args.binary),
                  manifest_sha256=digest(args.manifest), profiles=sealed, starts=args.starts,
                  box_restart=args.box_restart, seeds=args.seeds, threads=args.threads,
                  size_adjustment=args.size_adjustment, requirements=requirements)
    write_json(args.output / "recipe.json", recipe)

    test_assay = {key: assay_batch(args, profiles[key], controls, "test") for key in strategy}
    test_poses = {key: poses_for_split(args, profiles[key], observed, "test") for key in strategy}
    qualification = evaluate(strategy, profiles, test_poses, test_assay, controls, "test", requirements)
    if baseline not in test_assay:
        test_assay[baseline] = assay_batch(args, profiles[baseline], controls, "test")
        test_poses[baseline] = poses_for_split(args, profiles[baseline], observed, "test")
    prior_metrics = evaluate((baseline,), profiles, test_poses, test_assay, controls, "test", requirements)
    checks = {
        "tuning_contains_active_and_negative_controls": all(profiles[key].normalizer for key in strategy)
        and any(c["split"] == "tune" and c["label"] == "active" for c in controls.values()),
        **assay_checks(qualification, requirements),
        "pose_success": qualification["pose_success"] is not None and qualification["pose_success"] >= requirements["pose_success"],
    }
    known_contacts = {}
    for name, obs in observed.items():
        if obs.split == "train":
            for site in set().union(*obs.footprints):
                known_contacts.setdefault(site, []).append(name)
    report = dict(qualified=all(checks.values()), checks=checks, recipe_sha256=digest(args.output / "recipe.json"),
                  training_compatibility=compatibility, tuning=tuning, qualification=qualification,
                  primary_prior=prior_metrics,
                  training_contact_support=[dict(residue=site, kind=kind, ligands=names)
                                            for (site, kind), names in sorted(known_contacts.items())],
                  interactions={name: [sorted(footprint) for footprint in obs.footprints]
                                for name, obs in observed.items()},
                  ligand_inputs={name: dict(sha256=digest(obs.ligand[0]),
                                            decoys={str(p): digest(p) for p in obs.decoys})
                                 for name, obs in observed.items()},
                  controls={name: {**info, "path": str(info["path"]), "sha256": digest(info["path"])}
                            for name, info in controls.items()})
    write_json(args.output / "report.json", report)
    print(f"{'Qualified' if report['qualified'] else 'Unqualified'} pocket report {args.output / 'report.json'}")


def validate_recipe(bundle):
    path = bundle / "recipe.json"
    recipe = json.loads(path.read_text())
    report = json.loads((bundle / "report.json").read_text())
    if recipe.get("schema") != 1 or not report["qualified"] or report["recipe_sha256"] != digest(path):
        raise ValueError("This recipe has no matching successful pocket qualification")
    if digest(recipe["binary"]) != recipe["binary_sha256"]:
        raise ValueError("The native binary changed since qualification")
    for item in recipe["profiles"]:
        if (digest(item["pocket"]["receptor"]) != item["receptor_sha256"]
                or digest(item["weights"]) != item["weights_sha256"]):
            raise ValueError(f"Prepared receptor or weights changed for {item['name']}")
        if item["pocket"].get("hotspots") and digest(item["pocket"]["hotspots"]) != item["hotspots_sha256"]:
            raise ValueError(f"Prepared interaction anchors changed for {item['name']}")
        if item["pocket"].get("water_sites") and digest(item["pocket"]["water_sites"]) != item["water_sites_sha256"]:
            raise ValueError(f"Prepared hydration sites changed for {item['name']}")
        if (item["pocket"].get("contact_triplets")
                and digest(item["pocket"]["contact_triplets"]) != item["contact_triplets_sha256"]):
            raise ValueError(f"Prepared contact triplets changed for {item['name']}")
    return recipe, report


def screen(args):
    bundle = args.bundle.resolve()
    recipe, _ = validate_recipe(bundle)
    args.binary = Path(recipe["binary"])
    for key in ("starts", "box_restart", "seeds", "threads"):
        setattr(args, key, recipe[key])
    args.output.mkdir(parents=True, exist_ok=False)
    cache = bundle / "grid-cache"
    outputs = []
    for item in recipe["profiles"]:
        destination = args.output / (item["name"] + ".tsv")
        batch_scores(args, item["pocket"], Path(item["weights"]), cache, args.library, destination)
        outputs.append(table(destination))
    temporary = args.output / "scores.partial"
    with temporary.open("x") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("index", "ligand", "heavy_atoms", "calibrated_score", "best_profile", "native_score"))
        for rows in zip_longest(*outputs):
            if any(row is None or row[:3] != rows[0][:3] for row in rows):
                raise ValueError("Native state score tables contain different ligand records")
            scores = [(standardize(row[3], row[2], item.get("compound_normalizer", item["normalizer"])),
                       item["name"], row[3])
                      for row, item in zip(rows, recipe["profiles"], strict=True)]
            writer.writerow((*rows[0][:3], *max(scores, key=lambda entry: entry[0])))
    temporary.rename(args.output / "scores.tsv")
    print(args.output / "scores.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("catalog", help="Find structures and bound components in local mmCIF files")
    inventory.add_argument("--receptor", type=Path, required=True)
    inventory.add_argument("--chain", default="")
    inventory.add_argument("--accession", required=True)
    inventory.add_argument("--center", type=float, nargs=3, required=True)
    inventory.add_argument("--size", type=float, nargs=3, default=[20.] * 3)
    inventory.add_argument("--archive", type=Path, nargs="+", required=True)
    inventory.add_argument("--output", type=Path, required=True)
    review = commands.add_parser("review", help="Measure recurring observed contacts across a pocket catalog")
    for name in ("catalog", "components", "receptor", "output"):
        review.add_argument("--" + name, type=Path, required=True)
    review.add_argument("--chain", default="")
    review.add_argument("--center", type=float, nargs=3, required=True)
    prep = commands.add_parser("prepare", help="Fit, tune, and qualify a pocket")
    for name in ("manifest", "binary", "pose-terms", "prior", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--protonate", type=Path, help="Fixed Dock histidine preparation executable")
    prep.add_argument("--starts", type=int, default=144)
    prep.add_argument("--box-restart", type=int, default=48)
    prep.add_argument("--threads", type=int, default=2)
    prep.add_argument("--rounds", type=int, default=2)
    prep.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    prep.add_argument("--regularization", type=float, default=0.6)
    prep.set_defaults(modes=9, seed=1, seed_training_poses="articulated", reference_weight=0.15)
    batch = commands.add_parser("screen", help="Dock a CCD library against a qualified pocket")
    for name in ("bundle", "library", "output"):
        batch.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "catalog":
            catalog(args)
        elif args.command == "review":
            review_catalog(args)
        elif args.command == "prepare":
            if (min(args.seeds) <= args.rounds or len(set(args.seeds)) != len(args.seeds)
                    or max(args.seeds) >= 1 << 64 or args.starts < 1 or args.box_restart < 0
                    or args.starts + args.box_restart > 100000 or not 1 <= args.threads <= 256
                    or args.rounds < 1 or not np.isfinite(args.regularization) or args.regularization <= 0):
                raise ValueError("Invalid search budgets or validation seeds")
            prepare(args)
        else:
            screen(args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(2, f"pocket-campaign: {exc}\n")


if __name__ == "__main__":
    main()
