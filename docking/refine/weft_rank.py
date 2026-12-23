"""Pair-aware ranking of matched ordinary and Weft native search shortlists."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import flotilla, precision, quay, sextant


ARMS = ("control", "weft")
POSES = 9
TERMS = len(sextant._terms())
BOX_WIDTH = 2 * (1 + TERMS) + 3
SITE_WIDTH = 2 * (16 + TERMS) + 14 + 3
SITE_RAW = 16 + TERMS
ATOM_DELTA_NAMES = tuple(name for name in flotilla.FEATURE_NAMES if name in (
    "atom_mean_nearest_receptor_A", "atom_min_nearest_receptor_A", "atom_mean_near_contact_mass",
    "atom_mean_shell_enclosure", "atom_max_max_vdw_overlap_A", "atom_mean_soft_overlap_A2",
    "atom_max_severe_overlap_count", "atom_mean_buried_ligand_polar_unsatisfied",
    "atom_max_aromatic_ring_face_max", "atom_max_salt_contact_max",
))
ATOM_DELTA = [flotilla.FEATURE_NAMES.index(name) for name in ATOM_DELTA_NAMES]
PAIR_NAMES = (
    "arm_is_weft", "present_control", "present_weft", "arm_rank_log", "arm_rank_fraction",
    "arm_ballast_first", "arm_ballast_second", "arm_ballast_first_standard", "arm_ballast_second_standard",
    "arm_ballast_mean", "arm_ballast_margin", "arm_ballast_selected", "cross_nearest_rmsd_A",
    "cross_nearest_rank_log", "cross_nearest_ballast", "cross_nearest_marker", "cross_ballast_difference",
    "incumbent_distance_A", "weft_winner_distance_A", "incumbent_ballast_difference",
)
DIAGNOSTIC_NAMES = (
    "query_heavy", "query_rotors", "search_budget", "weft_mappings", "weft_mapped_fraction",
    "weft_attempted_mappings", "weft_embedded", "weft_admissible", "weft_selected",
    "weft_best_target_rmsd_A", "weft_best_site_score", "weft_minimum_relative_energy", "weft_force_field",
)
NATIVE_NAMES = ("native_context_available", "native_rank_log", "native_rank_present", "native_baseline_rank_log",
                "native_baseline_rank_present", "native_evidence", "native_preference", "native_evidence_standard",
                "native_preference_standard")
FEATURE_NAMES = (flotilla.FEATURE_NAMES + tuple(f"site_{i}" for i in range(SITE_WIDTH))
                 + tuple(f"box_{i}" for i in range(BOX_WIDTH)) + NATIVE_NAMES + PAIR_NAMES + DIAGNOSTIC_NAMES
                 + tuple(f"incumbent_delta_site_{i}" for i in range(SITE_RAW))
                 + tuple(f"incumbent_delta_{name}" for name in ATOM_DELTA_NAMES))
GATE_COLUMNS = [i for i, name in enumerate(FEATURE_NAMES)
                if name in PAIR_NAMES or name in DIAGNOSTIC_NAMES or name in ATOM_DELTA_NAMES or name in NATIVE_NAMES
                or name.startswith("incumbent_delta_") or name in {f"site_{i}" for i in range(SITE_RAW)}]
GATE_NAMES = (tuple(f"old_{FEATURE_NAMES[i]}" for i in GATE_COLUMNS)
              + tuple(f"new_{FEATURE_NAMES[i]}" for i in GATE_COLUMNS)
              + tuple(f"change_{FEATURE_NAMES[i]}" for i in GATE_COLUMNS)
              + ("old_ranker_score", "new_ranker_score", "ranker_margin", "ranker_scaled_margin"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprints(binary, native, quay_model, ballast_models, ranker):
    return dict(binary=sha256(binary), native=sha256(native), quay=sha256(quay_model),
                ballast=[sha256(model) for model in ballast_models], ranker=sha256(ranker),
                weft=sha256(Path(__file__).with_name("weft.py")), grapnel=sha256(Path(__file__).with_name("grapnel.py")))


def rank_arm(receptor, ligand, pool, names, elements, points, marker_elements, prior,
             model_dir, native_path, quay_model, ballast_models):
    from . import ballast, binnacle, frontier

    if tuple(pool["ccd_names"]) != tuple(names):
        raise ValueError("Native archive atom order differs from prepared query")
    ranked = frontier.predict(receptor, ligand, pool, model_dir, native_path, elements=elements,
                              inlay=prior, quay_model=quay_model, threads=1)
    if len(ranked.xyz) != POSES or ranked.diagnostics.get("fallback") is not None:
        raise ValueError("Matched search did not produce the ordinary nine-pose shortlist")
    native = precision.library(native_path)
    atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
    physical = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
    energy = np.asarray(ranked.input_energy, dtype=np.float32)
    adjustment = np.asarray(ranked.diagnostics["atom_adjustment"], dtype=np.float32)
    displacement = np.asarray(ranked.diagnostics["displacement_A"], dtype=np.float32)
    site = quay.shortlist_features(ranked.xyz, elements, energy, physical, adjustment, displacement, points, marker_elements)
    box = quay.shortlist_features(ranked.xyz, elements, energy, physical, adjustment, displacement)
    rankings = [ballast.scores(model, atom, edges, site, site=True) for model in ballast_models]
    chosen = ballast.ensemble_choice(rankings)
    evidence, preference = np.asarray(pool["evidence"]), np.asarray(pool["preference"])
    native_ranks = []
    for order in (pool["ranked_indices"], pool["baseline_indices"]):
        order = np.asarray(order)
        ranks = np.full(len(evidence), len(order), dtype=np.int32)
        ranks[order] = np.arange(len(order))
        selected_ranks = ranks[ranked.indices]
        native_ranks.extend((np.log1p(selected_ranks), selected_ranks < len(order)))
    native_context = np.column_stack((np.ones(POSES), *native_ranks, evidence[ranked.indices], preference[ranked.indices],
                                      precision._scaled(evidence, .2)[ranked.indices], precision._scaled(preference, .2)[ranked.indices]))
    return dict(xyz=np.asarray(ranked.xyz, dtype=np.float32), atom_environment=atom.astype(np.float16), edges=edges,
                short_box=box, shortlist=site, energy=energy, atom_adjustment=adjustment, displacement_A=displacement,
                ballast_scores=np.stack([score for score, _, _ in rankings]),
                ballast_penalties=np.asarray([penalty for _, penalty, _ in rankings], dtype=np.float64),
                ballast_thresholds=np.asarray([threshold for _, _, threshold in rankings], dtype=np.float64),
                native_context=native_context.astype(np.float32), chosen=np.asarray(chosen, dtype=np.int32),
                raw_count=np.asarray(len(pool["poses_A"]), dtype=np.int32))


def generate(receptor, ligand, names, elements, marker, marker_elements, center, size, *, binary,
             native_path, model_dir, quay_model, ballast_models, ranker, budget="quarter", seed=17, limit=4):
    """Run matched native searches. Neither arm receives reference query coordinates."""
    from benchmarks.pose_ranking.archive import predict
    # Load the tree library before Torch on macOS.
    quay.load(str(Path(quay_model).resolve()))
    from . import rosette, weft
    import torch

    torch.set_num_threads(1)
    prior = rosette.Rosette(marker, marker_elements)
    with TemporaryDirectory(prefix="weft-pair-") as temporary:
        directory = Path(temporary)
        field = directory / "marker.txt"
        field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {int(element)}" for (x, y, z), element in
                                   zip(marker, marker_elements, strict=True)) + "\n")
        conditioned = directory / "conditioned.cif"
        diagnostics = weft.add_conformers(ligand, conditioned, marker, marker_elements, seed=seed, limit=limit)
        options = dict(seed=seed, threads=1, ranker=ranker, timeout=300, budget=budget,
                       site_field=field, site_strength=1.6, site_extra=True)
        def arm(search_ligand):
            pool = predict(binary, receptor, search_ligand, center, size, **options)
            return rank_arm(receptor, ligand, pool, names, elements, marker, marker_elements, prior,
                            model_dir, native_path, quay_model, ballast_models)
        ordinary = arm(ligand)
        identical = not diagnostics["selected"] and conditioned.read_bytes() == Path(ligand).read_bytes()
        alternate = ordinary if identical else arm(conditioned)
        diagnostics["identical_search"] = identical
    return {"control": ordinary, "weft": alternate}, diagnostics


def save_pair(path, arms, diagnostics, names, rotors, budget, family="", *, config=None):
    """Save exact candidate metadata; labels are optional and never used by feature extraction."""
    output = {f"{label}_{key}": value for label in ARMS for key, value in arms[label].items()}
    output.update(version=1, ccd_names=np.asarray(names), rotors=int(rotors), budget=budget, family=family,
                  diagnostics=json.dumps(diagnostics), configuration=json.dumps(config or {}, sort_keys=True))
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **output)
    temporary.replace(path)


def read_pair(path, *, labels=False):
    with np.load(path, allow_pickle=False) as data:
        if int(data["version"]) != 1:
            raise ValueError("Invalid paired Weft archive version")
        arms = {label: {key[len(label) + 1:]: data[key] for key in data.files
                        if key.startswith(label + "_") and (labels or key != label + "_rmsd")} for label in ARMS}
        result = dict(names=tuple(data["ccd_names"]), rotors=int(data["rotors"]), budget=str(data["budget"]),
                      family=str(data["family"]), diagnostics=json.loads(str(data["diagnostics"])),
                      configuration=json.loads(str(data["configuration"])))
    result["arms"] = arms
    return result


def diagnostic_values(diagnostics, heavy, rotors, budget):
    selected = diagnostics.get("selected", [])
    energy = diagnostics.get("independent_energy")
    relative = [row["energy"] - energy for row in selected if energy is not None and "energy" in row]
    return np.asarray([heavy, rotors, {"quarter": .25, "half": .5, "full": 1.}[budget],
                       diagnostics.get("mappings", 0), diagnostics.get("mapped_atoms", 0) / max(1, heavy),
                       diagnostics.get("attempted_mappings", 0), diagnostics.get("embedded", 0),
                       diagnostics.get("admissible", 0), len(selected),
                       min((row.get("target_rmsd_A", 0.) for row in selected), default=0.),
                       max((row.get("site_score", 0.) for row in selected), default=0.),
                       min(relative, default=0.), float(diagnostics.get("force_field") is not None)], dtype=np.float32)


@dataclass
class PairPool:
    values: np.ndarray
    xyz: np.ndarray
    origins: np.ndarray
    ranks: np.ndarray
    original_indices: np.ndarray
    incumbent: int
    weft_incumbent: int


def pair_features(arms, diagnostics, rotors, budget):
    """Keep exact per-arm metadata, deduplicate the geometry union and compare each arm to the incumbent."""
    atoms, sites, boxes, native_rows, xyz, raw, standards, means, chosen = [], [], [], [], [], [], [], [], []
    for label in ARMS:
        arm = arms[label]
        site, box = np.asarray(arm["shortlist"]), np.asarray(arm["short_box"])
        poses = np.asarray(arm["xyz"], dtype=np.float32)
        score, penalty = np.asarray(arm["ballast_scores"]), np.asarray(arm["ballast_penalties"])
        if (site.shape != (POSES, SITE_WIDTH) or box.shape != (POSES, BOX_WIDTH) or poses.ndim != 3
                or poses.shape[0] != POSES or poses.shape[2] != 3 or score.shape != (2, POSES) or penalty.shape != (2,)
                or not all(np.isfinite(value).all() for value in (site, box, poses, score, penalty))):
            raise ValueError("Invalid exact nine-pose arm features")
        selected = int(arm["chosen"])
        if not 0 <= selected < POSES:
            raise ValueError("Arm incumbent index is out of range")
        summary = flotilla.summarize(arm["atom_environment"], site[:, :flotilla.MARKER_WIDTH])
        if len(summary) != POSES or arm["atom_environment"].shape[1] != poses.shape[1]:
            raise ValueError("Arm geometry and atom environments do not align")
        standardized = np.stack([precision._scaled(values - weight * np.log1p(np.arange(POSES)), .2)
                                 for values, weight in zip(score, penalty, strict=True)], axis=1)
        atoms.append(summary)
        sites.append(site)
        boxes.append(box)
        native_context = np.asarray(arm.get("native_context", np.zeros((POSES, len(NATIVE_NAMES)))), dtype=np.float32)
        if native_context.shape != (POSES, len(NATIVE_NAMES)) or not np.isfinite(native_context).all():
            raise ValueError("Invalid underlying native archive rank and score context")
        native_rows.append(native_context)
        xyz.append(poses)
        raw.append(score.T)
        standards.append(standardized)
        means.append(standardized.mean(1))
        chosen.append(selected)
    if xyz[0].shape != xyz[1].shape:
        raise ValueError("Matched arms changed the query atom geometry shape")

    cross = np.sqrt(np.square(xyz[0][:, None] - xyz[1][None]).sum(-1).mean(-1))
    coords = np.ascontiguousarray(np.concatenate(xyz), dtype=np.float32)
    coords[coords == 0.] = 0.
    unique, mapping, keep = {}, [], []
    for i, pose in enumerate(coords):
        identity = pose.tobytes()
        if identity not in unique:
            unique[identity] = len(keep)
            keep.append(i)
        mapping.append(unique[identity])
    mapping, keep = np.asarray(mapping), np.asarray(keep)
    arms_present = np.zeros((len(keep), 2), dtype=bool)
    for i, index in enumerate(mapping):
        arms_present[index, i // POSES] = True
    incumbent_raw, alternate_raw = chosen[0], POSES + chosen[1]
    pairs = []
    rank = np.arange(POSES)
    for i in (0, 1):
        other = 1 - i
        distance = cross if i == 0 else cross.T
        nearest = distance.argmin(1)
        own_rows = np.arange(i * POSES, (i + 1) * POSES)
        pairs.append(np.column_stack((np.full(POSES, i), arms_present[mapping[own_rows]], np.log1p(rank), rank / (POSES - 1),
                                      raw[i], standards[i], means[i], means[i] - means[i][chosen[i]], rank == chosen[i],
                                      distance[rank, nearest], np.log1p(nearest), means[other][nearest], sites[other][nearest, 0],
                                      means[i] - means[other][nearest],
                                      np.sqrt(np.square(xyz[i] - coords[incumbent_raw]).sum(-1).mean(-1)),
                                      np.sqrt(np.square(xyz[i] - coords[alternate_raw]).sum(-1).mean(-1)),
                                      means[i] - means[0][chosen[0]])))
    diagnostics = diagnostic_values(diagnostics, coords.shape[1], rotors, budget)
    atom_rows, site_rows, box_rows = map(np.concatenate, (atoms, sites, boxes))
    values = np.column_stack((atom_rows, site_rows, box_rows, np.concatenate(native_rows), np.concatenate(pairs),
                              np.broadcast_to(diagnostics, (2 * POSES, len(diagnostics))),
                              site_rows[:, :SITE_RAW] - site_rows[incumbent_raw, :SITE_RAW],
                              atom_rows[:, ATOM_DELTA] - atom_rows[incumbent_raw, ATOM_DELTA]))
    if values.shape[1] != len(FEATURE_NAMES) or not np.isfinite(values).all():
        raise ValueError("Incompatible or nonfinite paired Weft feature matrix")
    return PairPool(np.ascontiguousarray(values[keep], dtype=np.float32), coords[keep], keep // POSES,
                    keep % POSES, keep, int(mapping[incumbent_raw]), int(mapping[alternate_raw]))


def gate_features(pool, scores, candidate):
    previous, proposed = pool.values[pool.incumbent, GATE_COLUMNS], pool.values[candidate, GATE_COLUMNS]
    margin = flotilla.gate_margins(scores, pool.incumbent, candidate)
    return np.asarray(np.r_[previous, proposed, proposed - previous, scores[pool.incumbent], scores[candidate],
                            margin["absolute"], margin["standardized"]], dtype=np.float32)


@lru_cache(maxsize=4)
def load(path, gate=False):
    import lightgbm

    model = lightgbm.Booster(model_file=str(path))
    expected = GATE_NAMES if gate else FEATURE_NAMES
    if tuple(model.feature_name()) != expected:
        raise ValueError("Incompatible paired Weft model feature schema")
    return model


def gate_value(rule, pool, scores, candidate, gate):
    if rule["metric"] == "gate":
        if gate is None:
            raise ValueError("Paired Weft confidence gate checkpoint is missing")
        return float(gate.predict(gate_features(pool, scores, candidate)[None], num_threads=1)[0])
    return flotilla.gate_margins(scores, pool.incumbent, candidate)[rule["metric"]]


def accept(rule, value, margin, candidate, incumbent):
    return (candidate != incumbent and rule["threshold"] is not None and value >= rule["threshold"]
            and (rule["metric"] == "gate" or margin > 0.))


def select(model, pool, receipt):
    model = Path(model).resolve()
    scores = load(str(model)).predict(pool.values, num_threads=1)
    candidate = flotilla.choose(pool.values, scores, pool.xyz)
    rule = receipt["rule"]
    gate = load(str(model.with_name(model.stem + "-gate.txt")), True) if rule["metric"] == "gate" else None
    value = gate_value(rule, pool, scores, candidate, gate)
    margin = float(scores[candidate] - scores[pool.incumbent])
    replaced = accept(rule, value, margin, candidate, pool.incumbent)
    return dict(candidate=candidate, incumbent=pool.incumbent, weft=pool.weft_incumbent,
                gated=candidate if replaced else pool.incumbent, replaced=replaced, value=value,
                margin=margin)
