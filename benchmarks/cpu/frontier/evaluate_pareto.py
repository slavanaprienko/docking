"""Evaluate Trim search-budget and shortlist profiles on matched prepared inputs."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import math
from tempfile import TemporaryDirectory
import time

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from benchmarks.cpu.frontier.synthesize import MODELS, NATIVE, ROOT, placed, write_and_correct
from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, binnacle, frontier, loom, precision, quay, rigging, rosette, weft
from docking.refine.choice._site_inputs import Receptor


RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()


@dataclass(frozen=True)
class Settings:
    root: Path
    binary: Path
    native: Path
    quay: Path
    spinnaker: Path | None
    ballast_models: tuple[Path, ...]
    output: Path
    budget: str
    weft: bool
    weft_min_rotors: int
    weft_max_rotors: int | None
    loom: bool = False
    rigging_model: Path | None = None
    sieve_model: Path | None = None
    braid_model: Path | None = None
    ranker: Path = RANKER
    models: Path = MODELS
    raw_root: Path | None = None
    conditioning_timeout: float | None = None


def case_order(row):
    return hashlib.sha256(("pareto17/" + row["panel"] + "/" + row["key"]).encode()).digest()


def timing_sample(rows, limit=60):
    """Equal panel representation with occupied and box cases interleaved."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=case_order):
        groups[row["panel"]][bool(row["site"])].append(row)
    panels = []
    for panel in sorted(groups):
        strata = list(groups[panel].values())
        panels.append([group[j] for j in range(max(map(len, strata))) for group in strata if j < len(group)])
    return [group[j] for j in range(max(map(len, panels), default=0)) for group in panels if j < len(group)][:limit]


def eligible_rotors(rotors, minimum, maximum):
    return rotors >= minimum and (maximum is None or rotors <= maximum)


def eligible_cases(rows, root, minimum, maximum):
    selected = []
    for row in rows:
        if not row["site"] or row.get("status", "included") != "included":
            continue
        path = root / "allowed" / row["panel"] / row["key"] / "ligand.cif"
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(path)).sole_block())[0])
        rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
        if eligible_rotors(rotors, minimum, maximum):
            selected.append(dict(row, rotors=rotors))
    return selected


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


@lru_cache(maxsize=1)
def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def save_pool(root, panel, key, pool):
    directory = root / panel / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pool.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as previous:
            if set(previous.files) != set(pool) or any(not np.array_equal(previous[name], value) for name, value in pool.items()):
                raise ValueError("Existing raw pool differs from this fresh search")
    else:
        temporary = directory / "pool.partial.npz"
        np.savez_compressed(temporary, **pool)
        temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output_graph(path, query):
    """Keep the released SDF chemistry, explicitly in the archive's query order."""
    molecule = Chem.SDMolSupplier(str(path))[0]
    if molecule is None or molecule.GetNumAtoms() != query.GetNumAtoms() or molecule.GetNumBonds() != query.GetNumBonds():
        raise ValueError("Prepared SDF and query CCD graph differ")
    # The standard prepared inputs already use the CCD atom order. Preserve
    # that exact graph and its serialization whenever the order agrees.
    def signature(graph):
        atoms = tuple((atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope()) for atom in graph.GetAtoms())
        bonds = sorted((min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
                        max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), str(bond.GetBondType()))
                       for bond in graph.GetBonds())
        return atoms, bonds
    if signature(molecule) == signature(query):
        return molecule
    match = molecule.GetSubstructMatch(query, useChirality=True)
    if len(match) != query.GetNumAtoms():
        raise ValueError("Prepared SDF changed the query chemistry")
    molecule = Chem.RenumberAtoms(molecule, list(match))
    if signature(molecule) != signature(query):
        raise ValueError("Prepared SDF changed the query atom or bond types")
    return molecule


def save_shortlist(directory, stem, graph, ranked):
    """Use the query graph in archive atom order and preserve per-pose metadata."""
    count = len(ranked.xyz)
    metadata = dict(ranked.diagnostics, original_energy=np.asarray(ranked.input_energy).tolist())
    if (not 1 <= count <= 9 or np.asarray(ranked.xyz).shape != (count, graph.GetNumAtoms(), 3)
            or not np.isfinite(ranked.xyz).all()):
        raise ValueError("Invalid returned shortlist coordinates")
    for key in ("original_energy", "atom_adjustment", "displacement_A"):
        values = np.asarray(metadata[key])
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid per-pose ranking metadata {key}")
    directory.mkdir(exist_ok=True)
    with Chem.SDWriter(str(directory / f"{stem}.sdf")) as writer:
        for xyz in ranked.xyz:
            writer.write(placed(graph, xyz))
    name = "ranking.json" if stem == "poses" else f"{stem}-ranking.json"
    atomic_json(directory / name, metadata)


def copy_choice(directory, source, target):
    for suffix in (".sdf", "-fender.sdf"):
        shutil.copyfile(directory / f"{source}{suffix}", directory / f"{target}{suffix}")


def calibrated_choice(ranking):
    scores, penalty, threshold = ranking
    adjusted = scores - penalty * np.log1p(np.arange(len(scores)))
    best = int(np.argmax(adjusted))
    return best if adjusted[best] - adjusted[0] >= threshold else 0


def ballast_choice(rankings):
    if not rankings:
        return 0
    return calibrated_choice(rankings[0]) if len(rankings) == 1 else ballast.ensemble_choice(rankings)


def ballot(models, receptor, ligand, names, ranked, elements, marker, marker_elements, native_path):
    if not models or len(ranked.xyz) < 2:
        return 0
    native = precision.library(native_path)
    atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
    physical = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
    features = quay.shortlist_features(
        ranked.xyz, elements, ranked.input_energy, physical,
        np.asarray(ranked.diagnostics["atom_adjustment"]),
        np.asarray(ranked.diagnostics["displacement_A"]), marker, marker_elements)
    rankings = [ballast.scores(model, atom, edges, features, site=marker is not None) for model in models]
    return ballast_choice(rankings)


def joint_ballot(settings, receptor, ligand, names, ranked, elements, marker, marker_elements):
    """Evaluate both selectors from one native atom and physics feature pass."""
    choices = {"rigging": 0}
    if settings.ballast_models:
        choices.update(ballast=0, ensemble=0)
    if len(ranked.xyz) < 2:
        return choices, dict.fromkeys(choices, 0.)
    start = time.perf_counter()
    native = precision.library(settings.native)
    atom, edges, box, geometry, context = rigging.coordinate_contexts(
        receptor, ligand, names, ranked.xyz, elements, ranked.input_energy,
        np.asarray(ranked.diagnostics["atom_adjustment"]),
        np.asarray(ranked.diagnostics["displacement_A"]), native=native,
        marker=marker, marker_elements=marker_elements)
    context_seconds = time.perf_counter() - start
    begin = time.perf_counter()
    rankings = [ballast.scores(model, atom, edges, context, site=marker is not None)
                for model in settings.ballast_models]
    timings = {}
    if rankings:
        choices["ballast"] = ballast_choice(rankings)
        timings["ballast"] = context_seconds + time.perf_counter() - begin
    ballast_seconds = time.perf_counter() - begin if rankings else 0.
    begin = time.perf_counter()
    score = rigging.scores(settings.rigging_model, atom, edges, box, geometry, metadata_available=True)
    choices["rigging"] = calibrated_choice(score)
    rigging_seconds = time.perf_counter() - begin
    timings["rigging"] = context_seconds + rigging_seconds
    if rankings:
        begin = time.perf_counter()
        choices["ensemble"] = ballast.ensemble_choice([*rankings, score])
        timings["ensemble"] = context_seconds + ballast_seconds + rigging_seconds + time.perf_counter() - begin
    return choices, timings


def rank_arm(label, stem, ranked, ranking_seconds, settings, receptor, ligand, graph, molecule, names,
             elements, marker, marker_elements, rec, destination, case_start):
    """Report uncorrected shortlist, first-mode correction, and optional Ballast choice."""
    begin = time.perf_counter()
    ballast_label = "ballast" if label == "quay" else f"{label}-ballast"
    first_start = time.perf_counter()
    first = write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, label)
    first_refinement_seconds = time.perf_counter() - first_start
    first_ready_wall = time.perf_counter() - case_start
    chosen = 0
    selection_seconds = 0.
    accurate_refinement_seconds = first_refinement_seconds
    accurate_ready_wall = first_ready_wall
    selected = first
    extra_choices, extra_timings = {}, {}
    if settings.rigging_model is not None:
        extra_choices, extra_timings = joint_ballot(settings, receptor, ligand, names, ranked,
                                                    elements, marker, marker_elements)
    if settings.ballast_models:
        if settings.rigging_model is None:
            selection_start = time.perf_counter()
            chosen = ballot(settings.ballast_models, receptor, ligand, names, ranked, elements,
                            marker, marker_elements, settings.native)
            selection_seconds = time.perf_counter() - selection_start
        else:
            chosen = extra_choices["ballast"]
            selection_seconds = extra_timings["ballast"]
        if chosen:
            physical_start = time.perf_counter()
            selected = write_and_correct(placed(molecule, ranked.xyz[chosen]), graph, rec, destination, ballast_label)
            accurate_refinement_seconds = time.perf_counter() - physical_start
        else:
            copy_choice(destination, label, ballast_label)
        accurate_ready_wall = time.perf_counter() - case_start
    written = {0: (label, first, first_refinement_seconds)}
    if chosen:
        written[chosen] = (ballast_label, selected, accurate_refinement_seconds)
    selectors = {}
    selections = {"ballast": chosen + 1}
    for method in ("rigging", "ensemble"):
        if method not in extra_choices:
            continue
        index = extra_choices[method]
        name = f"{label}-{method}"
        if index in written:
            previous_name, repaired, refinement_seconds = written[index]
            copy_choice(destination, previous_name, name)
        else:
            physical_start = time.perf_counter()
            repaired = write_and_correct(placed(molecule, ranked.xyz[index]), graph, rec, destination, name)
            refinement_seconds = time.perf_counter() - physical_start
            written[index] = (name, repaired, refinement_seconds)
        selections[method] = index + 1
        selectors[method] = dict(rank=index + 1, selection_seconds=extra_timings[method],
                                 refinement_seconds=refinement_seconds,
                                 ready_wall_seconds=time.perf_counter() - case_start, repair=repaired)
    serialization_start = time.perf_counter()
    save_shortlist(destination / "shortlist", stem, molecule, ranked)
    return dict(raw_poses=len(ranked.xyz), chosen=chosen + 1, selections=selections, selectors=selectors,
                fallback=ranked.diagnostics.get("fallback"), ranking_seconds=ranking_seconds,
                selection_seconds=selection_seconds, first_refinement_seconds=first_refinement_seconds,
                accurate_refinement_seconds=accurate_refinement_seconds,
                first_ready_wall_seconds=first_ready_wall, accurate_ready_wall_seconds=accurate_ready_wall,
                serialization_seconds=time.perf_counter() - serialization_start,
                quay_repair=first, ballast_repair=selected, seconds=ranking_seconds + time.perf_counter() - begin)


def profile(arm, label, common_seconds, *, accurate=False, ballast_enabled=False):
    selected = accurate and ballast_enabled
    filename = ("ballast" if label == "quay" else f"{label}-ballast") if selected else label
    selection_seconds = arm["selection_seconds"] if selected else 0.
    refinement_seconds = arm["accurate_refinement_seconds"] if selected else arm["first_refinement_seconds"]
    return dict(choice=filename, shortlist="poses" if label == "quay" else label,
                rank=arm["chosen"] if selected else 1, ranking_seconds=arm["ranking_seconds"],
                selection_seconds=selection_seconds, refinement_seconds=refinement_seconds,
                stage_sum_seconds=common_seconds + arm["ranking_seconds"] + selection_seconds + refinement_seconds,
                ready_wall_seconds=arm["accurate_ready_wall_seconds"] if selected else arm["first_ready_wall_seconds"])


def selector_profile(arm, label, method, common_seconds):
    details = arm["selectors"][method]
    selection_seconds, refinement_seconds = details["selection_seconds"], details["refinement_seconds"]
    return dict(choice=f"{label}-{method}", shortlist="poses" if label == "quay" else label,
                rank=details["rank"], ranking_seconds=arm["ranking_seconds"],
                selection_seconds=selection_seconds, refinement_seconds=refinement_seconds,
                stage_sum_seconds=common_seconds + arm["ranking_seconds"] + selection_seconds + refinement_seconds,
                ready_wall_seconds=details["ready_wall_seconds"])


def condition_query(method, ligand, destination, marker, elements, timeout=None):
    """Generate conditioned frames, with an optional isolated wall-time bound."""
    if timeout is None:
        generator = loom if method == "loom" else weft
        return generator.add_conformers(ligand, destination, marker, elements, seed=17)
    marker_path = destination.with_suffix(".npz")
    receipt = destination.with_suffix(".json")
    np.savez(marker_path, points=marker, elements=elements)
    try:
        subprocess.run(
            [sys.executable, "-m", "benchmarks.cpu.frontier.condition_query", method,
             str(ligand), str(destination), str(marker_path), str(receipt)],
            check=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        destination.unlink(missing_ok=True)
        return None
    return json.loads(receipt.read_text())


def run(request):
    row, settings = request
    torch.set_num_threads(1)
    panel, key = row["panel"], row["key"]
    source = settings.root / "allowed" / panel / key
    destination = settings.output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    result = dict(status=0, budget=settings.budget, site=bool(row["site"]), cpu=cpu_name(), host=platform.node(),
                  ranker="braid" if settings.braid_model else "sieve-quay" if settings.sieve_model else "quay")
    if row.get("status", "included") != "included":
        result.update(status=125, stage="preparation", error=row.get("error") or row["status"], seconds=None)
        atomic_json(receipt, result)
        return panel, key, "preparation_failed", result["error"]
    try:
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        molecule = output_graph(source / "poses.sdf", graph)
        rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
        result["rotors"] = rotors
        marker, marker_elements, prior = None, None, None
        if row["site"]:
            with np.load(source / "marker.npz", allow_pickle=False) as data:
                marker, marker_elements = data["points"], data["elements"]
            prior = rosette.Rosette(marker, marker_elements)
        rec = Receptor.from_cif(receptor)
        conditioned = (settings.weft or settings.loom) and prior is not None and eligible_rotors(
            rotors, settings.weft_min_rotors, settings.weft_max_rotors)
        result["weft_eligible"] = conditioned
        result["conditioning_method"] = ("loom" if settings.loom else "weft") if conditioned else None
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            options = dict(seed=17, threads=1, ranker=settings.ranker, timeout=300, budget=settings.budget)
            if prior is not None:
                field = directory / "marker.txt"
                if "source_panel" in row:
                    field.write_text("\n".join(" ".join(map(str, [*xyz, int(element)]))
                                               for xyz, element in zip(marker, marker_elements, strict=True)) + "\n")
                else:
                    field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {int(element)}"
                                               for (x, y, z), element in zip(marker, marker_elements, strict=True)))
                options.update(site_field=field, site_strength=1.6, site_extra=True)
            result["preparation_seconds"] = time.perf_counter() - start
            search_ligand = ligand
            generation_seconds = 0.
            if conditioned:
                generation_start = time.perf_counter()
                search_ligand = directory / "conditioned.cif"
                generation = condition_query(result["conditioning_method"], ligand, search_ligand,
                                             marker, marker_elements, settings.conditioning_timeout)
                generation_seconds = time.perf_counter() - generation_start
                if generation is None:
                    result["conditioning_fallback"] = dict(reason="timeout", timeout_seconds=settings.conditioning_timeout,
                                                           method=result["conditioning_method"])
                    search_ligand = ligand
                    conditioned = False
                else:
                    result[result["conditioning_method"] + "_generation"] = dict(
                        generation, conformers=len(generation["selected"]))
            result["generation_seconds"] = generation_seconds
            native_start = time.perf_counter()
            pool = predict(settings.binary, receptor, search_ligand, row["center"], row["size"], **options)
            result["native_seconds"] = time.perf_counter() - native_start
            result["candidates"] = len(pool["poses_A"])
            if tuple(pool["ccd_names"]) != names:
                raise ValueError("Native archive changed the exact query atom order")
            if settings.raw_root is not None:
                result["raw_pool_sha256"] = save_pool(settings.raw_root, panel, key, pool)

            # Both ranking variants consume the same native pool. Weft changes
            # only the search CCD; the learned models see the ordinary query.
            rank_start = time.perf_counter()
            ranked = frontier.predict(receptor, ligand, pool, settings.models, settings.native,
                                      inlay=prior, elements=elements, quay_model=settings.quay if prior is not None else None,
                                      sieve_model=settings.sieve_model, braid_model=settings.braid_model,
                                      wide_rank=prior is None and settings.sieve_model is None, threads=1)
            base = rank_arm("quay", "poses", ranked, time.perf_counter() - rank_start, settings, receptor,
                            ligand, graph, molecule, names, elements, marker, marker_elements, rec, destination, start)
            result["quay"] = base
            result["poses"] = base  # Canonical stem used by saved-shortlist evaluators.
            last = base
            accurate_label = "quay"
            use_spinnaker = settings.spinnaker is not None and prior is not None and not conditioned
            result["spinnaker_used"] = use_spinnaker
            if settings.spinnaker is not None:
                if use_spinnaker:
                    rank_start = time.perf_counter()
                    wider = frontier.predict(receptor, ligand, pool, settings.models, settings.native,
                                             inlay=prior, elements=elements, quay_model=settings.quay,
                                             spinnaker_model=settings.spinnaker, threads=1)
                    last = rank_arm("spinnaker", "spinnaker", wider, time.perf_counter() - rank_start, settings,
                                    receptor, ligand, graph, molecule, names, elements, marker, marker_elements, rec,
                                    destination, start)
                    accurate_label = "spinnaker"
                else:
                    # Preserve the composed Weft/Quay and ordinary box-wide
                    # branches without repeating equivalent ranking work.
                    copy_choice(destination, "quay", "spinnaker")
                    if settings.ballast_models:
                        copy_choice(destination, "ballast", "spinnaker-ballast")
                    for method in base["selectors"]:
                        copy_choice(destination, f"quay-{method}", f"spinnaker-{method}")
                    shortlist = destination / "shortlist"
                    shutil.copyfile(shortlist / "poses.sdf", shortlist / "spinnaker.sdf")
                    shutil.copyfile(shortlist / "ranking.json", shortlist / "spinnaker-ranking.json")
                    last = dict(base, reused_quay=True)
                result["spinnaker"] = last

            common = result["preparation_seconds"] + generation_seconds + result["native_seconds"]
            fast = profile(base, "quay", common)
            accurate = profile(last, accurate_label, common, accurate=True, ballast_enabled=bool(settings.ballast_models))
            copy_choice(destination, fast["choice"], "fast")
            copy_choice(destination, accurate["choice"], "accurate")
            result["profiles"] = dict(fast=fast, accurate=accurate)
            for method in last["selectors"]:
                selected = selector_profile(last, accurate_label, method, common)
                copy_choice(destination, selected["choice"], method)
                result["profiles"][method] = selected
        result["prepared_wall_seconds"] = time.perf_counter() - start
        result["seconds"] = result["prepared_wall_seconds"]
        atomic_json(receipt, result)
        return panel, key, "ok", result["candidates"], accurate["rank"], round(result["seconds"], 3)
    except Exception as error:
        elapsed = time.perf_counter() - start
        result.update(status=1, stage="engine", error=repr(error), prepared_wall_seconds=elapsed, seconds=elapsed)
        atomic_json(receipt, result)
        return panel, key, "failed", repr(error)


def timing_summary(rows, output):
    groups = defaultdict(list)
    failures = 0
    for row in rows:
        path = output / row["panel"] / row["key"] / "result.json"
        if not path.is_file():
            failures += 1
            continue
        data = json.loads(path.read_text())
        if data["status"] != 0:
            failures += 1
            continue
        groups["all"].append(data)
        groups[row["panel"]].append(data)
    def statistics(values):
        return dict(mean=float(np.mean(values)), median=float(np.median(values)), p90=float(np.quantile(values, .9)))
    summaries = {}
    for panel, cases in groups.items():
        summary = {key: statistics([case[key] for case in cases]) for key in
                   ("preparation_seconds", "generation_seconds", "native_seconds", "prepared_wall_seconds")}
        for profile_name in cases[0]["profiles"]:
            summary[profile_name] = {key: statistics([case["profiles"][profile_name][key] for case in cases])
                                     for key in ("ranking_seconds", "selection_seconds", "refinement_seconds",
                                                 "stage_sum_seconds", "ready_wall_seconds")}
        summary["cases"] = len(cases)
        summaries[panel] = summary
    atomic_json(output / "timing.json", dict(requested=len(rows), failures=failures, groups=summaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--budget", choices=("quarter", "half", "full"), required=True)
    parser.add_argument("--quay", type=Path, default=ROOT / "quay-2807.txt")
    parser.add_argument("--spinnaker", type=Path)
    parser.add_argument("--sieve", type=Path, help="Optional learned full-archive candidate preservation")
    parser.add_argument("--braid", type=Path, help="Optional chemical ranker matching the frozen Sieve checkpoint")
    parser.add_argument("--ballast", type=Path, action="append", default=[], help="Repeat for a Ballast ensemble")
    parser.add_argument("--other-ballast", type=Path)
    parser.add_argument("--rigging", type=Path, help="Evaluate Rigging alone and, with Ballast, their standardized ensemble")
    conditioning = parser.add_mutually_exclusive_group()
    conditioning.add_argument("--weft", action="store_true", help="Condition occupied queries within the RDKit rotor range")
    conditioning.add_argument("--loom", action="store_true", help="Condition occupied queries on compatible distant scaffold islands")
    parser.add_argument("--conditioning-timeout", type=float,
                        help="Bound optional Weft/Loom generation in seconds; fall back to the original CCD")
    parser.add_argument("--weft-min-rotors", type=int, default=9)
    parser.add_argument("--weft-max-rotors", type=int)
    parser.add_argument("--only-weft-eligible", action="store_true",
                        help="Evaluate only occupied cases inside the specified RDKit rotor range")
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--ranker", type=Path, default=RANKER)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-raw", action="store_true", help="Save fresh label-free pools under a separate research root")
    parser.add_argument("--raw-root", type=Path, help="Explicit destination for fresh raw pools")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timing-sample", action="store_true", help="Evaluate a fixed 60-case panel-stratified sample sequentially")
    args = parser.parse_args()
    args.weft = args.weft or (args.only_weft_eligible and not args.loom)
    models = tuple(args.ballast + ([args.other_ballast] if args.other_ballast else []))
    if not 1 <= args.workers <= 256 or args.limit < 0 or len(models) > 2 or len(set(models)) != len(models):
        parser.error("Invalid worker count, case limit or Ballast checkpoints")
    if args.weft_min_rotors < 0 or (args.weft_max_rotors is not None and args.weft_max_rotors < args.weft_min_rotors):
        parser.error("Weft rotor range must be nonnegative and ordered")
    if args.conditioning_timeout is not None and (not math.isfinite(args.conditioning_timeout)
                                                   or args.conditioning_timeout <= 0):
        parser.error("Conditioning timeout must be finite and positive")
    if args.braid and not args.sieve:
        parser.error("Braid requires its frozen Sieve checkpoint")
    if args.sieve and args.spinnaker:
        parser.error("Sieve and Spinnaker use different candidate sets")
    if (args.sieve or args.braid or args.save_raw or args.raw_root or args.conditioning_timeout is not None) and args.output is None:
        parser.error("Choose an explicit output for new candidate or archive experiments")
    roster = args.roster or args.root / "tessera-boxes.json"
    rows = json.loads(roster.read_text())
    if args.only_weft_eligible:
        rows = eligible_cases(rows, args.root, args.weft_min_rotors, args.weft_max_rotors)
    rows = timing_sample(rows) if args.timing_sample else sorted(rows, key=case_order)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        parser.error("No prepared cases selected")
    if len({(row["panel"], row["key"]) for row in rows}) != len(rows):
        parser.error("Duplicated prepared case in roster")
    suffix = ""
    if args.only_weft_eligible:
        upper = str(args.weft_max_rotors) if args.weft_max_rotors is not None else "plus"
        suffix = f"-rotors{args.weft_min_rotors}-{upper}"
    method = "-loom" if args.loom else "-weft" if args.weft else ""
    output = args.output or args.root / ("pareto-" + args.budget + method + ("-rigging" if args.rigging else "")
                                         + suffix + ("-timing" if args.timing_sample else ""))
    output.mkdir(parents=True, exist_ok=True)
    quay_hash = hashlib.sha256(args.quay.read_bytes()).hexdigest()
    if args.spinnaker is not None and args.spinnaker.with_suffix(".json").is_file():
        teacher = json.loads(args.spinnaker.with_suffix(".json").read_text())["teacher_sha256"]
        if teacher != quay_hash:
            parser.error("Spinnaker teacher checkpoint mismatch")
    raw_root = args.raw_root or (args.root / "raw-pools" if args.save_raw else None)
    if raw_root is not None and args.raw_root is None and not (args.root / "preparation-plan.json").is_file():
        parser.error("Choose an explicit --raw-root outside previously generated archive trees")
    settings = Settings(args.root.resolve(), args.binary.resolve(), args.native.resolve(), args.quay.resolve(),
                        args.spinnaker.resolve() if args.spinnaker else None, tuple(path.resolve() for path in models),
                        output.resolve(), args.budget, args.weft, args.weft_min_rotors, args.weft_max_rotors, args.loom,
                        args.rigging.resolve() if args.rigging else None,
                        args.sieve.resolve() if args.sieve else None, args.braid.resolve() if args.braid else None,
                        args.ranker.resolve(), args.models.resolve(), raw_root.resolve() if raw_root else None,
                        args.conditioning_timeout)
    workers = 1 if args.timing_sample else args.workers
    paths = (args.binary, args.native, args.ranker, args.quay, *models,
             *((args.spinnaker,) if args.spinnaker else ()), *((args.rigging,) if args.rigging else ()))
    for candidate in (args.sieve, args.braid):
        if candidate is not None:
            paths += (candidate, candidate.with_suffix(".json"))
    configuration = dict(budget=args.budget, seed=17, weft=args.weft, workers=workers,
                         weft_min_rotors=args.weft_min_rotors, weft_max_rotors=args.weft_max_rotors,
                         only_weft_eligible=args.only_weft_eligible,
                         timing_sample=args.timing_sample, root=str(settings.root),
                         roster_sha256=hashlib.sha256(roster.read_bytes()).hexdigest(),
                         input_sha256={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    if args.conditioning_timeout is not None:
        configuration["conditioning_timeout"] = args.conditioning_timeout
    if args.loom:
        configuration["loom"] = True
    if args.rigging:
        configuration["rigging"] = str(settings.rigging_model)
    if args.sieve:
        configuration["sieve"] = str(settings.sieve_model)
    if args.braid:
        configuration["braid"] = str(settings.braid_model)
    if args.models.resolve() != MODELS or "source_panel" in rows[0]:
        configuration["model_dir"] = str(settings.models)
        configuration["refinement_sha256"] = {str(path.relative_to(settings.models)): hashlib.sha256(path.read_bytes()).hexdigest()
                                                for path in sorted(settings.models.rglob("*")) if path.is_file()}
    if settings.raw_root is not None:
        configuration["raw_root"] = str(settings.raw_root)
    config_path = output / "configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        parser.error("Existing Pareto output belongs to a different configuration")
    atomic_json(config_path, configuration)
    atomic_json(output / "roster.json", rows)
    (output / "finished").unlink(missing_ok=True)
    requests = [(row, settings) for row in rows]
    if workers == 1:
        for request in requests:
            print(*run(request), flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for result in pool.map(run, requests, chunksize=2):
                print(*result, flush=True)
    timing_summary(rows, output)
    (output / "finished").touch()


if __name__ == "__main__":
    main()
