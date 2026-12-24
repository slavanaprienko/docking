"""Test raw geometric witnesses with the pinned joint top-1 physical verifier.

Run on the isolated evaluator only. A verified joint hit proves existence;
untested candidates leave a lower bound unless geometric exclusion proves a miss.
"""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

if __package__:
    from . import archive_oracle_layout as layout
else:
    import archive_oracle_layout as layout


STAGES = ("native9", "native24", "retained", "full")
ORDINARY = ("astex", "posebusters", "wierbowski", "tide")
ROOT = Path("build/frontier")
CONFIG_SHA = "72e8ae64aab94a3d3c3ac533aca0fe93840e9837c22a599c9490b332c637c998"


def positive(row):
    value = row.get("rmsd")
    return value is not None and math.isfinite(value) and 0 <= value <= 2


def witness_indices(receipt, stages):
    """Deduplicate all stage witnesses and other already verified near poses."""
    known = {int(row["index"]): row for row in receipt["verified_candidates"]}
    indices = []
    for name in STAGES:
        info = receipt["stages"][name]
        witness = info.get("witness")
        if info["candidates"] != len(stages[name]):
            raise ValueError(f"Changed candidate count for {name}")
        if info["hit"]:
            if witness is None or witness not in stages[name] or not positive(known.get(witness, {})):
                raise ValueError(f"Invalid geometric witness for {name}")
            indices.append(witness)
    indices.extend(sorted(index for index, row in known.items() if positive(row)))
    return list(dict.fromkeys(indices)), known


def stage_joint(stages, receipt, geometry, physical, eligible=None):
    results = {}
    for name in STAGES:
        ids = {int(i) for i in stages[name]}
        info = receipt["stages"][name]
        checked = {i for i in ids if i in physical}
        hits = [i for i in checked if physical[i].get("joint") is True and "error" not in physical[i]]
        geom_positive = {i for i in ids if positive(geometry.get(i, {}))}
        physical_unresolved = {i for i in geom_positive if i not in physical or "error" in physical[i]}
        if eligible is None:
            geometric_unresolved = int(info["unresolved"])
        else:
            geometric_unresolved = sum(not ("rmsd" in geometry.get(i, {})) for i in ids & eligible)
        exact = bool(hits) or (geometric_unresolved == 0 and not physical_unresolved)
        witness = min(hits, key=lambda i: physical[i]["rmsd"]) if hits else None
        results[name] = dict(candidates=len(ids), hit=bool(hits), exact=exact, witness=witness,
                             witness_rmsd_A=physical[witness]["rmsd"] if witness is not None else None,
                             geometric_hit=bool(info["hit"] or geom_positive),
                             geometric_exact=bool(info["exact"]), checked_physical=len(checked),
                             physical_failures=sum("error" in physical[i] for i in checked),
                             unresolved_geometry=geometric_unresolved,
                             unresolved_physical=len(physical_unresolved))
    return results


def oracle_module():
    from benchmarks.cpu.frontier import score_raw_archive_oracle as oracle
    return oracle


def config_check(oracle):
    versions = oracle.check_versions()
    encoded = (json.dumps(oracle.buster().config, sort_keys=True, allow_nan=False, ensure_ascii=True,
                          separators=(",", ":")) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != CONFIG_SHA:
        raise ValueError("Pinned PoseBusters configuration mismatch")
    return versions


def write_prediction(oracle, query, coords, path):
    molecule = oracle.place(query, coords)
    molecule.SetProp("_Name", "")
    oracle.Chem.MolToMolFile(molecule, str(path))


def ordinary_scorer(oracle, query, xyz, truth_path, protein, work):
    import pandas as pd
    with Path("benchmarks/independent/outcomes.csv").open() as handle:
        flags_fields = next(csv.reader(handle))[6:]
    if len(flags_fields) != 20:
        raise ValueError("Unexpected physical-check schema")

    if not protein.is_file() or not truth_path.is_file():
        raise ValueError("Missing pinned receptor or reference ligand")
    prediction = work / "predicted.sdf"
    buster = oracle.buster()

    def score(index):
        write_prediction(oracle, query, xyz[index], prediction)
        result = buster.bust_table(pd.DataFrame([dict(mol_pred=str(prediction), mol_true=str(truth_path),
                                                      mol_cond=str(protein))]), full_report=True)
        if len(result) != 1:
            raise ValueError("Expected one physical-check row")
        row = result.iloc[0]
        rmsd = float(row.rmsd) if pd.notna(row.rmsd) else None
        if rmsd is not None and not math.isfinite(rmsd):
            rmsd = None
        flags = {key: bool(pd.notna(row[key]) and row[key]) for key in flags_fields}
        geometry = rmsd is not None and 0 <= rmsd <= 2
        return dict(rmsd=rmsd, geometry=geometry, joint=bool(geometry and all(flags.values())), flags=flags)
    return score


def posex_scorer(oracle, query, xyz, panel, key, work, args):
    evaluator, app, archive = oracle.posex_runtime(args)
    files = layout.load_posex_reference(evaluator, archive, panel, key, work, args)

    def score(index):
        write_prediction(oracle, query, xyz[index], files["predicted"])
        layout.normalize_posex_prediction(args, panel, key, files["predicted"])
        evaluator.align(app.cmd, files, work)
        return evaluator.checks(oracle.buster(), files, work)
    return score


def test_physical(index, score, physical):
    if index not in physical:
        try:
            result = score(index)
            if result["joint"] and not positive(result):
                raise ValueError("Joint hit has invalid RMSD")
            physical[index] = result
        except Exception as error:
            physical[index] = dict(error=repr(error)[:400])


def extra_ordinary(oracle, query, xyz, elements, truth_path, stages, receipt, geometry, physical, score, budget):
    """Bounded continuation after failed witnesses; preserve unresolved candidates."""
    if not budget:
        return None
    truth = oracle.safe_load_mol(truth_path, **oracle.buster().config["loading"]["mol_true"])
    reference, ref_elements = oracle.heavy_reference(truth)
    bound = oracle.element_lower_bound(xyz, elements, reference, ref_elements)
    eligible = set(map(int, oracle.np.flatnonzero(bound <= 2 + oracle.ROUNDING_MARGIN)))
    for name in STAGES:
        ids = [int(i) for i in stages[name]]
        if any(physical.get(i, {}).get("joint") for i in ids):
            continue
        remaining = sorted((i for i in ids if i in eligible and "rmsd" not in geometry.get(i, {})),
                           key=lambda i: bound[i])
        for index in remaining[:budget]:
            try:
                value = oracle.exact_rmsd(query, xyz[index], truth)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid exact RMSD")
                geometry[index] = dict(rmsd=value)
            except Exception as error:
                geometry[index] = dict(error=repr(error)[:400])
                continue
            if positive(geometry[index]):
                test_physical(index, score, physical)
                if physical[index].get("joint"):
                    break
    return eligible


def run(request):
    row, args = request
    panel, key = row["panel"], row["key"]
    destination = args.output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "joint-coverage.json"
    if target.is_file():
        return panel, key, "cached"
    oracle = oracle_module()
    start = time.monotonic()
    result = dict(panel=panel, key=key, status=0, method="raw physical witness verification")
    try:
        if layout.unavailable_extension(args, row):
            result["preparation_failed"] = True
            raise ValueError("Frozen preparation failure")
        layout.validate_extension_input(args, row)
        geometry_path = args.geometry_root / panel / key / "coverage.json"
        source_bytes = geometry_path.read_bytes()
        receipt = json.loads(source_bytes)
        if receipt["status"] or (receipt["panel"], receipt["key"]) != (panel, key):
            raise ValueError("Missing or invalid geometric receipt")
        result["geometry_receipt_sha256"] = hashlib.sha256(source_bytes).hexdigest()
        xyz, names, _, stages = oracle.read_pool(args.raw_root / panel / key / "pool.npz")
        if receipt["raw_count"] != len(xyz):
            raise ValueError("Raw archive count changed")
        witnesses, geometry = witness_indices(receipt, stages)
        if any(index < 0 or index >= len(xyz) for index in geometry):
            raise ValueError("Geometric receipt index outside raw archive")
        physical = {}
        eligible = None
        if witnesses or args.extra_per_stage and panel not in layout.POSEX_PANELS:
            query, elements = oracle.query_graph(args.allowed_root / panel / key, names)
            with TemporaryDirectory(prefix="raw-joint-") as temporary:
                work = Path(temporary)
                truth = layout.truth_path(args, panel, key)
                protein = layout.receptor_path(args, panel, key)
                score = (posex_scorer(oracle, query, xyz, panel, key, work, args) if panel in layout.POSEX_PANELS else
                         ordinary_scorer(oracle, query, xyz, truth, protein, work))
                for index in witnesses:
                    test_physical(index, score, physical)
                if panel not in layout.POSEX_PANELS and args.extra_per_stage:
                    eligible = extra_ordinary(oracle, query, xyz, elements, truth, stages, receipt,
                                               geometry, physical, score, args.extra_per_stage)
        result["raw_count"] = len(xyz)
        result["stages"] = stage_joint(stages, receipt, geometry, physical, eligible)
        result["physical_candidates"] = [{"index": i, **physical[i]} for i in sorted(physical)]
    except Exception as error:
        result.update(status=1, error=repr(error))
    result["seconds"] = time.monotonic() - start
    oracle.write_json(target, result)
    return panel, key, result["status"], {name: value["hit"] for name, value in result.get("stages", {}).items()}


def summarize(output, roster):
    groups = defaultdict(list)
    for row in roster:
        path = output / row["panel"] / row["key"] / "joint-coverage.json"
        groups[row["panel"]].append(json.loads(path.read_text()) if path.is_file() else {"status": 1})
    result = {}
    for panel, rows in groups.items():
        candidates = [candidate for row in rows for candidate in row.get("physical_candidates", [])]
        completed = [candidate for candidate in candidates if "error" not in candidate]
        near = sum(positive(candidate) for candidate in completed)
        joint = sum(candidate.get("joint") is True for candidate in completed)
        summary = dict(cases=len(rows), failed=sum(bool(row["status"]) for row in rows), stages={},
                       candidate_checks=dict(attempted=len(candidates), evaluated=len(completed),
                                             errors=len(candidates) - len(completed), geometric_hits=near,
                                             joint_hits=joint, joint_fraction_of_evaluated=joint / len(completed) if completed else None,
                                             joint_fraction_of_geometric_hits=joint / near if near else None))
        if any(row.get("preparation_failed") for row in rows):
            summary["preparation_failures"] = sum(bool(row.get("preparation_failed")) for row in rows)
        for name in STAGES:
            stages = [row.get("stages", {}).get(name, {}) for row in rows]
            hits = sum(bool(stage.get("hit")) for stage in stages)
            exact_misses = sum(bool(stage.get("exact")) and not stage.get("hit") for stage in stages)
            geometric_hits = sum(bool(stage.get("geometric_hit")) for stage in stages)
            unresolved = len(rows) - hits - exact_misses
            summary["stages"][name] = dict(verified_joint_hits=hits, exact_joint_misses=exact_misses,
                                            unresolved=unresolved, geometric_hits=geometric_hits,
                                            coverage_lower_bound=hits / len(rows),
                                            coverage_upper_bound=(hits + unresolved) / len(rows),
                                            joint_witness_fraction_of_geometric_hits=hits / geometric_hits if geometric_hits else None)
        result[panel] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    for name in ("raw-root", "allowed-root", "answers-root", "receptors-root", "geometry-root", "roster", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--panels", nargs="+", choices=(*ORDINARY, *layout.POSEX_PANELS))
    parser.add_argument("--posex", action="store_true")
    parser.add_argument("--posex-frozen", type=Path, default=Path("../trim-frontier-posex/frozen"))
    parser.add_argument("--reference07", type=Path, default=Path("../reference07"))
    parser.add_argument("--posex-archive", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extra-per-stage", type=int, default=0, help="Optional bounded extra geometric checks on ordinary panels")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--summary-only", action="store_true", help="Summarize completed receipts without loading evaluation dependencies")
    layout.extension_arguments(parser)
    args = parser.parse_args()
    if not 1 <= args.workers <= 256 or args.extra_per_stage < 0 or args.limit < 0:
        parser.error("Invalid worker or candidate budget")
    defaults = dict(raw_root="raw-pools", allowed_root="allowed", answers_root="answers", receptors_root="inputs",
                    geometry_root="raw-archive-oracle", output="raw-joint-oracle")
    for attribute, dirname in defaults.items():
        setattr(args, attribute, (getattr(args, attribute) or args.root / dirname).resolve())
    roster_path = args.roster or args.root / ("keel-boxes.json" if args.extension else "tessera-boxes.json")
    if not roster_path.exists() and args.roster is None:
        roster_path = args.allowed_root / "roster.json"
    roster = json.loads(roster_path.read_text())
    if len({(row["panel"], row["key"]) for row in roster}) != len(roster):
        raise ValueError("Repeated frozen roster case")
    panels = layout.selected_panels(args, ORDINARY)
    rows = [row for row in roster if row["panel"] in panels]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No selected raw archive cases")
    covered = [row for row in roster if row["panel"] in panels or
               (args.output / row["panel"] / row["key"] / "joint-coverage.json").is_file()]
    if args.summary_only:
        print(json.dumps(summarize(args.output, covered), indent=2))
        return
    input_layout = layout.configure_extension(args, panels, rows)
    oracle = oracle_module()
    versions = config_check(oracle)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(version=1, versions=versions, configuration_sha256=CONFIG_SHA, extra_per_stage=args.extra_per_stage,
                    **{attribute: str(getattr(args, attribute)) for attribute in defaults if attribute != "output"})
    if input_layout is not None:
        manifest["input_layout"] = input_layout
        manifest["roster_sha256"] = layout.digest(roster_path)
    config = args.output / "configuration.json"
    if config.is_file() and json.loads(config.read_text()) != manifest:
        raise ValueError("Existing joint diagnostic belongs to a different input root or candidate budget")
    oracle.write_json(config, manifest)
    if panels & set(layout.POSEX_PANELS):
        alignment = dict(reference07=str(args.reference07.resolve()), posex_frozen=str(args.posex_frozen.resolve()),
                         posex_archive=str(args.posex_archive.resolve()) if args.posex_archive else "pinned default",
                         **layout.extension_alignment_manifest(args))
        posex_config = args.output / "posex-configuration.json"
        if posex_config.is_file() and json.loads(posex_config.read_text()) != alignment:
            raise ValueError("Existing joint diagnostic uses different PoseX alignment inputs")
        oracle.write_json(posex_config, alignment)
    print("Frozen raw physical witness cases", len(rows), "workers", args.workers, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, args) for row in rows], chunksize=1):
            print(*result, flush=True)
    covered = [row for row in roster if row["panel"] in panels or (args.output / row["panel"] / row["key"] / "joint-coverage.json").is_file()]
    summary = summarize(args.output, covered)
    oracle.write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
