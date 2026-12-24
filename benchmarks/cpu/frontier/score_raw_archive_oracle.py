"""Measure geometric search coverage in frozen raw native archives with the pinned verifier."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from rdkit import Chem, rdBase
from posebusters import PoseBusters
from posebusters.modules.rmsd import check_rmsd, robust_rmsd
from posebusters.tools.loading import safe_load_mol, safe_supply_mols

if __package__:
    from . import archive_oracle_layout as layout
else:
    import archive_oracle_layout as layout


ROOT = Path("build/frontier")
ORDINARY_PANELS = ("astex", "posebusters", "wierbowski", "tide")
STAGES = ("native9", "native24", "retained", "full")
THRESHOLD = 2.
# The raw float32 coordinates are written through the standard SDF writer
# before verification. Allow more than its coordinate rounding uncertainty.
ROUNDING_MARGIN = .002
_BUSTER = None
_POSEX = None


def check_versions():
    actual = dict(rdkit=rdBase.rdkitVersion, numpy=np.__version__, posebusters=version("posebusters"))
    expected = dict(rdkit="2024.09.1", numpy="1.26.4", posebusters="0.4.4")
    if actual != expected:
        raise ValueError(f"Pinned geometric verifier mismatch: {actual}, expected {expected}")
    return actual


def buster():
    global _BUSTER
    if _BUSTER is None:
        _BUSTER = PoseBusters(config="redock", top_n=None, max_workers=0)
        _BUSTER.config["loading"]["mol_true"]["load_all"] = True
        predicted = _BUSTER.config["loading"]["mol_pred"]
        if any(predicted.get(key, True) for key in ("cleanup", "sanitize", "add_hs", "assign_stereo")):
            raise ValueError("Unexpected pinned prediction-loading configuration")
    return _BUSTER


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)


def ccd_order(path):
    """Read the atom loop of the native prepared CCD without needing Gemmi in the verifier."""
    lines = path.read_text().splitlines()
    for start, line in enumerate(lines):
        if line.strip() != "loop_":
            continue
        fields = []
        index = start + 1
        while index < len(lines) and lines[index].lstrip().startswith("_"):
            fields.append(lines[index].strip())
            index += 1
        if "_chem_comp_atom.atom_id" not in fields or "_chem_comp_atom.type_symbol" not in fields:
            continue
        names, elements = [], []
        name = fields.index("_chem_comp_atom.atom_id")
        element = fields.index("_chem_comp_atom.type_symbol")
        tokens = []
        for line in lines[index:]:
            line = line.strip()
            if line.startswith(("loop_", "_", "data_", "stop_", "save_")):
                break
            if line.startswith("#") or not line:
                continue
            tokens.extend(shlex.split(line, comments=True))
        if not tokens or len(tokens) % len(fields):
            raise ValueError("Invalid prepared CCD atom table")
        periodic = Chem.GetPeriodicTable()
        for offset in range(0, len(tokens), len(fields)):
            symbol = tokens[offset + element].upper()
            if symbol in ("H", "D", "T"):
                continue
            names.append(tokens[offset + name])
            elements.append(periodic.GetAtomicNumber(symbol.capitalize()))
        return tuple(names), np.asarray(elements, dtype=np.int32)
    raise ValueError("Prepared CCD has no atom loop")


def query_graph(source, names):
    expected_names, elements = ccd_order(source / "ligand.cif")
    if tuple(names) != expected_names:
        raise ValueError("Frozen raw archive atom names differ from its allowed CCD order")
    query = Chem.SDMolSupplier(str(source / "poses.sdf"))[0]
    if (query is None or query.GetNumAtoms() != len(names) or query.GetNumConformers() != 1
            or not np.array_equal([atom.GetAtomicNum() for atom in query.GetAtoms()], elements)):
        raise ValueError("Allowed SDF graph differs from the native CCD heavy order")
    return query, elements


def read_pool(path):
    with np.load(path, allow_pickle=False) as data:
        xyz, names, evidence, preference, ranked = [data[key] for key in
            ("poses_A", "ccd_names", "evidence", "preference", "ranked_indices")]
    if (xyz.ndim != 3 or not len(xyz) or not xyz.shape[1] or xyz.shape[2] != 3
            or names.shape != (xyz.shape[1],) or names.dtype.kind != "U" or len(set(names)) != len(names)
            or evidence.shape != (len(xyz),) or preference.shape != (len(xyz),)
            or not all(np.isfinite(value).all() for value in (xyz, evidence, preference))
            or ranked.ndim != 1 or ranked.dtype.kind not in "iu" or not 1 <= len(ranked) <= 24
            or (ranked < 0).any() or (ranked >= len(xyz)).any() or len(set(ranked)) != len(ranked)):
        raise ValueError("Invalid frozen native archive")
    retained = np.union1d(np.argsort(-preference, kind="stable")[:128], np.argsort(-evidence, kind="stable")[:248])
    stages = dict(native9=ranked[:9], native24=ranked, retained=retained, full=np.arange(len(xyz)))
    return np.asarray(xyz, dtype=np.float64), names, evidence, stages


def heavy_reference(truth):
    indices = [atom.GetIdx() for atom in truth.GetAtoms() if atom.GetAtomicNum() != 1]
    elements = np.asarray([truth.GetAtomWithIdx(i).GetAtomicNum() for i in indices])
    xyz = np.stack([conf.GetPositions()[indices] for conf in truth.GetConformers()])
    if not len(elements) or not np.isfinite(xyz).all():
        raise ValueError("Missing or invalid heavy reference coordinates")
    return xyz, elements


def element_lower_bound(poses, elements, reference, reference_elements):
    """A conservative RMSD lower bound over every element-preserving bijection.

    Nearest-element distances in both directions and element centroid
    differences are valid for any symmetry mapping, including tautomers.
    If the heavy inventories differ, no bound is used to discard candidates.
    """
    if not np.array_equal(np.sort(elements), np.sort(reference_elements)):
        return np.zeros(len(poses), dtype=np.float64)
    groups = [(np.flatnonzero(elements == value), np.flatnonzero(reference_elements == value))
              for value in np.unique(elements)]
    minimum = np.full(len(poses), np.inf)
    for points in reference:
        for start in range(0, len(poses), 128):
            xyz = poses[start:start + 128]
            forward = np.zeros(len(xyz))
            reverse = np.zeros(len(xyz))
            centroid = np.zeros(len(xyz))
            for query_ids, reference_ids in groups:
                a, b = xyz[:, query_ids], points[reference_ids]
                squared = np.square(a[:, :, None] - b[None, None]).sum(-1)
                forward += squared.min(2).sum(1)
                reverse += squared.min(1).sum(1)
                centroid += len(query_ids) * np.square(a.mean(1) - b.mean(0)).sum(1)
            bound = np.sqrt(np.maximum.reduce((forward, reverse, centroid)) / len(elements))
            stop = start + len(xyz)
            minimum[start:stop] = np.minimum(minimum[start:stop], bound)
    return minimum


def place(query, xyz):
    molecule = Chem.Mol(query)
    conformer = molecule.GetConformer()
    conformer.Set3D(True)
    for i, point in enumerate(xyz):
        conformer.SetAtomPosition(i, tuple(map(float, point)))
    return molecule


def exact_rmsd(query, xyz, truth):
    # The pinned verifier reads a serialized SDF with sanitization and stereo
    # reassignment disabled. This roundtrip matches its prediction chemistry.
    block = Chem.MolToMolBlock(place(query, xyz))
    pred = Chem.MolFromMolBlock(block, sanitize=False, removeHs=True, strictParsing=True)
    if pred is None:
        raise ValueError("Could not serialize a raw pose using the pinned SDF loading convention")
    values = [robust_rmsd(truth, pred, conf_id_probe=i, heavy_only=True)
              for i in range(truth.GetNumConformers())]
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        raise ValueError("Pinned symmetry-aware reference mapping could not be evaluated")
    return min(finite)


def stage_coverage(stages, screen, test, *, prune=None, cap=None, checks=None):
    """Resolve nested existence queries, retaining witnesses and explicit uncertainty."""
    checks = {} if checks is None else checks
    result = {}
    for name in STAGES:
        ids = np.asarray(stages[name], dtype=np.intp)
        eligible = ids if prune is None else ids[~prune[ids]]
        ordered = eligible[np.argsort(screen[eligible], kind="stable")]
        candidates = ordered if cap is None or name.startswith("native") else ordered[:cap]
        verified = [int(i) for i in ids if int(i) in checks]
        witnesses = [i for i in verified if checks[i].get("rmsd") is not None and checks[i]["rmsd"] <= THRESHOLD]
        if not witnesses:
            for raw in candidates:
                index = int(raw)
                if index in checks:
                    continue
                try:
                    value = float(test(index))
                    if not np.isfinite(value) or value < 0:
                        raise ValueError("Nonfinite or negative reference RMSD")
                    checks[index] = dict(rmsd=value)
                except Exception as error:
                    checks[index] = dict(error=repr(error)[:400])
                if checks[index].get("rmsd", np.inf) <= THRESHOLD:
                    break
        verified = [int(i) for i in ids if int(i) in checks]
        witnesses = [i for i in verified if checks[i].get("rmsd") is not None and checks[i]["rmsd"] <= THRESHOLD]
        failures = sum("error" in checks[i] for i in verified)
        unresolved = sum(int(i) not in checks for i in eligible) + failures
        exact = bool(witnesses) or unresolved == 0
        witness = min(witnesses, key=lambda i: checks[i]["rmsd"]) if witnesses else None
        result[name] = dict(candidates=len(ids), hit=bool(witnesses), exact=exact,
                            witness=witness, witness_rmsd_A=checks[witness]["rmsd"] if witness is not None else None,
                            checked=len(verified), mapping_failures=failures,
                            proven_outside=len(ids) - len(eligible), unresolved=unresolved)
    return result, checks


def ordinary_case(query, xyz, elements, truth_path, stages):
    truth = safe_load_mol(truth_path, **buster().config["loading"]["mol_true"])
    if truth is None:
        raise ValueError("Pinned crystal reference could not be loaded")
    reference, ref_elements = heavy_reference(truth)
    bound = element_lower_bound(xyz, elements, reference, ref_elements)
    return stage_coverage(stages, bound, lambda i: exact_rmsd(query, xyz[i], truth),
                          prune=bound > THRESHOLD + ROUNDING_MARGIN)


def posex_runtime(args):
    global _POSEX
    if _POSEX is None:
        sys.path.insert(0, str(args.reference07.resolve()))
        import align07 as evaluator

        plan = json.loads((evaluator.RUN / "plan.json").read_text())
        app = evaluator.pymol2.PyMOL()
        app.start()
        versions = dict(rdkit=evaluator.rdBase.rdkitVersion, numpy=np.__version__, pandas=evaluator.pd.__version__,
                        posebusters=version("posebusters"), pymol=app.cmd.get_version()[0])
        if versions != plan["versions"] or evaluator.checksum(evaluator.encode(buster().config)) != plan["redock_config_sha256"]:
            raise ValueError("Pinned PoseX verifier mismatch")
        archive = evaluator.ZipFile(args.posex_archive or evaluator.ARCHIVE)
        _POSEX = evaluator, app, archive
    return _POSEX


def fixed_transform(before, after, transform):
    matrix = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    possibilities = ((matrix[:3, :3].T, matrix[:3, 3]), (matrix[:3, :3], matrix[3, :3]))
    for rotation, translation in possibilities:
        if np.max(np.abs(before @ rotation + translation - after)) < .002:
            return rotation, translation
    a, b = before.mean(0), after.mean(0)
    u, _, vt = np.linalg.svd((before - a).T @ (after - b))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    translation = b - a @ rotation
    if np.max(np.abs(before @ rotation + translation - after)) > .003:
        raise ValueError("Could not reproduce the fixed aligned pose transform")
    return rotation, translation


def approximate_scores(query, xyz, truth, elements):
    reference, ref_elements = heavy_reference(truth)
    heavy = Chem.RemoveHs(truth, sanitize=False)
    try:
        matches = heavy.GetSubstructMatches(query, uniquify=False, useChirality=False, maxMatches=256)
    except (RuntimeError, ValueError):
        matches = ()
    if matches and heavy.GetNumAtoms() == query.GetNumAtoms():
        result = np.full(len(xyz), np.inf)
        for conf in heavy.GetConformers():
            points = conf.GetPositions()
            for mapping in matches:
                distance = np.sqrt(np.square(xyz - points[np.asarray(mapping)]).sum(-1).mean(-1))
                result = np.minimum(result, distance)
        return result, "bounded symmetry mapping under fixed alignment"
    if np.array_equal(np.sort(elements), np.sort(ref_elements)):
        return element_lower_bound(xyz, elements, reference, ref_elements), "element distances under fixed alignment"
    center = xyz.mean(1)
    return np.linalg.norm(center[:, None] - reference.mean(1)[None], axis=-1).min(1), "centroid distance under fixed alignment"


def posex_case(query, xyz, elements, evidence, stages, panel, key, args):
    evaluator, app, archive = posex_runtime(args)
    with TemporaryDirectory(prefix="raw-oracle-posex-") as temporary:
        work = Path(temporary)
        files = layout.load_posex_reference(evaluator, archive, panel, key, work, args)
        truth = safe_load_mol(files["ligands"], **buster().config["loading"]["mol_true"])
        if truth is None:
            raise ValueError("Missing pinned PoseX ligand reference")

        def align_one(index):
            Chem.MolToMolFile(place(query, xyz[index]), str(files["predicted"]))
            layout.normalize_posex_prediction(args, panel, key, files["predicted"])
            result = evaluator.align(app.cmd, files, work)
            aligned = next(safe_supply_mols(work / "predicted_aligned.sdf", **buster().config["loading"]["mol_pred"]))
            value = evaluator.finite(check_rmsd(aligned, truth)["results"]["rmsd"])
            if value is None:
                raise ValueError("Official aligned PoseX RMSD is nonfinite")
            return value, result

        checks, screen_info = {}, dict(method="native evidence fallback", fixed_pose=None)
        screen = -evidence.astype(np.float64)
        for raw in stages["native9"][:3]:
            index = int(raw)
            try:
                rmsd, alignment = align_one(index)
                checks[index] = dict(rmsd=rmsd)
                before = Chem.MolFromMolFile(str(files["predicted"])).GetConformer().GetPositions()
                after = Chem.MolFromMolFile(str(work / "predicted_aligned.sdf")).GetConformer().GetPositions()
                rotation, translation = fixed_transform(before, after, alignment["transform"])
                screen, method = approximate_scores(query, xyz @ rotation + translation, truth, elements)
                screen_info = dict(method=method, fixed_pose=index, fixed_alignment_reference=alignment["reference_index"])
                break
            except Exception as error:
                if index not in checks:
                    checks[index] = dict(error=repr(error)[:400])

        stages_result, checked = stage_coverage(stages, screen, lambda i: align_one(i)[0],
                                                cap=args.posex_candidates, checks=checks)
        return stages_result, checked, screen_info


def run(request):
    row, args = request
    panel, key = row["panel"], row["key"]
    destination = args.output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "coverage.json"
    if receipt.is_file():
        return panel, key, "cached"
    start = time.perf_counter()
    result = dict(panel=panel, key=key, site=bool(row["site"]), status=0,
                  method="verified PoseX lower bound" if panel in layout.POSEX_PANELS else "exact geometric existence")
    try:
        if layout.unavailable_extension(args, row):
            result["preparation_failed"] = True
            raise ValueError("Frozen preparation failure")
        layout.validate_extension_input(args, row)
        xyz, names, evidence, stages = read_pool(args.raw_root / panel / key / "pool.npz")
        result["raw_count"] = len(xyz)
        result["native24_in_retained"] = bool(np.isin(stages["native24"], stages["retained"]).all())
        query, elements = query_graph(args.allowed_root / panel / key, names)
        if panel in layout.POSEX_PANELS:
            coverage, checked, info = posex_case(query, xyz, elements, evidence, stages, panel, key, args)
            result["screening"] = info
        else:
            coverage, checked = ordinary_case(query, xyz, elements, layout.truth_path(args, panel, key), stages)
        result["stages"] = coverage
        result["verified_candidates"] = [{"index": index, **checked[index]} for index in sorted(checked)]
    except Exception as error:
        result.update(status=1, error=repr(error))
    result["seconds"] = time.perf_counter() - start
    write_json(receipt, result)
    return panel, key, result["status"], {name: [value["hit"], value["exact"]]
                                         for name, value in result.get("stages", {}).items()}


def summarize(output, roster):
    groups = defaultdict(list)
    for row in roster:
        panel, key = row["panel"], row["key"]
        path = output / panel / key / "coverage.json"
        if path.is_file():
            groups[panel].append(json.loads(path.read_text()))
        else:
            groups[panel].append(dict(status=1, error="not evaluated"))
    report = {}
    for panel, rows in groups.items():
        values = dict(cases=len(rows), failed=sum(bool(row["status"]) for row in rows), stages={})
        if any(row.get("preparation_failed") for row in rows):
            values["preparation_failures"] = sum(bool(row.get("preparation_failed")) for row in rows)
        for name in STAGES:
            hits, misses = 0, 0
            for row in rows:
                stage = row.get("stages", {}).get(name, {})
                hits += int(stage.get("hit", False))
                misses += int(stage.get("exact", False) and not stage.get("hit", False))
            unresolved = len(rows) - hits - misses
            values["stages"][name] = dict(verified_hits=hits, exact_misses=misses, unresolved=unresolved,
                                          coverage_lower_bound=hits / len(rows), coverage_upper_bound=(hits + unresolved) / len(rows))
        report[panel] = values
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--allowed-root", type=Path)
    parser.add_argument("--answers-root", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--panels", nargs="+", choices=(*ORDINARY_PANELS, *layout.POSEX_PANELS))
    parser.add_argument("--posex", action="store_true", help="Include PoseX verified lower-bound diagnostics")
    parser.add_argument("--posex-frozen", type=Path, default=Path("../trim-frontier-posex/frozen"))
    parser.add_argument("--reference07", type=Path, default=Path("../reference07"))
    parser.add_argument("--posex-archive", type=Path)
    parser.add_argument("--posex-candidates", type=int, default=12, help="Best approximate candidates per raw/retained stage")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    layout.extension_arguments(parser)
    args = parser.parse_args()
    if not 1 <= args.workers <= 256 or args.limit < 0 or not 1 <= args.posex_candidates <= 100:
        parser.error("Invalid case, worker or PoseX screening budget")
    versions = check_versions()
    args.raw_root = (args.raw_root or args.root / "raw-pools").resolve()
    args.allowed_root = (args.allowed_root or args.root / "allowed").resolve()
    args.answers_root = (args.answers_root or args.root / "answers").resolve()
    args.output = (args.output or args.root / "raw-archive-oracle").resolve()
    roster_path = args.roster or args.root / ("keel-boxes.json" if args.extension else "tessera-boxes.json")
    if not roster_path.is_file() and args.roster is None:
        roster_path = args.allowed_root / "roster.json"
    roster = json.loads(roster_path.read_text())
    if len({(row["panel"], row["key"]) for row in roster}) != len(roster):
        raise ValueError("Repeated frozen benchmark case")
    panels = layout.selected_panels(args, ORDINARY_PANELS)
    rows = [row for row in roster if row["panel"] in panels]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No frozen raw archive cases selected")
    input_layout = layout.configure_extension(args, panels, rows)
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(version=1, versions=versions, raw_root=str(args.raw_root), allowed_root=str(args.allowed_root),
                  answers_root=str(args.answers_root), threshold_A=THRESHOLD)
    if input_layout is not None:
        config["input_layout"] = input_layout
        config["roster_sha256"] = layout.digest(roster_path)
    manifest = args.output / "configuration.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing raw-archive diagnostic belongs to a different verifier or screening budget")
    write_json(manifest, config)
    if panels & set(layout.POSEX_PANELS):
        alignment = dict(reference07=str(args.reference07.resolve()), posex_frozen=str(args.posex_frozen.resolve()),
                         posex_archive=str(args.posex_archive.resolve()) if args.posex_archive else None,
                         posex_candidates=args.posex_candidates, **layout.extension_alignment_manifest(args))
        posex_manifest = args.output / "posex-configuration.json"
        if posex_manifest.is_file() and json.loads(posex_manifest.read_text()) != alignment:
            raise ValueError("Existing PoseX raw-archive diagnostic belongs to a different alignment or screening budget")
        write_json(posex_manifest, alignment)
    print("frozen raw archive cases", len(rows), "workers", args.workers, "pinned versions", versions, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, args) for row in rows], chunksize=1):
            print(*result, flush=True)
    # Include prior panels when PoseX is run as a second, separate pass.
    evaluated = [row for row in roster if (args.extension and row["panel"] in panels) or
                 (args.output / row["panel"] / row["key"] / "coverage.json").is_file()]
    report = summarize(args.output, evaluated)
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
