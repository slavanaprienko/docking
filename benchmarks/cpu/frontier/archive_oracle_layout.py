"""Frozen input layout shared by the geometric and physical archive verifiers."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

POSEX_PANELS = ("posex", "posex-human", "posex-nonhuman")
EXTENSION_PANELS = ("posex-human", "posex-nonhuman", "wierbowski", "tide")
POSEX_ARCHIVE_SHA256 = "66e2314ddcd9eea769a8fb000ffe21be5d6bbf799eb3ebe288ad657490eae186"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extension_arguments(parser):
    parser.add_argument("--extension", action="store_true", help="Use the frozen extension roster and its input layout")
    parser.add_argument("--extension-prepared-root", type=Path, help="Prepared root containing PANEL/inputs/CASE")
    parser.add_argument("--extension-inputs", action="append", default=[], metavar="PANEL=DIR",
                        help="Override a prepared input directory containing CASE/protein.pdb")
    parser.add_argument("--extension-answers", action="append", default=[], metavar="PANEL=DIR",
                        help="Override an evaluator answer directory containing CASE/truth.sdf")
    parser.add_argument("--posex-candidates-file", type=Path, help="Frozen PoseX extension candidate and member metadata")


def parse_directories(values):
    directories = {}
    for value in values:
        panel, marker, path = value.partition("=")
        if not marker or panel not in {"posex", "wierbowski", "tide"} or not path or panel in directories:
            raise ValueError(f"Invalid or duplicate extension directory assignment: {value}")
        directories[panel] = Path(path).resolve()
    return directories


def selected_panels(args, ordinary):
    panels = set(args.panels if args.panels is not None else (EXTENSION_PANELS if args.extension else ordinary))
    if args.posex:
        panels.update(POSEX_PANELS[1:] if args.extension else POSEX_PANELS[:1])
    permitted = set(EXTENSION_PANELS if args.extension else (*ordinary, "posex"))
    if not panels <= permitted:
        raise ValueError("Requested panels do not belong to the selected oracle layout")
    return panels


def source_panel(panel):
    return "posex" if panel in POSEX_PANELS else panel


def inputs_root(args, panel):
    raw_panel = source_panel(panel)
    if args.extension:
        override = args.extension_inputs.get(raw_panel)
        if override is not None:
            return override
        if args.extension_prepared_root is None:
            raise ValueError(f"No extension input root for {raw_panel}")
        return args.extension_prepared_root / raw_panel / "inputs"
    return args.receptors_root / panel


def receptor_path(args, panel, key):
    return inputs_root(args, panel) / key / "protein.pdb"


def truth_path(args, panel, key):
    if args.extension:
        root = args.extension_answers.get(source_panel(panel), args.answers_root / source_panel(panel))
    else:
        root = args.answers_root / panel
    return root / key / "truth.sdf"


@lru_cache(maxsize=4)
def candidate_metadata(path):
    candidates = {}
    for row in json.loads(path.read_text()):
        key = row["key"]
        if key in candidates:
            raise ValueError(f"Duplicate PoseX candidate metadata {key}")
        members = row["members"]
        values = dict(reference_protein=members["reference_protein"], ligands=members["references"],
                      protein=members["protein"])
        if any(not isinstance(value, str) or not value for value in values.values()):
            raise ValueError(f"Missing PoseX reference member for {key}")
        candidates[key] = (row["cohort"], values)
    return candidates


def configure_extension(args, panels, rows, *, verify_archive=True):
    """Validate the metadata and produce a receipt-compatible layout manifest."""
    if not args.extension:
        if args.extension_prepared_root or args.extension_inputs or args.extension_answers or args.posex_candidates_file:
            raise ValueError("Extension paths require --extension")
        return None
    args.extension_inputs = parse_directories(args.extension_inputs)
    args.extension_answers = parse_directories(args.extension_answers)
    if args.extension_prepared_root:
        args.extension_prepared_root = args.extension_prepared_root.resolve()
    for panel in panels:
        root = inputs_root(args, panel)
        if not root.is_dir():
            raise ValueError(f"Missing prepared extension input directory: {root}")
    manifest = dict(extension=True,
                    prepared_root=str(args.extension_prepared_root) if args.extension_prepared_root else None,
                    inputs={key: str(value) for key, value in sorted(args.extension_inputs.items())},
                    answers={key: str(value) for key, value in sorted(args.extension_answers.items())})
    for row in rows:
        if row.get("source_panel") != source_panel(row["panel"]):
            raise ValueError(f"Unexpected extension source panel for {row['key']}")
        if row.get("status") not in {"included", "preparation_failed"}:
            raise ValueError(f"Unregistered extension preparation status for {row['key']}")
    if any(panel in POSEX_PANELS for panel in panels):
        if not args.posex_archive or not args.posex_candidates_file:
            raise ValueError("PoseX extensions require --posex-archive and --posex-candidates-file")
        args.posex_archive = args.posex_archive.resolve()
        args.posex_candidates_file = args.posex_candidates_file.resolve()
        candidates = candidate_metadata(args.posex_candidates_file)
        for row in rows:
            if row["panel"] not in POSEX_PANELS:
                continue
            name = row["panel"].removeprefix("posex-")
            if row["key"] not in candidates or candidates[row["key"]][0] != name:
                raise ValueError(f"PoseX candidate identity differs from frozen roster: {row['key']}")
        if verify_archive and digest(args.posex_archive) != POSEX_ARCHIVE_SHA256:
            raise ValueError("Unexpected pinned PoseX processed archive checksum")
    return manifest


def extension_alignment_manifest(args):
    if not args.extension:
        return {}
    return dict(posex_candidates_file=str(args.posex_candidates_file),
                posex_candidates_sha256=digest(args.posex_candidates_file), posex_archive_sha256=POSEX_ARCHIVE_SHA256,
                posex_inputs=str(inputs_root(args, "posex")), query_graph_mapping="official PoseX extension query connectivity")


def load_posex_reference(evaluator, archive, panel, key, work, args):
    """Use the original official members or the registered extension member list."""
    if args.extension:
        _, members = candidate_metadata(args.posex_candidates_file)[key]
        files = evaluator.load_ref(archive, dict(members=members), work)
        if files["protein"].read_bytes() != receptor_path(args, panel, key).read_bytes():
            raise ValueError("Prepared receptor differs from pinned PoseX receptor")
    else:
        prefix = f"posex_set/posex_cross_docking_set/{key}/{key}_"
        members = dict(reference_protein=prefix + "ref_protein.pdb", ligands=prefix + "ligands.sdf",
                       protein=prefix + "protein.pdb")
        files = evaluator.load_ref(archive, dict(members=members), work)
        files["protein"].write_bytes((args.posex_frozen / key / (key + "_model_protein.pdb")).read_bytes())
    files["predicted"] = work / "predicted.sdf"
    return files


def normalize_posex_prediction(args, panel, key, path):
    """Restore the original frozen query graph exactly as score_expansion does."""
    if not args.extension:
        return
    from rdkit import Chem
    from benchmarks.cpu.frontier.posex_mapping import posex_query_graph

    query_path = inputs_root(args, panel) / key / "query.sdf"
    mapped = posex_query_graph(query_path, path)
    Chem.MolToMolFile(mapped, str(path))


def validate_extension_input(args, row):
    """Ensure the research query graph and receptor belong to the frozen preparation."""
    if not args.extension:
        return
    if row["status"] != "included":
        raise ValueError("Frozen preparation failure")
    folder = args.allowed_root / row["panel"] / row["key"]
    for name in ("ligand.cif", "poses.sdf"):
        if digest(folder / name) != row["prepared_sha256"][name]:
            raise ValueError(f"Changed research query input: {name}")
    path = receptor_path(args, row["panel"], row["key"])
    if digest(path) != row["source_sha256"]["protein.pdb"]:
        raise ValueError("Changed frozen receptor input")
    if row["panel"] in POSEX_PANELS and digest(path.parent / "query.sdf") != row["source_sha256"]["query.sdf"]:
        raise ValueError("Changed frozen PoseX query input")


def unavailable_extension(args, row):
    return args.extension and row["status"] == "preparation_failed"
