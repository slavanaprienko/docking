"""Check for cofactors at the supplied box center. Replay only changed inputs.

Prediction uses the receptor and box alone to identify these rows. The
separate audit command may check for overlaps with the site-defining molecules
after a study. The replay never opens those files or evaluates its own poses.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np

from benchmarks.box import clock
from benchmarks.box.arena import problems
from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.pareto.study import require
from docking.inputs import receptor_input
from docking.plumbline.bollard import BOX_POLICY, Obstacles
from .__main__ import PROFILES, settings
from . import audit
from . import clock as measured

SITE_MANIFEST = "a50ff4b2b905d684683ec915dd2348eeb5f876ffa64ee14a71c1a3420b8311cb"


def affected(row):
    panel, name, source = row
    protein = source / "protein.pdb"
    if b"HETATM" not in protein.read_bytes():
        return None
    center, _ = json.loads((source / "box.json").read_bytes())
    with TemporaryDirectory() as tmp:
        path, chain = receptor_input(protein, Path(tmp), None)
        before = Obstacles.read(path, chain)
        after = Obstacles.read(path, chain, center=center)
    if np.array_equal(before.xyz, after.xyz) and np.array_equal(
        before.radius, after.radius
    ):
        return None
    require(len(before.xyz) > len(after.xyz), "Unexpected obstacle changes")
    return dict(panel=panel, case=name, before=len(before.xyz), after=len(after.xyz))


def site_overlap(row):
    """An analysis-only coordinate check on all occupied heavy atoms."""
    from rdkit import Chem

    panel, key, source, marker = row
    mol = Chem.MolFromMolFile(str(marker), sanitize=False, removeHs=False)
    require(mol is not None and mol.GetNumConformers() == 1, "Invalid site coordinates")
    xyz = mol.GetConformer().GetPositions()
    structure = gemmi.read_pdb(str(source / "protein.pdb"))
    model = structure[0]
    # Deliberately ignore crystal symmetry. We want atoms present at these
    # coordinates in the supplied file, including any retained hetero groups.
    grid = gemmi.NeighborSearch(model, gemmi.UnitCell(), 1.0).populate(include_h=False)
    count = hits = 0
    residues = set()
    for atom, x in zip(mol.GetAtoms(), xyz, strict=True):
        if atom.GetAtomicNum() < 2:
            continue
        count += 1
        point = gemmi.Position(*x)
        found = False
        for mark in grid.find_atoms(point, radius=0.401):
            neighbor = mark.to_cra(model)
            if (
                not neighbor.residue.is_water()
                and neighbor.atom.element.atomic_number > 1
                and neighbor.atom.occ > 0
                and neighbor.atom.pos.dist(point) <= 0.4
            ):
                found = True
                r = neighbor.residue
                kind = "HETATM" if r.het_flag == "H" else "ATOM"
                residues.add(f"{kind} {r.name} {neighbor.chain.name} {r.seqid}")
        hits += int(found)
    require(count > 0, "Site has no heavy atoms")
    if hits:
        return dict(
            panel=panel, case=key, atoms=count, matches=hits, residues=sorted(residues)
        )
    return None


def pool_map(fn, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [x for x in pool.map(fn, jobs, chunksize=8) if x]


def inspect(args):
    # Marker files are allowed only here, on the audit machine.
    from benchmarks.pareto.run import cases

    require(sha(args.markers / "sha256.json") == SITE_MANIFEST, "Different site files")
    rows = cases(args.inputs, args.markers)
    marked = [row for row in rows if row[-1] is not None]
    require(len(marked) == 2229, "Unexpected reference ligand count")
    overlaps = pool_map(site_overlap, marked, args.workers)
    overlaps.sort(key=lambda row: (row["panel"], row["case"]))
    print(
        json.dumps(
            dict(
                manifest=SITE_MANIFEST,
                checked=len(marked),
                radius_angstrom=0.4,
                overlaps=overlaps,
            ),
            indent=2,
        )
    )


def sensitivity(_):
    """Recount every method without receptor/reference overlaps, for audit only."""
    from benchmarks.pareto.study import read
    from benchmarks.trim.ledger import load_controls
    from .compare import CONTROLS
    from .report import HERE, studies

    root = HERE / "evidence"
    record = json.loads((root / "site-overlap.json").read_bytes())
    cases = registration()
    omit = {(r["panel"], r["case"]) for r in record["overlaps"]}
    require(
        record["checked"] == 2229
        and record["manifest"] == SITE_MANIFEST
        and record["radius_angstrom"] == 0.4
        and len(omit) == len(record["overlaps"])
        and omit <= cases.keys(),
        "Different site audit",
    )
    files = []
    for prefix in studies(root):
        ledger = json.loads(prefix.with_suffix(".json").read_bytes())
        scores = prefix.with_suffix(".csv.gz")
        require(sha(scores) == ledger["scores"], "Different score table")
        files.append(scores)
    methods = outcomes(files, cases)
    controls = load_controls(read(CONTROLS), cases)
    require(methods.keys().isdisjoint(controls), "Duplicate method")
    print("Method", "all", len(cases), "without overlaps", len(cases) - len(omit))
    for name, scores in sorted((methods | controls).items()):
        require(scores.keys() == cases.keys(), "Missing outcomes")
        total = sum(r.hit for r in scores.values())
        print(name, total, total - sum(scores[key].hit for key in omit))


def invoke(job):
    row, cfg, count = job
    return measured.trial(row, args=cfg, coefficients=count)


def replay(args):
    rows = problems(args.inputs, PANELS, 0)
    changes = pool_map(affected, rows, args.workers)
    keys = {(c["panel"], c["case"]) for c in changes}
    rows = [r for r in rows if r[:2] in keys]
    require(len(rows) == len(changes) > 0, "Missing or repeated receptor changes")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "affected.json").write_text(json.dumps(changes, indent=2) + "\n")
    jobs, configs = [], []
    for name in args.profiles:
        cfg = settings(name)
        require(cfg.cofactors, "Only replay commands with the cofactor wall")
        cfg.inputs, cfg.output = args.inputs, args.output / name
        cfg.workers, cfg.limit, cfg.timeout = args.workers, 0, 300
        cfg.weights = args.weights / cfg.weights.name
        if cfg.force:
            cfg.force = args.weights / cfg.force.name
        _, record = measured.prepare(cfg, rows)
        configs.append((cfg, record))
        jobs.extend((r, cfg, record["coefficients"]) for r in rows)
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    for cpu in configs[0][1]["lanes"]:
        queue.put(cpu)
    with ProcessPoolExecutor(
        args.workers, mp_context=ctx, initializer=clock.init, initargs=(queue,)
    ) as pool:
        for panel, key, error in pool.map(invoke, jobs):
            require(not error, f"Replay failed on {panel}/{key}")
    for cfg, record in configs:
        require(
            measured.identity(cfg.weights, cfg.force) == record["identity"],
            "Changed code",
        )
        (cfg.output / "finished").write_text(str(len(rows)))
    print(len(rows), "affected cases", len(configs), "profiles", len(jobs), "commands")


def verify(folder, profiles, baseline):
    """Verify every prediction and compare to the corresponding original result."""
    manifest = folder / "first.sha"
    require(
        sha(manifest) == (folder / "seal.sha").read_text().split()[0], "Broken seal"
    )
    contents = {
        p.relative_to(folder).as_posix(): sha(p)
        for name in profiles
        for p in (folder / name).rglob("*")
        if p.is_file()
    }
    contents["affected.json"] = sha(folder / "affected.json")
    lines = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    require(
        len(contents) == len(lines) and {k: v for v, k in lines} == contents,
        "Incomplete seal",
    )
    original = registration()
    changes = json.loads((folder / "affected.json").read_bytes())
    affected = {(r["panel"], r["case"]): r for r in changes}
    require(
        len(affected) == len(changes) > 0 and affected.keys() <= original.keys(),
        "Invalid changed inputs",
    )
    results = outcomes([folder / "scores.csv.gz"], affected)
    require(
        set(results) == {p + "/first" for p in profiles}, "Unexpected replay profiles"
    )
    report = {}
    for name in profiles:
        path = folder / name
        key = name + "/first"
        registered = baseline[key]
        audit.verify_records(path, results, affected, registered["panels"])
        study = json.loads((path / "study.json").read_bytes())
        require(study["box_policy"] == BOX_POLICY, "Missing exclusion policy")
        for field in ("weights", "forces"):
            require(
                study["identity"][field] == registered["identity"][field],
                "Changed weights",
            )
        for field in (
            "budget",
            "seed",
            "sampling",
            "spacing",
            "current",
            "fraction",
            "basin",
            "drift",
            "steps",
            "flexible",
            "strain_guard",
            "wall",
            "shortlist",
        ):
            require(study.get(field) == registered.get(field), f"Changed {field}")
        for (panel, case), record in affected.items():
            row = json.loads((path / panel / (case + ".json")).read_bytes())
            require(
                row["structural_atoms"] == record["after"], "Wrong number of obstacles"
            )
        report[name] = sum(r.hit for r in results[key].values())
    return dict(
        inputs=changes,
        hits=report,
        scores=sha(folder / "scores.csv.gz"),
        seal=sha(manifest),
    )


def summarize(args):
    """Join the separately scored predictions to their original panel records."""
    from .report import HERE, studies

    baseline, files = {}, []
    for source in studies(HERE / "evidence"):
        record = json.loads(source.with_suffix(".json").read_bytes())
        results = source.with_suffix(".csv.gz")
        require(sha(results) == record["scores"], "Changed original scores")
        files.append(results)
        for name, study in record["protocols"].items():
            if study.get("wall") and study.get("box_policy") is None:
                require(name not in baseline, "Repeated historical profile")
                baseline[name] = dict(study, panels=record["panels"])
    profiles = sorted(key.removesuffix("/first") for key in baseline)
    measured = verify(args.folder, profiles, baseline)
    expected = (args.folder.parent / "prediction.sha").read_text().splitlines()[-1]
    require(
        expected == (args.folder / "seal.sha").read_text().strip(),
        "Missing pre-evaluation seal",
    )
    original = outcomes(files, registration())
    rows = [(r["panel"], r["case"]) for r in measured["inputs"]]
    measured["original_hits"] = {
        name: sum(original[name + "/first"][key].hit for key in rows)
        for name in profiles
    }
    measured["policy"] = BOX_POLICY
    print(json.dumps(measured, sort_keys=True, indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True)
    a = commands.add_parser("audit")
    a.add_argument("inputs", type=Path)
    a.add_argument("markers", type=Path)
    a.add_argument("--workers", type=int, default=1)
    a.set_defaults(fn=inspect)
    commands.add_parser("sensitivity").set_defaults(fn=sensitivity)
    a = commands.add_parser("replay")
    for field in ("inputs", "weights", "output"):
        a.add_argument(field, type=Path)
    a.add_argument("profiles", choices=tuple(PROFILES), nargs="+")
    a.add_argument("--workers", type=int, default=1)
    a.set_defaults(fn=replay)
    a = commands.add_parser("verify")
    a.add_argument("folder", type=Path)
    a.set_defaults(fn=summarize)
    args = p.parse_args()
    args.fn(args)
