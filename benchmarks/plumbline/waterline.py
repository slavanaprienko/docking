"""Waterline measures each component on one shared three-grid candidate pool.

Write one SDF per comparison. The procedure never reads a benchmark answer.
The analysis stage verifies the candidate indices as well as the SDF hashes.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from functools import partial
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.arena import problems
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.pareto.study import require
from docking.plumbline.basins import Basins
from docking.plumbline.bollard import BOX_POLICY
from docking.plumbline.engine import BINARY, Input
from docking.plumbline.laws import DORY
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import expanded, rule
from docking.plumbline.spindrift import move
from docking.refine._prepared import reuse_receptor
from .decompose import partitions
from .generate import ROSTER

WEIGHTS = Path(__file__).parent / "weights"
EVIDENCE = Path(__file__).parent / "evidence" / "waterline"
SEARCH = dict(
    budget="half", seed=17, sampling="mixed", spacing=0.60, current="unbiased"
)
SUBSETS = ("context", "contact", "physical", "no_surface", "no_box_signal")
EQUATIONS = ("equal16", "fitted16", *SUBSETS, "all")
SURFACE = ("direct", "compact")
FINISH = {
    "context_out": "context",
    "physical_out": "physical",
    "no_box_out": "no_box_signal",
    "lagoon": "all",
    "sound": "direct",
    "lugwall": "compact",
}
STAGES = ("vote", "force", "average", "nacre")
MOTION = ("local_only", "leeway_one", "astrolabe_one", "azimuth")
PROTECTED = (*FINISH, *MOTION, "meridian")
METHODS = ("minimum", *EQUATIONS, *SURFACE, *STAGES, *PROTECTED)
FILES = ("force", "astrolabe-force", "nacre", "dory", "cove", "lugsail")
COMPARISONS = (
    ("minimum", "equal16"),
    ("equal16", "fitted16"),
    ("fitted16", "all"),
    ("contact", "physical"),
    ("physical", "all"),
    ("context", "all"),
    ("no_surface", "all"),
    ("no_box_signal", "all"),
    ("all", "vote"),
    ("vote", "force"),
    ("force", "average"),
    ("average", "nacre"),
    ("nacre", "lagoon"),
    ("local_only", "leeway_one"),
    ("leeway_one", "lagoon"),
    ("leeway_one", "astrolabe_one"),
    ("astrolabe_one", "azimuth"),
    ("leeway_one", "azimuth"),
    ("lagoon", "azimuth"),
    ("all", "direct"),
    ("all", "compact"),
    ("direct", "compact"),
    ("lagoon", "sound"),
    ("lagoon", "lugwall"),
    ("sound", "lugwall"),
    ("compact", "lugwall"),
    ("lugwall", "meridian"),
    *[(control, "lagoon") for control in ("context_out", "physical_out", "no_box_out")],
)


def freeze(args):
    """Extract only weights from the archived fits, before any new prediction."""
    curves = json.loads(args.calibration.read_bytes())
    groups = json.loads(args.decomposition.read_bytes())
    require(curves["roster"] == ROSTER, "Unexpected calibration roster")
    prior = json.loads((WEIGHTS / "nacre.run.json").read_bytes())
    require(
        groups["parent"] == prior and prior["registered"] == ROSTER,
        "Unexpected contact fit",
    )
    nacre = Score.load(WEIGHTS / "nacre.json")
    dory = Score.load(WEIGHTS / "dory.json")
    require(
        curves["fits"]["fitted16"]["weights"] == dory.weights
        and curves["fits"]["equal16"]["train"] == 0
        and groups["fits"]["all"]["weights"] == nacre.weights,
        "Reference equations changed",
    )
    record = dict(
        roster=ROSTER,
        prior=sha(WEIGHTS / "nacre.json"),
        reference=sha(WEIGHTS / "dory.json"),
        force=sha(WEIGHTS / "force.json"),
        calibration=sha(args.calibration),
        decomposition=sha(args.decomposition),
        contacts=prior["selection"],
        small=curves["fits"]["fitted16"]["selection"],
        weights={
            name: source["fits"][name]["weights"]
            for source, names in [(curves, ("equal16",)), (groups, SUBSETS)]
            for name in names
        },
    )
    with args.output.open("x") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    equations(WEIGHTS, args.output)


def equations(folder, archive):
    """Load frozen equations, and reject extra, missing or rearranged terms."""
    record = json.loads(archive.read_bytes())
    for key, name in (("prior", "nacre"), ("reference", "dory"), ("force", "force")):
        require(record[key] == sha(folder / (name + ".json")), "Changed input weights")
    weights = record["weights"]
    require(
        record["roster"] == ROSTER and set(weights) == {"equal16", *SUBSETS},
        "Unexpected coefficient archive",
    )
    nacre = Score.load(folder / "nacre.json")
    dory = Score.load(folder / "dory.json")
    groups = partitions(tuple(nacre.weights))
    expected = dict(equal16=DORY, **groups)
    for key, values in weights.items():
        require(tuple(values) == tuple(expected[key]), "Invalid equation order")
        Score("full", True, values)
    return {
        "equal16": weights["equal16"],
        "fitted16": dory.weights,
        **{k: weights[k] for k in SUBSETS},
        "all": nacre.weights,
    }


def evaluate(terms, equations):
    """Each comparison scores all candidates independently."""
    cols = {key: i for i, key in enumerate(terms.names)}
    require(
        tuple(equations) == EQUATIONS
        and len(cols) == len(terms.names) == 905
        and set(terms.names) == set(equations["all"]),
        "Incompatible feature basis",
    )
    result = {}
    for key, weights in equations.items():
        keys = [name for name in terms.names if name in weights]
        require(len(keys) == len(weights), "Missing measurement")
        x = (
            terms.matrix
            if len(keys) == len(cols)
            else np.take(terms.matrix, [cols[name] for name in keys], axis=1)
        )
        score = np.einsum("ij,j->i", x, np.array([weights[k] for k in keys], float))
        require(np.isfinite(score).all(), "Invalid score")
        result[key] = score
    return result


def moves(case, xyz, values, force, *, steps=2):
    policy = rule("mode")
    voters = Basins(xyz, values, graph=case.graph, limit=policy.limit)
    chosen = int(np.argmax(voters.free_energy(policy)))
    members = voters.ids
    position = int(np.flatnonzero(members == chosen)[0])
    corrected = (
        case.correct(xyz, np.sort(members), force, steps=steps, flexible=True)
        if steps
        else xyz
    )
    average = move(case.graph, corrected[members], values[members], position)
    return chosen, corrected[chosen], average


def measure(case, pool, force, weights, nacre, save, astrolabe, cove, lugsail):
    """Every proposal starts with the same candidate coordinates and ordering."""
    xyz = pool["poses_A"]
    terms = expanded(case.features(pool, nacre), nacre, case.graph, pool)
    scores = evaluate(terms, weights)
    require(np.array_equal(scores["all"], nacre(terms)), "Different full score")
    surfaces = case.features(pool, cove)
    scores["direct"] = cove(expanded(surfaces, cove, case.graph, pool))
    scores["compact"] = lugsail(surfaces)
    first = int(np.argmin(pool["native_energy"]))
    save("minimum", first, xyz[first])
    for name, values in scores.items():
        winner = int(np.argmax(values))
        save(name, winner, xyz[winner])
    idx, corrected, average = moves(case, xyz, scores["all"], force)
    save("vote", idx, xyz[idx])
    save("force", idx, corrected)
    save("average", idx, average)
    save("nacre", idx, average, guard=True)
    wall = case.obstacles.penalty(case.graph, xyz)
    for key, family in FINISH.items():
        idx, _, position = moves(case, xyz, scores[family] - wall, force)
        save(key, idx, position, guard=True, protect=True)
    for name, model, steps in (
        ("local_only", None, 0),
        ("leeway_one", force, 1),
        ("astrolabe_one", astrolabe, 1),
        ("azimuth", astrolabe, 2),
    ):
        idx, _, position = moves(case, xyz, scores["all"] - wall, model, steps=steps)
        save(name, idx, position, guard=True, protect=True)
    idx, _, point = moves(case, xyz, scores["compact"] - wall, astrolabe)
    save("meridian", idx, point, guard=True, protect=True)
    return scores["compact"], wall


def trial(row, *, args, weights, nacre, force, astrolabe, cove, lugsail):
    panel, key, source = row
    folder = args.output / panel
    record = dict(panel=panel, case=key, methods={})
    with TemporaryDirectory() as tmp, reuse_receptor():
        center, size = json.loads((source / "box.json").read_bytes())
        case = Input.prepare(
            source / "protein.pdb",
            source / "query.sdf",
            center,
            size,
            Path(tmp),
            cofactors=True,
        )
        bare = replace(case, obstacles=None)
        pool = case.search(**SEARCH, force=force)
        xyz = pool["poses_A"]
        record.update(candidates=len(xyz), pool=sha256(xyz.tobytes()).hexdigest())

        def save(name, index, point, *, guard=False, protect=False):
            require(
                name not in record["methods"]
                and name in METHODS
                and guard == (name in PROTECTED or name == "nacre")
                and protect == (name in PROTECTED),
                "Wrong output treatment",
            )
            path = folder / name / (key + ".sdf")
            engine = case if protect else bare
            adjusted = engine.write(
                path, point[None], [0], guard=guard, strain_guard=protect
            )
            record["methods"][name] = dict(
                selected=[index],
                sha256=sha(path),
                strain=bool(adjusted),
            )

        values, wall = measure(
            case, pool, force, weights, nacre, save, astrolabe, cove, lugsail
        )
        archive = getattr(args, "archive", None)
        if archive and not panel.startswith("posex"):
            from .seabed import preserve

            record["archive"] = preserve(
                case, pool, values, wall, archive / panel / (key + ".npz")
            )
        require(set(record["methods"]) == set(METHODS), "Missing arm")
        require(record["pool"] == sha256(xyz.tobytes()).hexdigest(), "Mutated pool")
    (folder / (key + ".json")).write_text(json.dumps(record, sort_keys=True))
    return len(xyz)


def run(args):
    rows = problems(args.inputs, PANELS, args.limit)
    weights = equations(args.weights, args.weights / "equations.json")
    nacre = Score.load(args.weights / "nacre.json")
    force = Leeway.load(args.weights / "force.json")
    astrolabe = Leeway.load(args.weights / "astrolabe-force.json")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.archive:
        args.archive.mkdir(parents=True, exist_ok=False)
    for panel in PANELS:
        if args.archive and not panel.startswith("posex"):
            (args.archive / panel).mkdir()
        for name in METHODS:
            (args.output / panel / name).mkdir(parents=True)
    spec = dict(
        panels={p: sha(args.inputs / p / "panel.json") for p in PANELS},
        rows=[(p, k) for p, k, _ in rows],
        methods=METHODS,
        modes=1,
        **SEARCH,
        search=sha(BINARY),
        box_policy=BOX_POLICY,
        weights=input_hashes(args.weights),
    )
    (args.output / "study.json").write_text(json.dumps(spec, sort_keys=True))
    op = partial(
        trial,
        args=args,
        weights=weights,
        nacre=nacre,
        force=force,
        astrolabe=astrolabe,
        cove=Score.load(args.weights / "cove.json"),
        lugsail=Score.load(args.weights / "lugsail.json"),
    )
    start, poses = perf_counter(), 0
    with ProcessPoolExecutor(args.workers) as workers:
        for i, count in enumerate(workers.map(op, rows), 1):
            poses += count
            if i <= 4 or i % 100 == 0 or i == len(rows):
                print(i, round(perf_counter() - start, 2), "poses", poses, flush=True)
    require(rows == problems(args.inputs, PANELS, args.limit), "Changed input files")
    require(spec["weights"] == input_hashes(args.weights), "Changed study coefficients")
    (args.output / "finished").write_text(str(len(rows)))


def input_hashes(folder):
    return {k: sha(folder / (k + ".json")) for k in (*FILES, "equations")}


def archive(folder, out):
    """Verify the pre-evaluation poses, export the decisions and pool identities."""
    from benchmarks.box.report import registration
    from .audit import bundle

    doc = bundle(folder, ["waterline"])
    require(
        (folder.parent / "prediction.sha").read_text().splitlines()[-1]
        == (folder / "seal.sha").read_text().strip(),
        "Unverified prediction seal",
    )
    raw = folder / "waterline"
    record = json.loads((raw / "study.json").read_bytes())
    require(
        record["weights"] == input_hashes(folder / "energy"),
        "Weight hashes differ from the prediction archive",
    )
    keys = registration()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("panel", "case", "pool", "n", *METHODS))
    for panel, case in sorted(keys):
        row = json.loads((raw / panel / (case + ".json")).read_bytes())
        indices = [row["methods"][k]["selected"][0] for k in METHODS]
        writer.writerow([panel, case, row["pool"], row["candidates"], *indices])
    out.mkdir(parents=True, exist_ok=True)
    hashes = out / "candidates.csv.gz"
    with hashes.open("xb") as fp:
        fp.write(gzip.compress(buf.getvalue().encode(), mtime=0))
    del record["rows"]
    doc.update(study=record, pools=sha(hashes))
    copyfile(folder / "scores.csv.gz", out / "scores.csv.gz")
    with (out / "study.json").open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")


def integrity(folder, cases):
    """Require an unbroken chain of candidate indices through the motion steps."""
    doc = json.loads((folder / "study.json").read_bytes())
    meta = doc["study"]
    require(
        all(meta[k] == v for k, v in SEARCH.items())
        and meta["box_policy"] == BOX_POLICY
        and meta["modes"] == 1
        and tuple(meta["methods"]) == METHODS
        and meta["panels"] == doc["panels"]
        and doc["pools"] == sha(folder / "candidates.csv.gz")
        and doc["scores"] == sha(folder / "scores.csv.gz"),
        "Study receipt mismatch",
    )
    weights = meta["weights"]
    equations(WEIGHTS, EVIDENCE / "equations.json")
    require(
        weights
        == {
            "equations": sha(EVIDENCE / "equations.json"),
            **{k: sha(WEIGHTS / (k + ".json")) for k in FILES},
        },
        "Different equations",
    )
    result = {}
    with gzip.open(folder / "candidates.csv.gz", "rt", newline="") as stream:
        data = csv.DictReader(stream)
        require(
            data.fieldnames == ["panel", "case", "pool", "n", *METHODS],
            "Invalid header",
        )
        for pair, row in zip(sorted(cases), data, strict=True):
            require(
                (row["panel"], row["case"]) == pair
                and len(row["pool"]) == 64
                and len(bytes.fromhex(row["pool"])) == 32
                and None not in row,
                "Missing candidate identity",
            )
            ids = {k: int(row[k]) for k in METHODS}
            require(
                all(0 <= i < int(row["n"]) for i in ids.values())
                and len({ids[k] for k in STAGES}) == 1
                and ids["meridian"] == ids["lugwall"]
                and all(ids[k] == ids["lagoon"] for k in MOTION),
                "Candidate changed during displacement",
            )
            result[pair] = ids
    return result


def paired_changes(cases, data, *, repeats, ids=None):
    from benchmarks.pareto.analysis import intervals

    pairs = [(a, b) for a, b in COMPARISONS if a in data and b in data]
    bounds = intervals(cases, [(data[a], data[b]) for a, b in pairs], repeats=repeats)
    result = []
    for (a, b), ci in zip(pairs, bounds, strict=True):
        change = dict(
            before=a,
            after=b,
            wins=sum(data[b][k].hit and not data[a][k].hit for k in cases),
            losses=sum(data[a][k].hit and not data[b][k].hit for k in cases),
            ci_pp=[round(x, 3) for x in ci],
        )
        if ids is not None:
            change["different"] = sum(ids[k][a] != ids[k][b] for k in cases)
        result.append(change)
    return result


def precision(filename, cases, *, repeats=10000):
    """Compare positions within 1 Å while retaining the same 20 validity checks."""
    from benchmarks.box.report import read

    methods = {"waterline/" + k: k for k in ("lagoon", *MOTION, "lugwall", "meridian")}
    records = {key: {} for key in methods.values()}
    with gzip.open(filename, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["rank"] != "1" or row["method"] not in methods:
                continue
            key = row["panel"], row["case"]
            table = records[methods[row["method"]]]
            require(key in cases and key not in table, "Missing or repeated case")
            decision = read(row)
            near = decision.near and float(row["rmsd"]) <= 1.0
            table[key] = replace(decision, near=near, hit=decision.hit and near)
    require(all(s.keys() == cases.keys() for s in records.values()), "Incomplete study")
    return dict(
        hits={k: sum(r.hit for r in rows.values()) for k, rows in records.items()},
        contrasts=paired_changes(cases, records, repeats=repeats),
    )


def analyze(folder, *, repeats=10000):
    from benchmarks.box.report import registration, outcomes

    cases = registration()
    ids = integrity(folder, cases)
    measures = outcomes([folder / "scores.csv.gz"], cases)
    data = {k: measures["waterline/" + k] for k in METHODS}
    require(len(measures) == len(data), "Different treatment count")
    raw = ("minimum", *EQUATIONS, *SURFACE, "vote")
    for k in cases:
        by_id = {}
        for method in raw:
            index = ids[k][method]
            outcome = data[method][k]
            require(
                by_id.setdefault(index, outcome) == outcome,
                "Coordinates changed between raw scores",
            )
    results = {}
    for name, rows in data.items():
        results[name] = dict(
            near=sum(r.near for r in rows.values()),
            hit=sum(r.hit for r in rows.values()),
            errors=sum(r.failed for r in rows.values()),
        )
    contrasts = paired_changes(cases, data, repeats=repeats, ids=ids)
    tight = precision(folder / "scores.csv.gz", cases, repeats=repeats)
    require(
        all(v <= results[k]["hit"] for k, v in tight["hits"].items()),
        "A 1 Å hit must also pass at 2 Å",
    )
    return dict(results=results, contrasts=contrasts, precision=tight)


def verify(args):
    if args.predictions:
        archive(args.predictions, args.evidence)
    values = analyze(args.evidence)
    for k, v in values["results"].items():
        print(k, v["near"], v["hit"], v["errors"])
    print("Within 1 Å and valid", values["precision"]["hits"])
    if args.out:
        args.out.write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    p = commands.add_parser("freeze")
    for option in ("calibration", "decomposition", "output"):
        p.add_argument(option, type=Path)
    p.set_defaults(fn=freeze)
    p = commands.add_parser("run")
    for option in ("inputs", "weights", "output"):
        p.add_argument(option, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--archive", type=Path, help="Keep unmodified poses for Seabed")
    p.set_defaults(fn=run)
    p = commands.add_parser("verify")
    p.add_argument("--predictions", type=Path)
    p.add_argument("--evidence", type=Path, default=EVIDENCE)
    p.add_argument("--out", type=Path)
    p.set_defaults(fn=verify)
    args = cli.parse_args()
    args.fn(args)
