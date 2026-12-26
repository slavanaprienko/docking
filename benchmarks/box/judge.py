"""Verify committed box-only predictions with docking-benchmarks' pinned evaluator.

This process is the only part of the experiment with access to evaluation answers.
Every method has one decision per registered case. Repeated molecular blocks within
one case are checked once, regardless of which method returned them.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from gzip import GzipFile
from hashlib import sha256
from io import TextIOWrapper
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from benchmarks.pareto.run import molecule
from benchmarks.pareto.score import answer_dir
from benchmarks.pareto.stage import PANELS, sha


COLUMNS = ("panel", "case", "method", "rank", "pose", "rmsd", "checks", "near", "hit", "error")


def seal(opts):
    from docking_benchmarks.evaluate import validate_roster

    registered = {}
    for path in opts.studies:
        if not (path / "finished").exists():
            raise ValueError("Commit the complete prediction panel before scoring")
        study = json.loads((path / "study.json").read_text())
        ids = {tuple(pair) for pair in study["rows"]}
        if len(ids) != len(study["rows"]) or len(ids) != int((path / "finished").read_text()):
            raise ValueError("Repeated or incomplete prediction panel")
        if not opts.pilot and (set(study["panels"]) != set(PANELS) or len(ids) != 2772):
            raise ValueError("Expected all eight input panels and 2,772 cases")
        for panel, digest in study["panels"].items():
            if panel not in PANELS or sha(opts.inputs / panel / "panel.json") != digest:
                raise ValueError("Panel input mismatch")
            if panel not in registered:
                roster = validate_roster(opts.inputs / panel, panel)
                registered[panel] = {row["target"]: row for row in roster if row["status"] == "included"}
        allowed = {(p, k) for p in study["panels"] for k in registered[p]}
        if not ids <= allowed or (not opts.pilot and ids != allowed):
            raise ValueError("Prediction set differs from the registration")
        if not study["methods"] or len(set(study["methods"])) != len(study["methods"]):
            raise ValueError("Missing or duplicate methods")
        yield path, study, ids, registered


def blocks(path, panel, key, method, row, ranks):
    if row.get("error"):
        return [None]
    rec = row["methods"][method]
    sdf = path / panel / method / (key + ".sdf")
    if sha(sdf) != rec["sha256"]:
        raise ValueError(f"Changed prediction for {panel}/{key}/{method}")
    parts = sdf.read_text().split("$$$$\n")
    if parts[-1].strip() or len(parts) != 1 + len(rec["selected"]) or len(parts) == 1:
        raise ValueError("Prediction count mismatch")
    return [molecule(p + "$$$$\n") for p in parts[:-1][:ranks]]


def verify(case, molblock, directory, ev, truth, context):
    from docking_benchmarks.poses import score_pose
    from docking_benchmarks.protocol import FLAGS

    if molblock is None:
        return "", "", "-" * 20, 0, 0, "inference"
    path = directory / "pose.sdf"
    path.write_text(molblock)
    digest = sha256(molblock.encode()).hexdigest()
    try:
        result = score_pose(ev, case, path, truth, posex=context, corrected=True)
        checks = "".join(str(int(result["flags"][f])) for f in FLAGS)
        value = result["rmsd"]
        if value is None:
            return digest, "", checks, 0, 0, "no_rmsd"
        if len(checks) != 20 or bool(result["joint"]) != (value <= 2.0 and checks == "1" * 20):
            raise AssertionError("Physical endpoint changed")
        return digest, value, checks, int(result["geometry"]), int(result["joint"]), ""
    except (KeyError, AssertionError):
        raise
    except Exception as exc:
        return digest, "", "-" * 20, 0, 0, "evaluation-" + type(exc).__name__


def decisions(sources, panel, key, ranks):
    """Group exact molecular blocks within one case, across all commands."""
    groups = {}
    for base, study in sources:
        receipt = json.loads((base / panel / (key + ".json")).read_text())
        if (receipt["panel"], receipt["case"]) != (panel, key):
            raise ValueError("Misassigned result")
        for name in study["methods"]:
            tag = base.name + "/" + name
            for i, block in enumerate(blocks(base, panel, key, name, receipt, ranks), 1):
                groups.setdefault(block, []).append((panel, key, tag, i))
    return groups


def judge(opts, panel, rows, sources, single=None):
    from docking_benchmarks.evaluate import references
    from docking_benchmarks.poses import make_evaluator

    evaluator = make_evaluator()
    answers = answer_dir(opts.benchmark, panel)
    records = []
    with references(answers, panel, rows) as context, TemporaryDirectory() as tmp:
        for row in rows:
            key = row["target"]
            source = opts.inputs / panel / "inputs" / key
            groups = decisions(sources, panel, key, opts.ranks).items() if single is None else (single,)
            for block, uses in groups:
                score = verify(source, block, Path(tmp), evaluator, answers / key / "truth.sdf", context)
                records.extend((*identity, *score) for identity in uses)
    return records


def schedule(pairs, split_case, batch_case):
    """Partition scheduling only. All three subsets use the same evaluator."""
    split = {tuple(v.split("/", 1)) for v in split_case}
    batch = {tuple(v.split("/", 1)) for v in batch_case}
    if not (split | batch) <= pairs or split & batch:
        raise ValueError("Choose one scheduling policy per registered case")
    return sorted(batch), sorted(split), sorted(pairs - split - batch)


def run(opts):
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()
    sealed = list(seal(opts))
    if any(s[2] != sealed[0][2] for s in sealed) or len({s[0].name for s in sealed}) != len(sealed):
        raise ValueError("Compare distinct runs on identical cases")
    pairs, roster = sealed[0][2:]
    sources = [(s[0], {"methods": s[1]["methods"]}) for s in sealed]
    batches, split, ordinary = schedule(pairs, opts.split_case, getattr(opts, "batch_case", ()))
    counter = Counter()
    records = []
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(opts.workers, mp_context=get_context("spawn")) as pool:
        pending = []
        # PoseBusters caches its reference energy ensemble within a process.
        # For an expensive ensemble, share that cache across all poses.
        for panel, key in batches:
            pending.append(pool.submit(judge, opts, panel, [roster[panel][key]], sources))
        # For slow pose-specific checks, split distinct poses across workers.
        for panel, key in split:
            for item in decisions(sources, panel, key, opts.ranks).items():
                pending.append(pool.submit(judge, opts, panel, [roster[panel][key]], sources, item))
        for panel in ("posex", "posex-added", *(k for k in PANELS if not k.startswith("posex"))):
            rows = [roster[p][k] for p, k in ordinary if p == panel]
            n = min(len(rows), opts.workers)
            for i in range(n):
                pending.append(pool.submit(judge, opts, panel, rows[i::n], sources))
        for job in as_completed(pending):
            result = job.result()
            records.extend(result)
            print("Verified", len(records), "records", flush=True)
    for row in records:
        if row[3] == 1:
            counter[row[2]] += 1
    if len({r[:4] for r in records}) != len(records):
        raise ValueError("Repeated case, method and rank in verifier output")
    if len(counter) != sum(len(s[1]["methods"]) for s in sources) or set(counter.values()) != {len(pairs)}:
        raise ValueError("A case did not receive a first-pose decision")
    with opts.output.open("xb") as fp, GzipFile(filename="", mode="wb", mtime=0, fileobj=fp) as gz:
        with TextIOWrapper(gz, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(sorted(records))
    for name in sorted(counter):
        first = [r for r in records if r[2] == name and r[3] == 1]
        print(
            name,
            len(first),
            "near",
            sum(r[-3] for r in first),
            "valid",
            sum(r[-2] for r in first),
            "errors",
            sum(bool(r[-1]) for r in first),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("studies", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ranks", type=int, choices=(1, 9), default=1)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--batch-case",
        default=[],
        action="append",
        metavar="PANEL/CASE",
        help="Start this case early and evaluate all its poses on one worker",
    )
    p.add_argument(
        "--split-case",
        default=[],
        action="append",
        metavar="PANEL/CASE",
        help="Schedule distinct predictions for this case on separate workers",
    )
    args = p.parse_args()
    sys.path.insert(0, str(args.benchmark.resolve()))
    run(args)
