"""Join measured commands to evaluated poses by case and molecular checksum."""

from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from benchmarks.box.judge import COLUMNS
from benchmarks.box.report import registration
from benchmarks.pareto.run import molecule
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import require
from benchmarks.plumbline.ledger import CLOCK, check, paths
from docking.plumbline.bollard import BOX_POLICY, Wall
from docking.plumbline.leyden import AMBER, counts
from docking.plumbline.rank import rule
from docking.plumbline.spindrift import Drift
from docking.plumbline.undertow import CURRENTS
from . import leyden

METHOD = "leyden/first"
REFERENCE = "fields/" + leyden.MODEL


def profile():
    eq, weights, calibration, _ = leyden.equation()
    count = counts(eq, weights)
    force = len(weights["astrolabe-force"].weights)
    return dict(
        **{k: v for k, v in leyden.SEARCH.items() if k != "current"},
        current=vars(CURRENTS[leyden.SEARCH["current"]]),
        steps=2,
        flexible=True,
        fraction=None,
        shortlist=None,
        modes=9,
        threads=1,
        wall=vars(Wall()),
        box_policy=BOX_POLICY,
        strain_guard=True,
        basin=vars(rule("mode")),
        drift=vars(Drift()),
        coefficients=count["fitted_parameters"] - force,
        forces=force,
        total_parameters=count["total_parameters"],
        nomination=count["nomination_coefficients"],
        final=count["parameters"],
        equation=leyden.MODEL,
        calibration=calibration,
    )


def verify_profile(study, weights):
    """Count both the shortlist score and its separately calibrated correction."""
    expected = profile()
    ident = study["identity"]
    require(
        all(study.get(k) == v for k, v in expected.items()), "Different Leyden protocol"
    )
    require(
        ident["calibration"] == expected["calibration"]
        and ident["amber"] == sha(AMBER) == leyden.charges.AMBER99
        and ident["weights"] == sha(weights / "lugsail.json")
        and ident["forces"] == sha(weights / "astrolabe-force.json"),
        "Different Leyden inputs",
    )
    return expected["coefficients"] - expected["nomination"]


def checked_pose(path, record):
    """Check both the complete output and the exact record used for evaluation."""
    if "error" in record:
        require(not record["methods"], "Unexpected pose for a failed command")
        return "", ""
    info = record["methods"]["first"]
    require(sha(path) == info["sha256"], "Changed output file")
    pieces = path.read_bytes().split(b"$$$$\n")
    require(
        not pieces[-1]
        and len(pieces) == len(info["selected"]) + 1
        and 1 <= len(info["selected"]) <= 9,
        "Incomplete pose list",
    )
    raw = pieces[0] + b"$$$$\n"
    pose = sha256(molecule(raw.decode()).encode()).hexdigest()
    first = sha256(raw).hexdigest()
    require(
        pose == info["pose"] and first == info["first_sha256"], "Changed first pose"
    )
    return pose, first


def scored_rows(source, method):
    scores = {}
    with gzip.open(source, "rt", newline="") as f:
        rows = csv.DictReader(f)
        require(tuple(rows.fieldnames) == COLUMNS, "Different evaluator output")
        for row in rows:
            if row["method"] != method or row["rank"] != "1":
                continue
            key = row["panel"], row["case"]
            require(key not in scores, "Duplicate evaluation")
            scores[key] = dict(row, method=METHOD)
    require(scores.keys() == registration().keys(), "Incomplete evaluation")
    return scores


def write(path, columns, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def processor(run, study):
    if "processor" in study:
        return study["processor"]
    # The first timing run recorded /proc/cpuinfo in the build log.
    lines = (run.parent / "setup.log").read_text().splitlines()
    names = {s.partition(":")[2].strip() for s in lines if s.startswith("model name")}
    require(len(names) == 1 and "" not in names, "Missing or conflicting CPU names")
    return names.pop()


def export(run, evaluated, prefix, *, reference=None):
    """Either evaluate a fresh run or verify every byte against the scored study."""
    meta, scores, timings = paths(prefix)
    require(not any(p.exists() for p in (meta, scores, timings)), "Select a new prefix")
    cases = registration()
    study = json.loads((run / "study.json").read_bytes())
    config = profile()
    require(
        int((run / "finished").read_text()) == len(cases) == study["cases"]
        and study["calibration"] == config["calibration"]
        and study["threads"] == 1
        and study["modes"] == 9
        and study["system"] == "Linux",
        "Unexpected timing run",
    )
    files = study["files"]
    components = dict(
        search="build/docking-pose-archive",
        library="build/libdocking-rigid.so",
        reduce="build/reduce",
        amber="third_party/pdb2pqr/AMBER.DAT",
        weights="benchmarks/plumbline/weights/lugsail.json",
        forces="benchmarks/plumbline/weights/astrolabe-force.json",
        calibration="benchmarks/plumbline/galvani/evidence/models.json",
    )
    identity = {k: files[v] for k, v in components.items()}
    identity["sources"] = sha256(json.dumps(sorted(files.items())).encode()).hexdigest()
    config.update(
        identity=identity,
        platform=study["system"],
        processor=processor(run, study),
        workers=study["workers"],
        timeout=study["timeout"],
        python=study["python"],
    )
    verify_profile(config, leyden.WEIGHTS)
    old = {}
    if reference is not None:
        for line in (reference / "first.sha").read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            require(filename not in old, "Duplicate study receipt")
            old[filename] = digest
        before = json.loads((reference / "verify/fields/study.json").read_bytes())
        require(before["panels"] == study["panels"], "Different study inputs")
    rows = scored_rows(evaluated, REFERENCE if reference else run.name + "/first")
    clock, seals = [], []
    for panel, case in sorted(cases):
        root = run / panel
        record = json.loads((root / (case + ".json")).read_bytes())
        require(
            (panel, case) == (record["panel"], record["case"]), "Misassigned prediction"
        )
        pose, raw = checked_pose(root / "first" / (case + ".sdf"), record)
        require(pose == rows[panel, case]["pose"], "Evaluation used another pose")
        if reference is not None:
            receipt = f"fields/{panel}/{case}.json"
            prior = reference / "verify" / receipt
            require(sha(prior) == old[receipt], "Changed study receipt")
            selected = json.loads(prior.read_bytes())["methods"][leyden.MODEL]
            require(
                raw
                == selected["sha256"]
                == old[f"fields/{panel}/{leyden.MODEL}/{case}.sdf"]
                and selected["selected"] == record["methods"]["first"]["selected"][:1]
                and not selected["fallback"],
                f"Study mismatch at {panel}/{case}",
            )
        seals.append(f"{raw}  {panel}/{case}\n")
        clock.append(
            dict(
                panel=panel,
                case=case,
                method=METHOD,
                pose=pose,
                seconds=record["seconds"],
                cpu_seconds=record["cpu_seconds"],
            )
        )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write(scores, COLUMNS, [rows[k] for k in sorted(rows)])
    write(timings, CLOCK, clock)
    summary = dict(
        panels=study["panels"],
        protocols={METHOD: config},
        scores=sha(scores),
        clocks=sha(timings),
        first_pose_seal=sha256("".join(seals).encode()).hexdigest(),
        evaluation=sha(evaluated),
        cases=len(seals),
    )
    if reference is not None:
        summary.update(
            reference_receipts=sha(reference / "first.sha"),
            identical_first_records=len(seals),
        )
    meta.write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    return check(prefix, leyden.WEIGHTS)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument(
        "--reference", type=Path, help="Optional raw study receipts for an exact replay"
    )
    args = p.parse_args()
    print(export(args.run, args.scores, args.prefix, reference=args.reference))
