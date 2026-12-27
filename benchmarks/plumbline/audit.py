"""Check sealed predictions, model identities, and the corresponding physical decisions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.run import molecule
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.pareto.study import require
from docking.plumbline.engine import SAMPLING
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import RULES, parameter_count
from docking.plumbline.spindrift import Drift
from docking.plumbline.undertow import CURRENTS
from docking.plumbline.bollard import Wall


def supplement(path):
    """Tie the extra ranks or raw candidates to the study that produced them."""
    require(
        path.name in {"seabed.csv.gz", "nine.csv.gz", "crossbeam.nine.csv.gz"},
        "Unknown comparison",
    )
    prefix = path.name.removesuffix(".csv.gz")
    manifest = path.with_name(prefix + ".sha256")
    parent = "crossbeam.json" if prefix == "crossbeam.nine" else "study.json"
    expected = [path.with_name(parent), path]
    require(
        manifest.read_text(encoding="ascii").splitlines()
        == [f"{sha(file)}  {file.name}" for file in expected],
        "Changed supplemental results or parent study",
    )


def verify_identity(study, weights):
    """Recount every fitted term, including inactive terms, from the sealed weights."""
    files = {sha(p): p for p in weights.glob("*.json")}
    ident = study["identity"]
    require(ident["weights"] in files, "No matching energy file")
    energy = Score.load(files[ident["weights"]])
    adjustment = 0
    if "calibration" in ident:
        from .galvani.receipts import verify_profile

        adjustment = verify_profile(study, weights)
    require(len(energy.weights) + adjustment == study["coefficients"], "Mismatched score size")
    force = None
    if ident["forces"] is not None:
        require(ident["forces"] in files, "No matching force field")
        force = Leeway.load(files[ident["forces"]])
    require(
        (len(force.weights) if force else 0) == study["forces"],
        "Mismatched contact force size",
    )
    require(
        study["steps"] in (1, 2, 3)
        and (force or (study["steps"] == 1 and not study["flexible"])),
        "Invalid update settings",
    )
    selected = None
    if study["basin"] is not None:
        matches = [k for k, v in RULES.items() if vars(v) == study["basin"]]
        require(len(matches) == 1, "Unrecognized voting rule")
        selected = matches[0]
    drift = study.get("drift")
    require(drift is None or drift == vars(Drift()), "Unrecognized displacement rule")
    require(study.get("sampling", "standard") in SAMPLING, "Unrecognized search")
    step = study.get("spacing")
    require(step is None or 0.25 <= step <= 1.0, "Unrecognized grid spacing")
    current = None
    if study.get("current") is not None:
        names = [
            name
            for name, policy in CURRENTS.items()
            if study["current"] == vars(policy)
        ]
        require(
            len(names) == 1 and study["sampling"] == "mixed", "Unrecognized third pass"
        )
        current = names[0]
    if study.get("fraction") is not None:
        require(study["steps"] == 2 and study["flexible"], "Invalid path update")
    if study.get("wall") is not None:
        require(study["wall"] == vars(Wall()), "Invalid cofactor wall")
    if study.get("box_policy") is not None:
        from docking.plumbline.bollard import BOX_POLICY

        require(
            study.get("wall") and study["box_policy"] == BOX_POLICY,
            "Unknown box cofactor exclusion policy",
        )
    from docking.plumbline.archipelago import REPEATS, protocol, validate_grid

    repeats = coverage = None
    if study.get("repeats") is not None:
        names = [k for k in REPEATS if protocol(k) == study["repeats"]]
        require(len(names) == 1, "Unknown independent search policy")
        repeats = names[0]
    if study.get("coverage") is not None:
        from docking.plumbline.weir import VARIANTS, protocol as coverage_protocol

        names = [k for k in VARIANTS if coverage_protocol(k) == study["coverage"]]
        require(len(names) == 1, "Unknown coverage rule")
        coverage = names[0]
    if repeats or coverage:
        validate_grid(
            repeats or coverage,
            study["budget"],
            study["sampling"],
            step,
            study["flexible"],
            study["steps"],
        )
    total = parameter_count(
        energy,
        basin=selected,
        force=force,
        drift=drift is not None,
        shortlist=study.get("shortlist"),
        current=current,
        fraction=study.get("fraction"),
        strain_guard=study.get("strain_guard", False),
        cofactors=study.get("wall") is not None,
        repeats=repeats,
        coverage=coverage,
    )
    require(
        total + adjustment == study["total_parameters"],
        "Parameter count does not match energy files and settings",
    )
    return total + adjustment


def verify_rounds(study, row):
    """Check that no repeats, seeds or search-generated poses went unreported."""
    from docking.plumbline.archipelago import Plan, seeds

    plan = Plan()
    rounds = row["rounds"]
    require(
        1 <= len(rounds) <= plan.rounds
        and (study["repeats"]["adaptive"] or len(rounds) == plan.rounds)
        and [r["seed"] for r in rounds]
        == list(seeds(study["seed"], plan))[: len(rounds)]
        and all(
            r["candidates"] > 0
            and r["voters"] == min(r["candidates"], study["basin"]["limit"])
            and 0.0 <= r["support"] <= 1.0 + 1e-10
            for r in rounds
        )
        and sum(r["candidates"] for r in rounds) == row["candidates"],
        "Invalid independent search record",
    )


def verify_run(directory, scores, panel_hashes=None, *, paired_control=False):
    return verify_records(
        directory, scores, registration(), panel_hashes, paired_control=paired_control
    )


def verify_records(directory, scores, cases, panel_hashes, *, paired_control=False):
    """Check the supplied records against a separately registered case list."""
    study = json.loads((directory / "study.json").read_bytes())
    if paired_control:
        from .tandem import GNINA, LAUNCH

        require(
            directory.name == "gnina"
            and study["engine"] == "ensemble"
            and study["identity"] == {"binary": GNINA, "launcher": LAUNCH}
            and study["methods"] == ["first"],
            "Unexpected paired control",
        )
    require(
        study["seed"] == 17
        and (paired_control or study["budget"] in ("full", "half"))
        and study["modes"] == 9,
        "Unexpected seed, search budget or output count",
    )
    require(
        len(study["rows"]) == len(cases) == int((directory / "finished").read_text())
        and set(map(tuple, study["rows"])) == set(cases),
        "Prediction roster changed",
    )
    require(set(study["panels"]) == set(PANELS), "Different panels")
    if panel_hashes is not None:
        require(study["panels"] == panel_hashes, "Panel hashes changed")
    methods = study["methods"]
    if "identity" in study and not paired_control:
        verify_identity(study, directory.parent / "energy")
    counts = {m: 0 for m in methods}
    if len(counts) != len(methods) or not methods:
        raise ValueError("No methods or repeated names")
    for key in cases:
        panel, case = key
        row = json.loads((directory / panel / (case + ".json")).read_text())
        require(key == (row["panel"], row["case"]), "Mismatched prediction")
        if study.get("repeats") and not row.get("error"):
            verify_rounds(study, row)
        if row.get("error"):
            require(
                all(
                    not scores[directory.name + "/" + name][key].pose
                    for name in methods
                ),
                "A failed launch has an evaluated pose",
            )
            continue
        require(set(row["methods"]) == set(methods), "Missing result")
        for name in methods:
            receipt = row["methods"][name]
            path = directory / panel / name / (case + ".sdf")
            require(sha(path) == receipt["sha256"], "Prediction file changed")
            text = path.read_text().split("$$$$\n")
            ids = receipt["selected"]
            require(
                1 <= len(ids) == len(set(ids)) == len(text) - 1 <= study["modes"]
                and not text[-1].strip()
                and all(0 <= i < row["candidates"] for i in ids),
                "Unexpected candidate IDs",
            )
            if paired_control:
                require(
                    ids == list(range(row["candidates"])),
                    "GNINA output order changed",
                )
            else:
                for i, block in enumerate(text[:-1], 1):
                    require(
                        f">  <rank>\n{i}\n" in block,
                        "Rank does not match the SDF order",
                    )
            digest = sha256(molecule(text[0] + "$$$$\n").encode()).hexdigest()
            require(
                scores[directory.name + "/" + name][key].pose == digest,
                "Another pose was scored",
            )
            counts[name] += 1
    return dict(
        predictions=counts,
        panels=study["panels"],
        methods=methods,
        weights=study.get("weights"),
    )


def bundle(folder, studies, *, paired=False):
    paths = (folder / "first.sha", folder / "scores.csv.gz")
    require(
        sha(paths[0]) == (folder / "seal.sha").read_text().split()[0],
        "Broken prediction seal",
    )
    if (folder.parent / "prediction.sha").is_file():
        require(
            (folder / "seal.sha").read_text().strip()
            == (folder.parent / "prediction.sha").read_text().splitlines()[-1],
            "The scorer saw a different seal",
        )
    seen = set()
    for record in paths[0].read_text().splitlines():
        digest, name = record.split("  ", 1)
        p = Path(name)
        require(
            not p.is_absolute()
            and ".." not in p.parts
            and p.parts[0] in studies
            and p not in seen,
            "Invalid or repeated archived file",
        )
        require(sha(folder / p) == digest, "Sealed file changed")
        seen.add(p)
    expected = {
        p.relative_to(folder)
        for s in studies
        for p in (folder / s).rglob("*")
        if p.is_file()
    }
    require(expected == seen, "Unsealed predictions")
    scores = outcomes([paths[1]], registration())
    panels, names, reports = None, set(), {}
    for name in studies:
        report = verify_run(
            folder / name, scores, panels, paired_control=paired and name == "gnina"
        )
        panels = report["panels"]
        names.update(name + "/" + m for m in report["methods"])
        reports[name] = report["predictions"]
        if report["weights"] and (folder / "p2k").is_dir():
            for key, digest in report["weights"].items():
                weights = folder / "p2k" / (key + ".json")
                require(sha(weights) == digest, "Unexpected pilot weights")
                Score.load(weights)
    require(names == scores.keys(), "Unmatched predictions or scores")
    return dict(
        prediction_files=len(seen),
        prediction_seal=sha(paths[0]),
        scores=sha(paths[1]),
        decisions=reports,
        panels=panels,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("studies", nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = bundle(args.folder, args.studies)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(report["prediction_files"], report["decisions"], report["scores"])
