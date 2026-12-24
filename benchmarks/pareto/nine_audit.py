"""Validate the 9-mode study on the independent suite's actual CPU assignments."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .companion import EXTRA
from .export import load, pose_digest, read_scores, scores, table, verify_run
from .nine import ALL, CHECK_SETTINGS, CLOCK_SHA, FIELDS as LANE_FIELDS, METHODS, first_pose
from .run import molecule, order
from .stage import sha
from .study import (Case, COLD_COMMIT, COLUMNS, LEGACY_COMMIT, RESULTS, digest, finite, independent_roster,
                    outcome, read, require, verify_inputs)

VERSIONS = dict(inference=COLD_COMMIT, previous=LEGACY_COMMIT,
                cli="d2f06e9ab12ec507532a206479ab487d3b372898",
                runner="a5fb20e72230f464d471989f53424a4131e10120")
# Sorted SHA-256 manifest from restoring the two Astex marker sets before timing.
EXTRA_MARKERS = "bf1a7ec069348b48aad0e21b4f082bdf9b40a962d57440f438d6157d18d5991d"
LOCATION = RESULTS.parent / "nine"
LINUX = RESULTS.parent / "linux"
# SHA-256 of the two native artifacts Trim loads from the Linux x86-64 release.
LINUX_BINARIES = {
    "archive_binary_sha256": "1aaacc58db307b8a0901eb75168f78fd9664b8e1f6b4653d124c2590212d2e4c",
    "refinement_library_sha256": "d66baed14e273f6b7858a55744f610d184bb0bc276892cc6d47a1478d4dc02a7",
}
FIELDS = (*COLUMNS, "cpu", "order", "count")
BUILD_FIELDS = (*FIELDS, "tuned_pose", "between_builds_angstrom")


def compare_poses(tuned, portable):
    """Measure movement in the receptor frame without using the crystal ligand."""
    from rdkit import Chem
    from posebusters.modules.rmsd import robust_rmsd

    tuned_pose = sha256(molecule(tuned.read_text()).encode()).hexdigest() if tuned.exists() else ""
    if not tuned_pose or not portable.exists():
        return tuned_pose, None
    a, b = (Chem.MolFromMolFile(str(p), sanitize=False, removeHs=False) for p in (tuned, portable))
    require(a is not None and b is not None and a.GetNumAtoms() == b.GetNumAtoms(),
            "Cannot read a pair of first poses")
    return tuned_pose, finite(robust_rmsd(a, b, heavy_only=True, kabsch=False))


def extra_registry(base, regular):
    from docking_benchmarks.evaluate import frozen_rows
    extra = {}
    for panel, n in EXTRA.items():
        rows = frozen_rows(panel, base / "datasets")
        require(len(rows) == n, "Companion cohort size changed")
        for r in rows:
            key = r["target"]
            if panel == "astex-sites":
                case = regular["astex", key]
                require(case.site == "occupied", "Replaced an unoccupied site")
            else:
                case = Case(panel, r["site"], r["group"])
            extra[panel, key] = case
    return extra


def verify_extra(path, spec):
    from docking_benchmarks.cpu.audit import inventory_digest
    from docking_benchmarks.evaluate import frozen_rows
    from docking_benchmarks.fingerprints import hashes, ENGINE_FILES

    registered = {}
    for panel in EXTRA:
        keys = [r["target"] for r in frozen_rows(panel, path / "datasets")]
        data = hashes(panel, data=path / "datasets")
        names = sorted(ENGINE_FILES) if panel == "astex-sites" else ENGINE_FILES
        files = {f"inputs/{k}/{n}": data[f"inputs/{k}/{n}"] for k in keys for n in names}
        roster = "target,status\n" + "".join(f"{k},included\n" for k in keys)
        files["roster.csv"] = sha256(roster.encode()).hexdigest()
        desc = dict(panel=panel, preparation="standard", sha256=files)
        expected = sha256((json.dumps(desc, indent=2) + "\n").encode()).hexdigest()
        require(expected == spec["panel_sha256"][panel], f"Registered inputs differ for {panel}")
        registered[panel] = inventory_digest({k: {n: files[f"inputs/{k}/{n}"] for n in ENGINE_FILES} for k in keys})
    return registered


def selection(base, roster):
    """Apply the independent duplicate rule for supplementary counts only."""
    records = list(read(base / "datasets/metadata/entries.csv"))
    tags = {(r["panel"], r["case"]): r["selection"] for r in records}
    require(len(records) == len(tags) == 3612 and tags.keys() ==
            {key for key in roster if key[0] != "astex-sites"}, "Different case metadata")
    require(Counter(tags.values()) == {"keep": 3599, "retired": 8, "repeat": 5},
            "Different sensitivity selection")
    return {key for key, status in tags.items() if status == "keep"}


def verify_pair(study, nine):
    """Check the two runs used the same cases, site definitions and evaluator."""
    expected = {(panel, key): labels for (panel, key), labels in nine.cases.items() if panel not in EXTRA}
    actual = {key: (case.site, case.group) for key, case in study.cases.items()}
    require(expected == actual, "Different primary panel records")
    require(study.spec["flags"] == nine.meta["flags"], "Different physical checks")
    timed = nine.meta["measurements"]
    for name in ("warm", "cold", "batch"):
        earlier = study.spec["measurements"][name]
        require(earlier["site_sha256"] == timed["site_sha256"], "Different pocket markers")
        require(all(earlier["panel_sha256"][p] == timed["panel_sha256"][p] for p in ALL if p not in EXTRA),
                "Different primary inputs")
    for panel, digest_value in study.spec["inputs"].items():
        require(nine.meta["inputs"][panel] == digest_value, "Mismatched registered inputs")


def lane_digest(assignments):
    """Reconstruct the exact CSV handed to the timing process."""
    from io import StringIO
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(LANE_FIELDS)
    for key, cpu in sorted(assignments.items()):
        writer.writerow([*key, cpu])
    return sha256(stream.getvalue().encode()).hexdigest()


def validate_spec(spec, methods=METHODS):
    require(spec["extra_sha256"] == EXTRA_MARKERS, "Different companion markers")
    require(spec["timer_sha256"] == CLOCK_SHA and spec["timeout_seconds"] == 300, "Unexpected clock")
    require(spec["workers"] == 32 and "EPYC 9575F" in spec["cpu"], "Unexpected shared processor")
    require(spec["modes"] == 9 and spec["cold"] and tuple(spec["treatments"]) == methods
            and spec["cases"] == 3628 and spec["remap"] is None, "Incomplete or remapped comparison")


def verify_sources(base, spec):
    cases = independent_roster(base)
    inventory = verify_inputs(base, spec, cases)
    inventory.update(verify_extra(base, spec))
    cases.update(extra_registry(base, cases))
    return cases, inventory


def verify_linux(tuned, packaged):
    """Both builds use the same inputs, lanes, Python runtime and packaged models."""
    require(tuned.cases == packaged.cases and tuned.retained == packaged.retained and
            tuned.lanes == packaged.lanes, "Linux comparison used different lanes or cases")
    for key in ("versions", "inputs", "flags"):
        require(tuned.meta[key] == packaged.meta[key], f"Packaged run changed {key}")
    left, right = (s.meta["measurements"] for s in (tuned, packaged))
    require({k: v for k, v in left.items() if k not in ("treatments", "started", "finished")} ==
            {k: v for k, v in right.items() if k not in ("treatments", "started", "finished")},
            "Linux comparison used different inputs or timing settings")
    require(datetime.fromisoformat(left["finished"]) <= datetime.fromisoformat(right["started"]),
            "Linux measurements overlap")
    profiles = {c + suffix for c in CHECK_SETTINGS for suffix in ("-site", "-bounds")}
    require(set(packaged.meta["models"]) == profiles, "Incomplete Linux model inventory")
    for name in sorted(profiles):
        a, b = (s.meta["models"][name] for s in (tuned, packaged))
        require(a["versions"] == b["versions"] and a["models"] == b["models"],
                f"Packaged run changed software or models for {name}")
        require(all(b[k] == digest for k, digest in LINUX_BINARIES.items()),
                f"Unrecognized Linux binary for {name}")
    for code in CHECK_SETTINGS:
        for key, old in tuned.trim[code].items():
            new = packaged.trim[code][key]
            before, distance = packaged.agreement[code][key]
            require(old.pose == before and (distance is not None) == bool(old.pose and new.pose),
                    "Unpaired first poses in the Linux comparison")
            if old.pose and old.pose == new.pose:
                require(distance <= 1e-8, "Different coordinates for identical molecular blocks")
                require((old.rmsd, old.checks, old.error) == (new.rmsd, new.checks, new.error),
                        f"Different evaluation of the same first pose at {key}/{code}")


def panel_scores(path, paired, packaged):
    rows = read_scores(path)
    if not paired:
        require(not packaged, "The Linux validation needs the paired run")
        return rows
    # The scorer prefixes calls from the second run after confirming the same inputs.
    # Check the complete combined roster before splitting the two sets of receipts.
    expected = set(METHODS) | {"reference-" + name for name in CHECK_SETTINGS}
    sizes = Counter(name for _, name in rows)
    require(set(sizes) == expected and len(set(sizes.values())) == 1 and
            len({key for key, _ in rows}) == sizes[METHODS[0]], "Incomplete paired score file")
    return {(k, name.removeprefix("reference-")): row for (k, name), row in rows.items()
            if name.startswith("reference-") == packaged}


def export(base, source, scored, destination, *, paired=False, tuned_source=None, symmetry=None):
    packaged = tuned_source is not None
    if packaged:
        from importlib.metadata import version
        import rdkit
        require(version("posebusters") == "0.4.4" and rdkit.__version__ == "2024.09.1",
                "Use the scoring environment to compare the two builds")
    spec = load(source / "study.json")
    methods = CHECK_SETTINGS if packaged else METHODS
    validate_spec(spec, methods)
    spec["finished"] = (source / "finished").read_text().strip()
    require(datetime.fromisoformat(spec["finished"]) > datetime.fromisoformat(spec["started"]), "Clock error")
    cases, inventory = verify_sources(base, spec)
    retained = selection(base, cases)
    from docking_benchmarks.protocol import FLAGS
    lane_path = source / "lanes.csv"
    require(sha(lane_path) == spec["lanes_sha256"], "Lane file changed")
    lanes = {(r["panel"], r["case"]): int(r["logical_cpu"]) for r in read(lane_path)}
    require(lanes.keys() == cases.keys() and len(set(lanes.values())) == 32, "Different case assignments")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    signatures = {}
    with TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "nine"
        out.mkdir()
        with (out / "cases.csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["panel", "case", "site", "group", "logical_cpu", "retained"])
            for key, case in sorted(cases.items()):
                writer.writerow([*key, case.site, case.group, lanes[key], int(key in retained)])
        with table(out / "outcomes.csv.gz", BUILD_FIELDS if packaged else FIELDS) as writer:
            for panel in ALL:
                raw = panel_scores(scored / (panel + ".csv"), paired, packaged)
                folder = source / "receipts" / panel
                expected = {k for p, k in cases if p == panel}
                require({f.stem for f in folder.glob("*.json")} == expected, f"Incomplete panel {panel}")
                for key in sorted(expected):
                    calls = load(folder / (key + ".json"))
                    plan = sorted(methods, key=lambda name: order(f"nine/{panel}/{key}/{name}"))
                    require(list(calls) == plan, "Changed invocation order")
                    case = cases[panel, key]
                    data = []
                    for i, name in enumerate(plan):
                        call = calls[name]
                        score = raw.pop((key, name))
                        require(call["cpu"] == lanes[panel, key] and score["cpu"] == spec["cpu"],
                                "Case moved to another CPU")
                        require(score["site"] == case.site and float(score["seconds"]) == call["seconds"]
                                and ((score["status"] == "0") == (call["status"] == 0)), "Conflicting receipts")
                        first = source / "predictions" / panel / name / (key + ".sdf")
                        full = source / "shortlists" / panel / name / (key + ".sdf")
                        if call["status"]:
                            require(call["poses"] == 0 and not full.exists(), "Pose for a failed call")
                            signature = None
                        else:
                            require(sha(full) == call["list_sha256"], "Shortlist changed")
                            n, block = first_pose(full.read_text())
                            require(n == call["poses"] and block == first.read_text(), "Wrong first pose")
                            data.append(verify_run(call["run"], name, case.occupied, signatures, modes=9))
                            signature = call["files"][name]
                        value = scores(score, panel, key, name, pose_digest(first, signature), FLAGS)
                        if packaged:
                            path = tuned_source / "predictions" / panel / name / (key + ".sdf")
                            before, distance = compare_poses(path, first)
                            value.update(tuned_pose=before, between_builds_angstrom=distance)
                        writer.writerow(dict(value, cpu=call["cpu"], order=i, count=call["poses"]))
                    require(all(x == data[0] for x in data), f"Input change for {panel}/{key}")
                require(not raw, "Unknown measurement")
        if symmetry is not None:
            copyfile(symmetry, out / "symmetry.csv.gz")
        manifest = dict(measurements=spec, versions=VERSIONS, inputs=inventory, flags=FLAGS, models=signatures,
                        sha256={f.name: digest(f) for f in out.iterdir()})
        (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        out.rename(destination)


class Study:
    def __init__(self, folder=LOCATION, *, packaged=False):
        methods = CHECK_SETTINGS if packaged else METHODS
        self.meta = load(folder / "manifest.json")
        validate_spec(self.meta["measurements"], methods)
        require(self.meta["versions"] == VERSIONS, "Unrecognized comparison source version")
        sums = self.meta["sha256"]
        expected = {"cases.csv", "outcomes.csv.gz"}
        self.symmetry = folder / "symmetry.csv.gz"
        if not packaged and self.symmetry.exists():
            expected.add(self.symmetry.name)
        require(set(sums) == expected and
                all(digest(folder / key) == value for key, value in sums.items()), "Modified records")
        self.lanes = {}
        self.retained = set()
        self.cases = {}
        for row in read(folder / "cases.csv"):
            key = row["panel"], row["case"]
            require(key not in self.lanes and row["panel"] in ALL, "Invalid registered case")
            self.lanes[key] = int(row["logical_cpu"])
            self.cases[key] = (row["site"], row["group"])
            require(row["retained"] in ("0", "1"), "Invalid sensitivity flag")
            if row["retained"] == "1":
                self.retained.add(key)
        require(len(self.retained) == 3599 and
                sum(k[0] not in EXTRA for k in self.retained) == 2759, "Wrong sensitivity sample")
        require(len(self.cases) == 3628 and len(set(self.lanes.values())) == 32, "Wrong coverage")
        require(lane_digest(self.lanes) == self.meta["measurements"]["lanes_sha256"],
                "Stored CPUs differ from the original assignment")
        self.trim = {n: {} for n in methods}
        self.counts = defaultdict(Counter)
        self.agreement = defaultdict(dict)
        schedules = {}
        poses = {}
        for row in read(folder / "outcomes.csv.gz"):
            require(tuple(row) == (BUILD_FIELDS if packaged else FIELDS), "Unknown measurement layout")
            key, name = (row["panel"], row["case"]), row["method"]
            require(name in self.trim and key not in self.trim[name], "Duplicate or unknown treatment")
            require(int(row["cpu"]) == self.lanes[key], "CPU lane differs from assignment")
            if key not in schedules:
                schedule = sorted(methods, key=lambda n: order(f"nine/{key[0]}/{key[1]}/{n}"))
                schedules[key] = {code: i for i, code in enumerate(schedule)}
            require(int(row["order"]) == schedules[key][name], "Changed within-case order")
            item = outcome(row)
            count = int(row["count"])
            require(item.seconds is not None and 0 <= count <= 9 and
                    (count > 0) == bool(item.pose) == (item.error != "engine_failure"), "Missing command")
            if item.pose:
                require(len(item.pose) == 64 and all(c in "0123456789abcdef" for c in item.pose),
                        "Invalid pose digest")
                combo = item.near, item.hit, item.error
                require(poses.setdefault((key, item.pose), combo) == combo, "Different score for one pose")
            if packaged:
                distance = row["between_builds_angstrom"]
                self.agreement[name][key] = row["tuned_pose"], finite(distance) if distance else None
            self.trim[name][key] = item
            self.counts[name][count] += 1
        require(all(records.keys() == self.cases.keys() for records in self.trim.values()), "Missing cases")

    def comparators(self, base):
        """Link to the independent suite by case, processor and all three input hashes."""
        cases, inputs = verify_sources(base, self.meta["measurements"])
        require(inputs == self.meta["inputs"] and
                self.cases == {k: (v.site, v.group) for k, v in cases.items()}, "Different case roster")
        from docking_benchmarks.leaderboard.model import REGISTRY, Leaderboard
        from docking_benchmarks.leaderboard.integrity import verify
        from docking_benchmarks.leaderboard.matched import published
        from docking_benchmarks.case import LABELS
        from docking_benchmarks.protocol import FLAGS
        require(list(FLAGS) == self.meta["flags"], "Physical checks differ")
        frozen = Leaderboard(base.resolve(), REGISTRY)
        verify(frozen)
        board = published(frozen)
        require(self.retained == selection(base, self.cases)
                and {k for _, k in self.retained} == board.keep, "Updated comparator selection")
        results = {name: {} for name in LABELS.values()}
        self.alternatives = {name: {} for name in results}
        for panel in ALL:
            study = board.sites.study[panel] if panel == "astex-sites" else board.study[panel]
            require(study.audit["input_inventory_sha256"] == inputs[panel], f"Different inputs in {panel}")
            for row in study.rows:
                key = panel, row["case"]
                label = LABELS[row["engine"]]
                target = results[label]
                value = row["aromatic_rmsd_angstrom"]
                self.alternatives[label][key] = finite(value) if value else None
                require(key not in target and int(row["logical_cpu"]) == self.lanes[key]
                        and row["cpu"] == self.meta["measurements"]["cpu"], "Unpaired processor or case")
                target[key] = outcome(dict(row, error=row["evaluation_error"], pose=row["prediction_sha256"],
                                           checks="".join(row[f] or "-" for f in FLAGS)))
        require(all(r.keys() == self.cases.keys() for r in results.values()), "Incomplete comparator")
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output", type=Path, default=LOCATION)
    parser.add_argument("--linux", type=Path, help="Second time run with the packaged Linux binaries")
    parser.add_argument("--symmetry", type=Path, help="Paired aromatic RMSD file from the saved first poses")
    args = parser.parse_args()
    paired = args.linux is not None
    package = args.output.parent / "linux"
    if paired and (package.exists() or package == args.output):
        parser.error("Use a fresh output folder and leave its sibling linux/ free")
    export(args.benchmark, args.measurements, args.scores, args.output, paired=paired, symmetry=args.symmetry)
    tuned = Study(args.output)
    if args.symmetry:
        from .symmetry import read_distances
        read_distances(tuned.symmetry, tuned.trim, {k: v for k, v in tuned.cases.items() if k[0] not in EXTRA}, CHECK_SETTINGS)
    if paired:
        export(args.benchmark, args.linux, args.scores, package, paired=True, tuned_source=args.measurements)
        verify_linux(tuned, Study(package, packaged=True))


if __name__ == "__main__":
    main()
