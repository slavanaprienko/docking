"""The frozen eight panels, software versions and treatment codes for Trim 0.16."""
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from .stage import PANELS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WARM = tuple("q32 q16 q4 n16 n4 w4 w1 q16-box w1-box n1".split())
COLD = tuple("s32 s32-box s16 n32 q16 q16-box n16 n16-box n4 n4-box n1 w4 w1 w1-box v015".split())
LIBRARY = tuple("s32 s16 n32 q16 n16 n4 n1 w4 w1".split())
SHADOW = ("w1-archive", "w1-raw", "w1-prefix", "w1-secondary", "w1-expanded",
          "w1-rigging", "w1-ballast", "w1-shift", "q32-archive", "q16-archive")
NAMES = {"s": "Sprint", "q": "Scout", "n": "Cruise", "w": "Deep"}
FAMILIES = dict(astex="Astex", posex="PoseX-CD", posebusters="PoseBusters",
                wierbowski="Wierbowski", tide="Tide")
SIZES = dict(zip(PANELS, (1112, 463, 308, 178, 33, 463, 178, 37), strict=True))
GROUPS = dict(astex=65, posex=83, posebusters=293, wierbowski=86, tide=49)
COLD_COMMIT = "3bc91b3a52c9dca87a05e852fb5a17b678a68730"
WARM_COMMIT = "9e2ab20cdeb567e3f2b6d196ccd2b8bc833cfdfe"
LEGACY_COMMIT = "475479a2ad21fb6236a8b6c1a3589dcf790f8305"
COLUMNS = ("panel", "case", "method", "pose", "rmsd_angstrom", "within_2A", "valid_top1",
           "checks", "error", "seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, *, positive=False):
    f = float(value)
    require(math.isfinite(f) and (f > 0 if positive else f >= 0), f"Invalid measurement {value}")
    return f


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def digest(path):
    with path.open("rb") as handle:
        sha = sha256()
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(data)
        return sha.hexdigest()


def panel_id(name):
    return name.split("-extension")[0] + ("-added" if "-extension" in name else "")


@dataclass(frozen=True, slots=True)
class Case:
    cohort: str
    site: str
    group: str

    @property
    def family(self):
        return self.cohort.split("-")[0]

    @property
    def occupied(self):
        return self.site in ("independent", "occupied")


def independent_roster(path):
    """Import from the independent registry, never from a set of successful calls."""
    sys.path.insert(0, str(path.resolve()))
    from docking_benchmarks.leaderboard.model import Leaderboard, REGISTRY

    board = Leaderboard(path.resolve(), REGISTRY)
    pb = {r["case"]: r["panel_group"] for r in read(path / "datasets/metadata/redocking-groups.csv")
          if r["panel"] == "posebusters"}
    result = {}
    for name, cohort in board.cohorts.items():
        panel = panel_id(name)
        if panel not in PANELS:
            continue
        for entry in cohort.cases.values():
            key = panel, entry.id
            require(key not in result, f"Duplicate independent case {key}")
            group = pb[entry.id] if panel == "posebusters" else entry.group
            result[key] = Case(name, entry.site, group)
    check_roster(result)
    return result


def check_roster(cases):
    require(Counter(k[0] for k in cases) == SIZES, "Incorrect panel sizes")
    require(all(panel_id(c.cohort) == p and c.group for (p, _), c in cases.items()),
            "Missing group or wrong cohort")
    require(Counter(c.site for c in cases.values()) ==
            {"occupied": 877, "apo": 235, "independent": 1352, "crystal-centered": 308},
            "Mismatched pocket sources")
    for family, size in GROUPS.items():
        require(len({c.group for c in cases.values() if c.family == family}) == size,
                f"Changed group count for {family}")


def verify_inputs(path, run, cases):
    """Reconstruct the manifests used on the isolated worker from public fingerprints."""
    sys.path.insert(0, str(path.resolve()))
    from docking_benchmarks.cpu.audit import inventory_digest
    from docking_benchmarks.evaluate import frozen_rows
    from docking_benchmarks.fingerprints import hashes, ENGINE_FILES

    def manifest(value, sort=False):
        return sha256((json.dumps(value, indent=2, sort_keys=sort) + "\n").encode()).hexdigest()

    markers, inventory = {}, {}
    for panel in PANELS:
        keys = [r["target"] for r in frozen_rows(panel, path / "datasets")]
        require({k for p, k in cases if p == panel} == set(keys), f"Different cases for {panel}")
        data = hashes(panel, data=path / "datasets")
        repaired = panel in ("astex", "wierbowski-added")
        if repaired:
            data.update(hashes("repairs", data=path / "datasets"))
        roster = "target,status\n" + "".join(f"{key},included\n" for key in keys)
        files = {f"inputs/{key}/{name}": data[f"inputs/{key}/{name}"] for key in keys for name in ENGINE_FILES}
        files["roster.csv"] = sha256(roster.encode()).hexdigest()
        desc = dict(panel=panel, preparation="posex" if panel.startswith("posex") else "standard", sha256=files)
        if repaired:
            desc.update(repaired=True)
        require(manifest(desc) == run["panel_sha256"][panel], f"Staged inputs differ for {panel}")
        inventory[panel] = inventory_digest({k: {f: files[f"inputs/{k}/{f}"] for f in ENGINE_FILES}
                                             for k in keys})
        for key in keys:
            name = f"inputs/{key}/site.sdf"
            require((name in data) == cases[panel, key].occupied, f"Unexpected marker for {panel}/{key}")
            if name in data:
                markers[f"{panel}/{key}.sdf"] = data[name]
    require(len(markers) == 2229 and manifest(markers, sort=True) == run["site_sha256"],
            "Pocket evidence differs from the registered markers")
    return inventory


def title(label):
    if label == "v015":
        return "Trim 0.15"
    code = label.removesuffix("-box")
    budget = "full" if code[1:] == "1" else "1/" + code[1:]
    return f"{NAMES[code[0]]} {budget}" + (" · box" if label.endswith("-box") else "")


@dataclass(frozen=True, slots=True)
class Outcome:
    near: bool
    hit: bool
    seconds: float | None
    pose: str
    error: str
    rmsd: float | None = None
    checks: str = ""


def outcome(row):
    """Recompute both endpoints, including the exact 2 Å boundary."""
    error = row["error"]
    rmsd = finite(row["rmsd_angstrom"]) if row["rmsd_angstrom"] else None
    checks = row["checks"]
    require(len(checks) == 20 and set(checks) <= set("10-"), "Invalid physical checks")
    require(error in ("", "engine_failure", "evaluation_failure", "preparation_failure"),
            f"Unknown result status {error}")
    require(not error or rmsd is None, "A failed call cannot supply RMSD")
    near = rmsd is not None and rmsd <= 2
    hit = near and checks == "1" * 20
    require((str(int(near)), str(int(hit))) == (row["within_2A"], row["valid_top1"]),
            "First-pose endpoint mismatch")
    seconds = finite(row["seconds"], positive=True) if row["seconds"] else None
    return Outcome(near, hit, seconds, row["pose"], error, rmsd, checks)


def verify_manifest(base):
    records = json.loads((base / "manifest.json").read_text())
    expected = {p.name: digest(p) for p in base.iterdir()
                if p.is_file() and p.name != "manifest.json"}
    require(records["sha256"] == expected, "Study files differ from the manifest")
    require(records["versions"] == dict(cold=COLD_COMMIT, warm=WARM_COMMIT, legacy=LEGACY_COMMIT),
            "Unexpected inference source version")
    require(len(set(records["flags"])) == 20, "Expected twenty distinct physical checks")
    return records
