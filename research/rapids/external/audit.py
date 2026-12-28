"""Verify the published external counts and intervals using only this checkout."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

from research.tributary.kit import load, sha
from research.tributary.verify import check
from . import infer, stats

# The five original panels and two companions declared in RELEASE.md.
PANELS = {
    "posex": ("PoseX-CD human", 38, {"independent": 463}),
    "astex": ("Astex Non-native", 65, {"occupied": 877, "apo": 235}),
    "astex-reverse": ("Astex reverse", 53, {"occupied": 488}),
    "wierbowski": ("Wierbowski", 27, {"independent": 178}),
    "tide": ("Tide", 33, {"independent": 33}),
    "posebusters": ("PoseBusters v2", 293, {"crystal-centered": 308}),
    "redocking": ("PoseX-SD", 313, {"crystal-centered": 352}),
}


def panel(name, data):
    _, groups, sites = PANELS[name]
    n = sum(sites.values())
    check(
        data["site_counts"] == sites
        and data["cases"] == n
        and data["groups"] == groups,
        f"{name} registered cohort",
    )
    expected = stats.inspect(data["counts"])
    for key, value in expected.items():
        check(value == data[key], f"{name} {key}")
    errors = n - data["calls"].get("ok", 0)
    check(
        sum(data["calls"].values()) == n
        and 0 <= errors <= data["failures"][0]
        and all(
            re.fullmatch("[a-f0-9]{64}", data[k])
            for k in ("score_sha256", "baseline_sha256")
        ),
        f"{name} attempts",
    )
    timings = data["timing_common"]
    paired = timings[0]["n"]
    check(
        data["jade_all"]["n"] == n
        and len(timings) == len(stats.METHODS)
        and 0 < paired <= n
        and all(t["n"] == paired for t in timings)
        and (paired != n or timings[0] == data["jade_all"])
        and all(
            math.isfinite(t[k]) and t[k] > 0
            for t in [*timings, data["jade_all"]]
            for k in ("mean", "median")
        ),
        f"{name} clock",
    )


def verify(folder):
    report = load(folder / "external.json")
    freeze = load(folder / "freeze.json")
    src = Path(__file__).parent
    check(
        report["freeze"] == sha(folder / "freeze.json")
        and report["archive"] == freeze["archive_sha256"]
        and report["benchmark"] == "headwaters-v1.0.0"
        and report["bootstrap"] == dict(draws=10000, seed=17, unit="registered_group")
        and tuple(report["methods"]) == stats.METHODS
        and tuple(report["labels"]) == stats.LABELS
        and report["panels"].keys() == PANELS.keys()
        and report["scripts"]
        == {
            name: sha(src / name)
            for name in (
                "pack.py",
                "infer.py",
                "submission.py",
                "judge.sh",
                "report.py",
                "stats.py",
            )
        },
        "external protocol",
    )
    proof = report["submission"]
    identity = (
        "packet",
        "command",
        "launcher",
        "runner",
        "workers",
        "timeout",
        "cases",
        "status",
        "calls",
        "wall_seconds",
    )
    raw = json.dumps({k: proof[k] for k in identity}, sort_keys=True, indent=2)
    fingerprint = hashlib.sha256(raw.encode()).hexdigest()
    log = (folder / "external-inference.txt").read_text()
    reference = (folder / "release/inference.txt").read_text()
    binaries = [
        s
        for s in log.splitlines()
        if re.match(r"^[a-f0-9]{64}  (isolated|docking/tributary/_rill.*\.so)$", s)
    ]
    check(
        proof["receipt"] == fingerprint
        and f"{fingerprint}  /work/results/bench/manifest.json" in log
        and "Denied other case data and network sockets" in log
        and len(binaries) == 2
        and all(b in reference for b in binaries)
        and proof["launcher"] + "  isolated" in binaries
        and proof["command"] == infer.COMMAND == freeze["command"][0]
        and proof["workers"] == infer.WORKERS == freeze["workers"]
        and proof["timeout"] == infer.TIMEOUT == freeze["timeout"]
        and proof["cases"] == infer.COUNT
        and proof["wall_seconds"] > 0
        and proof["runner"] == sha(infer.__file__),
        "external inference record",
    )
    judge = (folder / "external-scoring.txt").read_text().splitlines()
    started = datetime.strptime(judge[0], "%a %b %d %H:%M:%S UTC %Y").replace(
        tzinfo=timezone.utc
    )
    check(
        datetime.fromisoformat(proof["sealed"]) <= started
        and f"Verified {infer.COUNT} registered input triples" in judge
        and judge[-1] == "EXTERNAL_SCORED",
        "external seal and judge",
    )
    by_status = Counter()
    for name, data in report["panels"].items():
        panel(name, data)
        by_status.update(data["calls"])
        score = f"jade  {data['hits'][0]}/{data['cases']} valid first poses  {data['failures'][0]} failures"
        check(score in judge, f"{name} judge")
    check(
        dict(by_status) == proof["status"] and sum(by_status.values()) == infer.COUNT,
        "external totals",
    )
    print("Verified external denominators and intervals across all seven panels.")
