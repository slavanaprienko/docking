"""Shared plain-data contract for the portable timing release."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest, sha256
from io import StringIO
from itertools import permutations
import json
from pathlib import Path
import re


ARMS = ("fixed", "vina", "refined")
BASE = ("default", "thorough_fitted", "vina", "raw_native", "pool_ranker")
ARCHIVED = dict(fixed="pool_ranker", vina="vina", refined="choice_shift")
ENGINE_PAIRS = (("fixed", "vina"), ("refined", "vina"), ("refined", "fixed"))
CASE_COUNT, REPEAT_COUNT = 612, 36
STATUSES = ("ok", "timeout", "error")
ENDPOINTS = tuple(f"{metric}_{rank}" for metric in ("geom", "valid", "joint26", "joint8", "joint120")
                  for rank in ("first", "top9"))
SOURCE_ENDPOINTS = (
    "geom_first", "geom_nine", "valid_first", "valid_nine", "joint_first", "joint_nine",
    "short_energy_joint_first", "short_energy_joint_nine", "energy_joint_first", "energy_joint_nine",
)
RUNTIME_FIELDS = (
    "case", "cluster", "group", "ordinal", "arm", "position", "status", "wall_ns",
    "user_s", "sys_s", "common_s", "extra_s", "modes",
    "geom_first", "geom_top9", "joint26_first", "joint26_top9",
)
TIMING_FIELDS = (*RUNTIME_FIELDS, "no_pb115", "valid_first", "valid_top9", "joint8_first",
                 "joint8_top9", "joint120_first", "joint120_top9", "archived_status",
                 *(f"archived_{name}" for name in ENDPOINTS))
REPEAT_FIELDS = (*RUNTIME_FIELDS[:13], "same_ordered_poses", "same_vina_preparation")
PUBLIC_FILES = ("posex.csv", "posex-cases.csv", "posex-receipt.json")
LABEL = re.compile(r"[A-Za-z0-9_.:|+-]+\Z")
STATUS = re.compile(r"[a-z][a-z0-9_]*\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def signed(path, expected):
    path = Path(path)
    require(valid_digest(expected), f"Invalid SHA-256 for {path.name}")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"SHA-256 mismatch for {path.name}")
    return json.loads(raw)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pretty(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def table_bytes(rows, fields):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(stream.getvalue().encode(), mtime=0)


def read_table(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        require(len(set(fields)) == len(fields) and bool(fields), f"Invalid columns in {path.name}")
        rows = list(reader)
        require(all(None not in r and all(v is not None for v in r.values()) for r in rows),
                f"Malformed row in {path.name}")
    return fields, rows


def outcome_bits(values, status):
    bits = tuple(values)
    require(len(bits) == len(ENDPOINTS) and all(type(v) in (int, bool) and v in (0, 1) for v in bits),
            "Endpoints must be binary")
    require(status == "ok" or not any(bits), "A failed prediction has credited outcomes")
    require(all(a <= b for a, b in zip(bits[::2], bits[1::2], strict=True)),
            "First-pose outcome exceeds its top-nine outcome")
    for geom, valid, joint, short, long in (bits[::2], bits[1::2]):
        require(short <= long <= joint <= min(geom, valid), "Invalid physical endpoint hierarchy")
    require(bits[4] == (bits[0] & bits[2]), "Inconsistent first-pose PB26 intersection")
    return tuple(int(v) for v in bits)


def from_source(row):
    status, metrics = row["status"], row["metrics"]
    require(isinstance(status, str) and STATUS.fullmatch(status) is not None, "Invalid endpoint status")
    require(set(metrics) == set(SOURCE_ENDPOINTS) and all(type(v) is bool for v in metrics.values()),
            "Unexpected evaluation endpoints")
    return status, outcome_bits((metrics[key] for key in SOURCE_ENDPOINTS), status)


def read_public(public, size=CASE_COUNT):
    public = Path(public)
    _, metadata = read_table(public / "posex-cases.csv")
    _, accuracy = read_table(public / "posex.csv")
    coverage = defaultdict(dict)
    for row in accuracy:
        if row["panel"] != "cross" or row["arm"] not in BASE:
            continue
        arms = coverage[row["case"]]
        require(row["arm"] not in arms, "Repeated published cross control")
        arms[row["arm"]] = row
    groups, selected = {}, {}
    for row in metadata:
        name, group, cluster = (row[k] for k in ("case", "group", "cluster"))
        eligible = row["panel"] == "cross" and row["shared"] == "ok"
        if not eligible or not all(coverage.get(name, {}).get(arm, {}).get("status") == "ok" for arm in BASE):
            continue
        require(name not in selected and name.startswith("cross-")
                and all(LABEL.fullmatch(v) for v in (name, group, cluster))
                and row["no_pb115"] in ("0", "1"), "Invalid public cohort row")
        require(groups.setdefault(group, cluster) == cluster, "A public group spans dependency clusters")
        controls = {}
        for arm in ("fixed", "vina"):
            original = coverage[name][ARCHIVED[arm]]
            require((original["group"], original["cluster"]) == (group, cluster),
                    "Published accuracy and cohort groups disagree")
            require(all(original[k] in ("0", "1") for k in ENDPOINTS), "Missing public control metric")
            controls[arm] = (original["status"], outcome_bits(map(lambda k: int(original[k]), ENDPOINTS), "ok"))
        selected[name] = dict(group=group, cluster=cluster, no_pb115=int(row["no_pb115"]), controls=controls)
    require(len(selected) == size, f"Expected exactly {size} published common-success cross cases")
    return selected


def schedule(cases):
    def command_key(value):
        return sha256(f"FD070.wall.v1:{value}".encode()).digest()

    ordered = sorted(cases, key=command_key)
    require(len(ordered) % 6 == 0, "The schedule requires complete six-case order blocks")
    plan = []
    for i in range(0, len(ordered), 6):
        orders = sorted(permutations(ARMS), key=lambda p: command_key(f"{i}-" + ",".join(p)))
        plan.extend([case, list(order)] for case, order in zip(ordered[i:i + 6], orders, strict=True))
    return plan


def accuracy_counts(cases):
    """Reconcile release outcomes with the evaluator's exact count format."""
    engines = {}
    for arm in ARMS:
        fresh, archived = ([row[i][arm] for row in cases] for i in (0, 1))
        endpoints = {}
        for j, key in enumerate(SOURCE_ENDPOINTS):
            pairs = [(a[1][j], b[1][j]) for a, b in zip(fresh, archived, strict=True)]
            endpoints[key] = dict(fresh=sum(a for a, _ in pairs), archived=sum(b for _, b in pairs),
                                  wins_vs_archived=sum(a > b for a, b in pairs),
                                  losses_vs_archived=sum(a < b for a, b in pairs))
        engines[arm] = dict(fresh_statuses=dict(Counter(x[0] for x in fresh)),
                            archived_statuses=dict(Counter(x[0] for x in archived)), endpoints=endpoints)
    comparisons = {}
    for a, b in ENGINE_PAIRS:
        pairs = [(data[0][a], data[0][b]) for data in cases]
        scopes = {}
        for name, rows in (("all", pairs), ("both_success", [r for r in pairs if r[0][0] == r[1][0] == "ok"])):
            measures = {}
            for j, key in enumerate(SOURCE_ENDPOINTS):
                delta = [left[1][j] - right[1][j] for left, right in rows]
                measures[key] = {f"{a}_wins": delta.count(1), f"{b}_wins": delta.count(-1), "ties": delta.count(0)}
            scopes[name] = dict(n=len(rows), endpoints=measures)
        comparisons[f"{a}_vs_{b}"] = scopes
    return dict(n_cases=len(cases), engines=engines, paired=comparisons)
