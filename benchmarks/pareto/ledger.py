"""Check all predictions, paired clocks, library membership and pose-agreement decisions."""
from hashlib import sha256
import math

from .consensus import PAIRS, THRESHOLD
from .run import order
from .study import (COLD, COLUMNS, LIBRARY, SHADOW, WARM, Case, check_roster, finite, outcome, read,
                    require, verify_manifest)


def read_cases(path):
    cases = {}
    for row in read(path):
        key = row["panel"], row["case"]
        require(key not in cases, f"Duplicate case {key}")
        cases[key] = Case(row["cohort"], row["site"], row["group"])
    check_roster(cases)
    return cases


def read_panel(path, names, keys, timed):
    rows = {name: {} for name in names}
    for item in read(path):
        require(tuple(item) == COLUMNS, "Incorrect measurement columns")
        name, key = item["method"], (item["panel"], item["case"])
        require(name in rows and key not in rows[name], f"Repeated or unknown measurement at {name}/{key}")
        result = outcome(item)
        require((result.seconds is not None) == (name in timed), f"Unexpected timing for {name}")
        require((result.error == "engine_failure" and not result.pose)
                or (result.error != "engine_failure" and len(result.pose) == 64
                    and all(k in "0123456789abcdef" for k in result.pose)), f"Bad prediction digest {key}")
        rows[name][key] = result
    for name, values in rows.items():
        require(values.keys() == keys, f"Incomplete panel for {name}")
    return rows


def read_calls(path, names, keys):
    calls = {name: {} for name in names}
    cpus = {}
    for item in read(path):
        name = item["method"]
        key = item["panel"], item["case"]
        require(name in calls and key not in calls[name], f"Duplicate or unknown invocation {name}/{key}")
        require(cpus.setdefault(key, item["cpu"]) == item["cpu"], "Logical CPU changed within case")
        calls[name][key] = item
    require(len(set(cpus.values())) == 16, "Unexpected number of CPU workers")
    for name in names:
        require(calls[name].keys() == keys, f"Incomplete invocation table for {name}")
    for key in keys:
        sequence = sorted(names, key=lambda name: order("/".join((*key, name))))
        for n, name in enumerate(sequence):
            require(int(calls[name][key]["order"]) == n, "Inconsistent timing order")
    return calls


def read_batches(path, names):
    durations = {name: {} for name in names}
    ids, members, cores = {}, {}, {}
    for row in read(path):
        label, batch = row["method"], row["batch"]
        method_order = sorted(names, key=lambda name: order(batch + "/" + name))
        require(method_order[int(row["order"])] == label, "Incorrect library order")
        require(label in durations and batch not in durations[label], "Duplicate batch")
        require(cores.setdefault(batch, row["cpu"]) == row["cpu"], "CPU changed within batch")
        durations[label][batch] = finite(row["seconds"], positive=True)
        group = row["cases"].split()
        require(len(group) == int(row["size"]) >= 2, "Invalid number of queries")
        require(sha256("\n".join(group).encode()).hexdigest()[:16] == batch, "Incorrect batch fingerprint")
        if batch not in ids:
            ids[batch] = group
            for case in group:
                key = tuple(case.split("/"))
                require(key not in members, "Repeated query in multiple libraries")
                members[key] = batch
        require(ids[batch] == group, "Different inputs to a shared batch")
    require(len(ids) == 240 and len(members) == 935, "Wrong number of batches or ligands")
    require(all(calls.keys() == ids.keys() for calls in durations.values()), "Missing batch measurements")
    return durations, members


def read_consensus(path, results):
    """Reconstruct a fixed rule from predicted coordinates without using any outcome as input."""
    choices = {name: {} for name in PAIRS}
    for row in read(path):
        name, key = row["selector"], (row["panel"], row["case"])
        require(name in PAIRS and key not in choices[name], "Unknown or duplicate agreement rule")
        a, b = PAIRS[name]
        gap = finite(row["gap_A"]) if row["gap_A"] else math.inf
        if any(not results[method][key].pose for method in (a, b)):
            require(math.isinf(gap), "Cannot compare a missing prediction")
        decision = row["selected"]
        # Exact coordinates determine the decision. The log keeps six decimal places.
        require(decision in (b, "w1") and (gap <= THRESHOLD + 0.5e-6 if decision == b
                                           else gap >= THRESHOLD - 0.5e-6), "Incorrect agreement decision")
        total = sum(results[m][key].seconds for m in dict.fromkeys((a, b, decision)))
        require(abs(total - finite(row["seconds_sum"])) < 1e-9, "Incomplete agreement clock")
        choices[name][key] = (decision, total)
    require(all(group.keys() == results["w1"].keys() for group in choices.values()), "Missing decisions")
    return choices


class Study:
    def __init__(self, path):
        self.spec = verify_manifest(path)
        self.cases = read_cases(path / "cases.csv")
        roster = self.cases.keys()
        self.cold = read_panel(path / "cold.csv.gz", COLD, roster, COLD)
        self.cold_calls = read_calls(path / "cold-calls.csv.gz", COLD, roster)
        self.warm = read_panel(path / "warm.csv.gz", WARM + SHADOW, roster, WARM)
        self.warm_calls = read_calls(path / "warm-calls.csv.gz", WARM, roster)
        self.durations, self.members = read_batches(path / "batch-calls.csv.gz", LIBRARY)
        require(self.members.keys() <= roster, "Unknown library queries")
        self.batch = read_panel(path / "batch.csv.gz", LIBRARY, self.members.keys(), ())
        self.consensus = read_consensus(path / "consensus.csv.gz", self.cold)
        for key in roster:
            seen = {}
            for panel in (self.cold, self.warm, self.batch if key in self.members else {}):
                for records in panel.values():
                    r = records[key]
                    endpoints = r.near, r.hit, r.error
                    if r.pose:
                        require(seen.setdefault(r.pose, endpoints) == endpoints,
                                f"Identical predictions with inconsistent scores for {key}")
