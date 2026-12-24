"""Audit complete worker shards against a frozen CPU cohort and publish safe receipts."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

from benchmarks.cpu.extension.evaluate import FLAGS
from benchmarks.cpu.extension.pdbqt import first_model
from benchmarks.cpu.extension.run import INPUTS, RELEASE, TIMEOUT, atomic_json, digest, predicted_path, read_roster
from benchmarks.cpu.launch import METHODS


VINA_SHA256 = "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"
GNINA_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"
QVINA_SOURCE_SHA256 = "c59148597047304f71a38d79808326eabd27bf638cebe1cbb90cfadef4147748"
BINARY_NAMES = {"vina", "qvina2", "smina", "gnina", "ensemble", "docking", "docking-pose-archive", "libdocking-rigid.so"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def inventory_digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def frozen_inputs(roster_path, manifest_path):
    rows = read_roster(roster_path)
    inputs = {row["target"]: {} for row in rows}
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("roster.csv") == digest(roster_path), "Frozen roster hash differs from input manifest")
    for key, value in manifest.items():
        require(valid_sha(value), f"Invalid frozen input hash: {key}")
        if key.startswith("inputs/"):
            parts = key.split("/")
            require(len(parts) == 3 and parts[1] in inputs and parts[2] in INPUTS, f"Unexpected frozen input: {key}")
            inputs[parts[1]][parts[2]] = value
    for row in rows:
        if row["status"] == "included":
            require(set(INPUTS[:3]) <= inputs[row["target"]].keys(), f"Frozen case lacks required inputs: {row['target']}")
    return rows, inputs


def validate_bootstrap(path, manifest):
    require(digest(path) == manifest["bootstrap_sha256"], "Bootstrap receipt hash differs from worker manifest")
    bootstrap = json.loads(path.read_text())
    require(bootstrap["release_commit"] == RELEASE, "Bootstrap uses a different Trim release")
    hashes = bootstrap["sha256"]
    # Bootstrap keys were either relative to its installation or absolute.
    normalized = {"/".join(Path(name).parts[-2:]): sha for name, sha in hashes.items()}
    for engine in ("vina", "qvina2", "smina", "gnina"):
        require(normalized.get("tools/" + engine) == manifest["binaries"][engine],
                f"Bootstrap {engine} fingerprint differs from run manifest")
    require(normalized.get("assets/gnina-1.3.3") == GNINA_SHA256, "Unexpected GNINA release asset")
    require(normalized.get("assets/qvina-source.tar.gz") == QVINA_SOURCE_SHA256, "Unexpected QuickVina source")
    require(normalized.get("assets/vina-1.2.7") == VINA_SHA256, "Unexpected Vina release asset")
    for name in ("docking", "docking-pose-archive", "libdocking-rigid.so"):
        if "build/" + name in normalized:
            require(normalized["build/" + name] == manifest["binaries"][name], f"Trim {name} fingerprint differs")
    require("smina-2020.12.10" in bootstrap["versions"]["conda"], "Unexpected smina package version")


def validate_manifest(manifest, preparation):
    config = {key: value for key, value in manifest.items() if key != "id"}
    expected = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    require(manifest["id"] == expected, "Worker manifest configuration hash differs")
    require(manifest["release_commit"] == RELEASE, "Worker has a different Trim release")
    require(manifest["preparation"] == preparation if "preparation" in manifest else preparation == "standard",
            "Worker receptor preparation protocol differs")
    require(len(manifest["methods"]) == len(METHODS) and set(manifest["methods"]) == set(METHODS),
            "Worker does not declare all six engines")
    require((manifest["seed"], manifest["threads"], manifest["timeout"]) == (17, 1, TIMEOUT),
            "Worker seed, CPU budget, or timeout differs")
    hashes = manifest["binaries"]
    require(set(hashes) == BINARY_NAMES and all(valid_sha(value) for value in hashes.values()),
            "Missing or invalid declared binary fingerprints")
    require(hashes["vina"] == VINA_SHA256 and hashes["gnina"] == hashes["ensemble"],
            "Unexpected Vina binary or differing GNINA configuration binaries")
    require(manifest.get("bootstrap_sha256") is None or valid_sha(manifest["bootstrap_sha256"]),
            "Invalid bootstrap fingerprint")
    hardware = manifest["hardware"]
    require(isinstance(hardware["cpu_model"], str) and bool(hardware["cpu_model"].strip())
            and hardware["architecture"] == "x86_64" and bool(hardware["lanes"]), "Invalid CPU hardware declaration")
    require(all(int(lane) in hardware["affinity"] for lane in hardware["lanes"]), "CPU lane outside declared affinity")
    require(0 <= manifest["shard_index"] < manifest["shards"], "Invalid worker shard index")


def worker_roster(worker, manifest, full, supplied):
    """Verify a retained subroster or reconstruct its CSV from frozen rows."""
    order = list(manifest["inputs"])
    require(set(order) <= full.keys(), "Worker manifest contains unknown cases")
    expected = manifest["roster_sha256"]
    path = supplied
    if path is None and (worker / "roster.csv").is_file():
        path = worker / "roster.csv"
    if path is not None:
        require(digest(path) == expected, "Worker subroster hash differs")
        rows = read_roster(path)
        require([row["target"] for row in rows] == order and all(row == full[row["target"]] for row in rows),
                "Worker subroster differs from frozen roster")
        verified = True
    else:
        # The runner preserves roster order in manifest.inputs. Most workers
        # transfer only receipts, so reproduce the two standard CSV endings.
        verified = False
        for ending in ("\n", "\r\n"):
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, list(next(iter(full.values()))), lineterminator=ending)
            writer.writeheader()
            writer.writerows(full[key] for key in order)
            verified |= hashlib.sha256(stream.getvalue().encode()).hexdigest() == expected
    if manifest["shards"] != 1:
        require(verified, "A modulo-sharded worker requires verifiable roster order")
    selected = [(index, key) for index, key in enumerate(order)
                if index % manifest["shards"] == manifest["shard_index"]]
    require(selected, "Worker has no assigned frozen cases")
    return selected, verified


def check_command(result, engine):
    args = result.get("command", [])
    expected = {"--seed": "17", "--modes": "9", "--threads": "1"} if engine == "trim" else {
        "--seed": "17", "--num_modes": "9", "--cpu": "1", "--exhaustiveness": "8"}
    if engine in ("gnina", "ensemble"):
        expected["--cnn_scoring"] = "rescore"
        require("--no_gpu" in args, "GNINA receipt lacks CPU-only flag")
    if engine == "gnina":
        expected["--cnn"] = "fast"
    elif engine == "ensemble":
        require("--cnn" not in args, "GNINA default ensemble changed CNN")
    if engine == "trim" and "--search-budget" in args:
        expected["--search-budget"] = "full"
    for flag, value in expected.items():
        require(args.count(flag) == 1 and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1] == value,
                f"{engine} command changed {flag}")


def checked_artifact(path, expected, kind, checks, strict):
    require(valid_sha(expected), f"Missing declared {kind} SHA-256")
    if path.is_file():
        require(digest(path) == expected, f"{kind} hash differs: {path.name}")
        checks[kind + "_verified"] += 1
        return True
    checks[kind + "_unavailable"] += 1
    require(not strict, f"Missing retained {kind} artifact")
    return False


def validate_score(score, status):
    flags = score.get("flags", score.get("pb_flags", {}))
    require(not flags or set(flags) == set(FLAGS), "Unexpected physical-check schema")
    rmsd = score.get("rmsd")
    require(rmsd is None or (isinstance(rmsd, (float, int)) and math.isfinite(rmsd)),
            "Invalid evaluated RMSD")
    geometry = rmsd is not None and 0 <= rmsd <= 2.
    joint = geometry and len(flags) == len(FLAGS) and all(flags.values())
    require(bool(score.get("geometry")) == geometry and bool(score.get("joint")) == joint,
            "Score receipt does not reproduce the physical endpoint")
    require(not status or not geometry, "Failed search marked geometrically recovered")


def check_pdbqt(worker, key, receipts, inputs, preparation, checks, strict):
    directory = worker / "pdbqt" / key
    path = directory / "preparation.json"
    if not path.is_file():
        if any(receipts[name]["attempted"] for name in ("vina", "qvina2")):
            checks["pdbqt_preparation_unavailable"] += 1
            require(not strict, f"Missing PDBQT preparation receipt: {key}")
        return None
    receipt = json.loads(path.read_text())
    require(receipt["inputs"] == {name: inputs[name] for name in ("protein.pdb", "query.sdf")},
            f"PDBQT input fingerprints differ: {key}")
    require(receipt.get("preparation", "standard") == preparation, f"PDBQT preparation protocol differs: {key}")
    if receipt["status"] != 0:
        require(all(not receipts[name]["attempted"] for name in ("vina", "qvina2")),
                f"Search attempted after failed PDBQT preparation: {key}")
        return digest(path)
    require(all(receipts[name]["attempted"] for name in ("vina", "qvina2")),
            f"Prepared PDBQT has missing search invocations: {key}")
    allowed = {"meeko", "meeko_atom_altloc"} if preparation == "posex" else {"openbabel"}
    require(receipt.get("receptor_preparation", "openbabel") in allowed, f"Wrong PDBQT receptor conversion: {key}")
    require(set(receipt["outputs"]) == {"protein.pdbqt", "query.pdbqt"}, "Incomplete PDBQT file fingerprints")
    for name, sha in receipt["outputs"].items():
        checked_artifact(directory / name, sha, "pdbqt", checks, strict)
    query = directory / "query.pdbqt"
    if query.is_file():
        mapping, positions = first_model(query)
        require(bool(mapping) and set(mapping.values()) <= positions.keys(), f"Invalid prepared atom map: {key}")
        for engine in ("vina", "qvina2"):
            output = predicted_path(worker / "runs" / key / engine, engine)
            if receipts[engine]["status"] == 0 and output.is_file():
                observed, coordinates = first_model(output)
                require(not observed or all(mapping.get(i) == j for i, j in observed.items()),
                        f"Changed PDBQT output index map: {key}/{engine}")
                require(set(mapping.values()) <= coordinates.keys(), f"Missing mapped PDBQT coordinates: {key}/{engine}")
                checks["pdbqt_map_verified"] += 1
    return digest(path)


def audit_worker(worker, full, inputs, preparation, shard_roster, bootstrap, input_root, strict):
    manifest_path = worker / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, preparation)
    assigned, roster_verified = worker_roster(worker, manifest, full, shard_roster)
    keys = {key for _, key in assigned}
    for key, files in manifest["inputs"].items():
        require(files == inputs[key], f"Worker input fingerprints differ from frozen manifest: {key}")
    if bootstrap is None and (worker / "bootstrap.json").is_file():
        bootstrap = worker / "bootstrap.json"
    if bootstrap is not None:
        validate_bootstrap(bootstrap, manifest)
    expected = {(key, engine) for key in keys for engine in METHODS}
    actual = {(path.parent.parent.name, path.parent.name) for path in (worker / "runs").glob("*/*/result.json")}
    require(actual == expected, f"Worker receipt coverage differs: {len(expected - actual)} missing, {len(actual - expected)} extra")
    hardware = manifest["hardware"]
    checks = Counter()
    results, predictions, scores, preparations = {}, {}, {}, {}
    records = []
    for index, key in assigned:
        base = worker / "runs" / key
        source = (input_root or worker) / "inputs" / key
        for name, sha in inputs[key].items():
            checked_artifact(source / name, sha, "input", checks, strict)
        receipts = {}
        for engine in METHODS:
            directory = base / engine
            path = directory / "result.json"
            result = json.loads(path.read_text())
            identity = (result["target"], result["engine"], result["configuration"])
            require(identity == (key, engine, manifest["id"]), f"Invalid receipt identity: {key}/{engine}")
            cpu = result["logical_cpu"]
            require(result.get("cpu_model", result.get("cpu")) == hardware["cpu_model"]
                    and result["host"] == hardware["host"] and str(cpu) in hardware["lanes"]
                    and result["physical_core"] == hardware["lanes"][str(cpu)], f"CPU lane differs: {key}/{engine}")
            require(result["shard"] == manifest["shard_index"] and result["timeout_seconds"] == TIMEOUT,
                    f"Shard or timeout differs: {key}/{engine}")
            status = result["status"]
            require(type(status) is int and type(result["attempted"]) is bool, f"Malformed attempt status: {key}/{engine}")
            if result["attempted"]:
                require(result["stage"] == "engine" and isinstance(result["seconds"], (float, int))
                        and math.isfinite(result["seconds"]) and result["seconds"] >= 0, f"Invalid engine timing: {key}/{engine}")
                check_command(result, engine)
            else:
                require(status != 0 and result["seconds"] is None and result["stage"] == "preparation",
                        f"Unattempted search has invalid timing or outcome: {key}/{engine}")
            if full[key]["status"] != "included":
                require(not result["attempted"], f"Engine invoked for failed frozen preparation: {key}")
            if engine in ("vina", "qvina2") and result["attempted"]:
                require(result.get("preparation", "standard") == preparation, f"Receipt PDBQT protocol differs: {key}/{engine}")
            receipt_key = f"{key}/{engine}"
            results[receipt_key] = digest(path)
            if status == 0:
                prediction = result["prediction_sha256"]
                checked_artifact(predicted_path(directory, engine), prediction, "prediction", checks, strict)
                predictions[receipt_key] = prediction
            score_path = directory / "score.json"
            score = json.loads(score_path.read_text()) if score_path.is_file() else None
            if score is not None:
                validate_score(score, status)
                scores[receipt_key] = digest(score_path)
            receipts[engine] = result
            records.append(dict(case=key, engine=engine, cpu=hardware["cpu_model"], status=status,
                                attempted=result["attempted"], seconds=result["seconds"],
                                score=score))
        require(len({receipt["logical_cpu"] for receipt in receipts.values()}) == 1,
                f"Engines ran on different CPU lanes: {key}")
        ordered = sorted(receipts, key=lambda engine: receipts[engine]["engine_order"])
        rotation = index % len(METHODS)
        require([receipts[e]["engine_order"] for e in ordered] == list(range(len(METHODS)))
                and ordered == manifest["methods"][rotation:] + manifest["methods"][:rotation],
                f"Engine rotation differs: {key}")
        prepared = check_pdbqt(worker, key, receipts, inputs[key], preparation, checks, strict)
        if prepared:
            preparations[key] = prepared
    public = dict(version=1, release_commit=RELEASE, preparation=preparation, worker_manifest_sha256=digest(manifest_path),
                  worker_configuration_sha256=manifest["id"], roster_sha256=manifest["roster_sha256"],
                  roster_verified=roster_verified, cases=sorted(keys), case_count=len(keys),
                  cpu_model=hardware["cpu_model"], architecture=hardware["architecture"], lanes=len(hardware["lanes"]),
                  methods=manifest["methods"], binary_sha256=manifest["binaries"],
                  bootstrap_sha256=manifest.get("bootstrap_sha256"), bootstrap_verified=bootstrap is not None,
                  artifact_checks=dict(checks), receipt_count=len(results), receipt_inventory_sha256=inventory_digest(results),
                  prediction_count=len(predictions), prediction_inventory_sha256=inventory_digest(predictions),
                  score_count=len(scores), score_inventory_sha256=inventory_digest(scores),
                  pdbqt_receipt_count=len(preparations), pdbqt_receipt_inventory_sha256=inventory_digest(preparations))
    return keys, records, public


def timing(records):
    groups = defaultdict(list)
    successes = Counter((record["cpu"], record["case"]) for record in records if record["status"] == 0)
    for record in records:
        groups[record["cpu"], record["engine"]].append(record)
    def time_stats(values):
        if not values:
            return dict(count=0, mean=None, median=None, p90=None, total_seconds=0.)
        ordered = sorted(values)
        position = .9 * (len(ordered) - 1)
        upper = min(math.ceil(position), len(ordered) - 1)
        lower = math.floor(position)
        return dict(count=len(values), mean=statistics.mean(values), median=statistics.median(values),
                    p90=ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower]),
                    total_seconds=sum(values))
    result = []
    for (cpu, engine), rows in sorted(groups.items()):
        attempted = [row for row in rows if row["attempted"]]
        common = [row for row in attempted if successes[cpu, row["case"]] == len(METHODS)]
        result.append(dict(cpu=cpu, engine=engine, cases=len(rows), attempted=len(attempted),
                           success=sum(row["status"] == 0 for row in rows),
                           preparation_failures=len(rows) - len(attempted),
                           engine_failures=sum(row["status"] != 0 for row in attempted),
                           timeouts=sum(row["status"] == 124 for row in attempted),
                           scored=sum(row["score"] is not None for row in rows),
                           valid_top1=sum(bool(row["score"] and row["score"].get("joint")) for row in rows),
                           evaluation_failures=sum(bool(row["status"] == 0 and row["score"] and row["score"].get("error")) for row in rows),
                           attempted_seconds=time_stats([row["seconds"] for row in attempted]),
                           common_success_seconds=time_stats([row["seconds"] for row in common])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path, help="Frozen directory with roster.csv and input-manifest.json")
    parser.add_argument("workers", nargs="+", type=Path, help="Worker output directories containing manifest.json and runs/")
    parser.add_argument("--preparation", choices=("standard", "posex"), default="standard")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs-root", type=Path, help="Optional full retained inputs/ directory parent")
    parser.add_argument("--shard-roster", type=Path, action="append", default=[], help="One retained roster per worker, in worker order")
    parser.add_argument("--bootstrap", type=Path, action="append", default=[], help="One retained bootstrap.json per worker, in worker order")
    parser.add_argument("--require-artifacts", action="store_true", help="Require retained inputs and successful raw predictions/PDBQT files")
    args = parser.parse_args()
    if ((args.shard_roster and len(args.shard_roster) != len(args.workers))
            or (args.bootstrap and len(args.bootstrap) != len(args.workers))):
        parser.error("Provide one optional roster/bootstrap path per worker")
    roster_path, manifest_path = args.cohort / "roster.csv", args.cohort / "input-manifest.json"
    rows, inputs = frozen_inputs(roster_path, manifest_path)
    full = {row["target"]: row for row in rows}
    covered, records, public = set(), [], []
    for i, worker in enumerate(args.workers):
        keys, local, shard = audit_worker(worker, full, inputs, args.preparation,
                                         args.shard_roster[i] if args.shard_roster else None,
                                         args.bootstrap[i] if args.bootstrap else None, args.inputs_root,
                                         args.require_artifacts)
        require(not keys & covered, f"Repeated cases across worker shards: {len(keys & covered)}")
        covered.update(keys)
        records.extend(local)
        shard.update(shard=f"worker-{i + 1:02d}", frozen_roster_sha256=digest(roster_path),
                     frozen_inputs_sha256=digest(manifest_path), timing=timing(local))
        public.append(shard)
    require(covered == full.keys(), f"Missing frozen cases after merging shards: {len(full.keys() - covered)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for shard in public:
        atomic_json(args.output / (shard["shard"] + ".json"), shard)
    summary = dict(version=1, audited_cases=len(covered), engines=len(METHODS), receipts=len(records),
                   frozen_roster_sha256=digest(roster_path), frozen_inputs_sha256=digest(manifest_path),
                   preparation=args.preparation, shards=[shard["shard"] for shard in public],
                   timing=timing(records))
    atomic_json(args.output / "audit-summary.json", summary)
    print("Audited", len(covered), "cases,", len(records), "engine receipts,", len(public), "worker shards")


if __name__ == "__main__":
    main()
