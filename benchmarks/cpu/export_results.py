"""Export scalar outcomes from archived CPU runs. Raw structures stay outside git."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
FIELDS = next(csv.reader((HERE.parent / "independent/outcomes.csv").open()))[6:]
METHODS = ("trim", "vina", "qvina2", "smina", "gnina", "ensemble")
PANELS = {
    "ast0": ("Astex", "AMD EPYC 7702P"),
    "ast1": ("Astex", "AMD EPYC 7713"),
    "ast2": ("Astex", "AMD EPYC 7713"),
    "pb": ("PoseBusters-v2", "AMD EPYC 7713"),
    "tide": ("Tide-2026", "AMD EPYC 9655P"),
    "w": ("Wierbowski", "AMD EPYC 9655P"),
    "px": ("PoseX-CD", "AMD EPYC 7763"),
}


def read_archive(path, cohort):
    records = defaultdict(dict)
    ledger = None
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name.endswith("/ledger.csv") or member.name.endswith("/subset.csv"):
                ledger = list(csv.DictReader(archive.extractfile(member).read().decode().splitlines()))
            if member.name.endswith(("/result.json", "/score.json")):
                key, method, kind = member.name.split("/")[-3:]
                records[key, method][kind] = json.load(archive.extractfile(member))
    expected = {(row["target"], method) for row in ledger if row["status"] == "included"
                for method in (("gnina", "ensemble") if cohort == "px" else METHODS)}
    assert records.keys() == expected
    return ledger, records


def export(archives, posex_scores, output):
    results = []
    input_digests = {}
    ledger_rows = []
    for cohort, (panel, cpu) in PANELS.items():
        path = archives / f"{cohort}-final.tgz"
        ledger, records = read_archive(path, cohort)
        with path.open("rb") as stream:
            input_digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        row_index = {row["target"]: row for row in ledger}
        for row in ledger:
            if row["status"] == "included":
                ledger_rows.append({"panel": panel, "batch": cohort, **row})
        for (key, method), entry in sorted(records.items()):
            result = entry["result.json"]
            assert (result["target"], result["engine"]) == (key, method)
            status = result["status"]
            if cohort == "px":
                name = "gnina-fast-cpu" if method == "gnina" else "gnina-default-cpu"
                score_path = posex_scores / name / "frozen" / key / "raw.json"
                score = json.loads(score_path.read_text()) if score_path.exists() else {}
                if status == 0 and not score:
                    raise ValueError(f"Unscored PoseX prediction: {key}/{method}")
                flags = score.get("pb_flags", {})
            else:
                score = entry["score.json"]
                flags = score.get("flags", {})
            rmsd = score.get("rmsd")
            geometry = rmsd is not None and 0 <= rmsd <= 2
            joint = geometry and len(flags) == 20 and all(flags.values())
            if status != 0:
                assert not joint
            if score and "joint" in score:
                assert joint == score["joint"], (panel, key, method)
            if flags:
                assert set(flags) == set(FIELDS)
            row = row_index[key]
            results.append(dict(
                panel=panel, batch=cohort,
                site=("occupied" if row["occupied"] == "1" else "apo") if panel == "Astex"
                else ("crystal-centered" if panel == "PoseBusters-v2" else "independent"),
                case=key, cpu=cpu, engine=method, status=status,
                seconds=result["seconds"], rmsd_angstrom=rmsd,
                within_2A=int(geometry), valid_top1=int(joint),
                evaluation_error="engine_failure" if status else ("evaluation_failure" if score.get("error") else ""),
                **{f: "" if flags.get(f) is None else int(flags[f]) for f in FIELDS},
            ))
    output.mkdir(exist_ok=True, parents=True)
    with (output / "outcomes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda row: (row["panel"], row["case"], row["engine"])))
    with (output / "cohorts.csv").open("w") as stream:
        columns = list(dict.fromkeys(key for row in ledger_rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger_rows)
    (output / "archives.json").write_text(json.dumps(input_digests, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("posex_scores", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    export(args.archives, args.posex_scores, args.output)
