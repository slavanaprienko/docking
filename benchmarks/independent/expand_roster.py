"""Register additional PoseX-CD candidates using metadata only."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

from benchmarks.tide.expansion_exclusions import benchmarks, training, union, write_groups


HUMAN_SCOPE_REASONS = ("nonhuman or unverified local gene-source taxonomy",
                       "SIFTS source taxonomy conflicts with exclusive human assignment",
                       "cross pair lacks shared verified human UniProt accession")


def priority(value):
    return hashlib.sha256(f"posex-expansion/17/{value}".encode()).digest()


def classify(row, entries):
    """Retain original exclusions, allowing nonhuman taxonomy only when verified."""
    a, b = (entries[row[field]]["proteins"] for field in ("receptor_entry", "reference_entry"))
    local = [{tax for p in proteins for tax in p["local_taxids"]} for proteins in (a, b)]
    sifts = [{tax for p in proteins for tax in p["sifts_taxids"]} for proteins in (a, b)]
    accessions = [{u for p in proteins for u in p["uniprot"]} for proteins in (a, b)]
    if len(local[0]) != 1 or local[0] != local[1] or local != sifts:
        return "unverified_taxonomy", None, []
    if not accessions[0] & accessions[1]:
        return "no_shared_accession", None, []
    if row["missing_members"]:
        return "missing_archive_members", None, []
    taxonomy = next(iter(local[0]))
    if taxonomy == "9606":
        if row["status"] != "eligible":
            return "original_human_exclusion", taxonomy, sorted(accessions[0] & accessions[1])
    elif any(not any(reason.endswith(allowed) for allowed in HUMAN_SCOPE_REASONS) for reason in row["reasons"]):
        return "original_nonhuman_exclusion", taxonomy, sorted(accessions[0] & accessions[1])
    # The original registration rejects mutations, covalent ligand connections and incomplete sequences.
    return "human" if taxonomy == "9606" else "nonhuman", taxonomy, sorted(accessions[0] & accessions[1])


def diversified(rows):
    """Interleave groups in fixed hash order to avoid selecting only the largest groups."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    queues = [deque(sorted(groups[group], key=lambda row: priority(row["key"]))) for group in sorted(groups, key=priority)]
    while queues:
        next_round = []
        for queue in queues:
            yield queue.popleft()
            if queue:
                next_round.append(queue)
        queues = next_round


def select(registration, old_keys, train, current, count):
    candidates = {"human": [], "nonhuman": []}
    ledger = []
    for row in registration["roster"]:
        if row["panel"] != "cross":
            continue
        endpoints = {row["receptor_entry"], row["reference_entry"]}
        decision = dict(key=row["key"], receptor=row["receptor_entry"], reference=row["reference_entry"],
                        group=row["group"], original_reasons=row["reasons"])
        if row["key"] in old_keys:
            status = "existing_case"
        elif endpoints & train:
            status = "training_endpoint"
        elif endpoints & current:
            status = "benchmark_endpoint"
        else:
            status, taxonomy, accessions = classify(row, registration["entries"])
            if status in candidates:
                candidates[status].append(dict(key=row["key"], group=row["group"], cohort=status,
                                               taxonomy=taxonomy, accessions=accessions,
                                               receptor_entry=row["receptor_entry"], reference_entry=row["reference_entry"],
                                               ligand=row["ligand"], members=row["members"]))
        decision["status"] = status
        ledger.append(decision)
    ordered = [row for cohort in ("human", "nonhuman") for row in diversified(candidates[cohort])]
    selected = {row["key"] for row in ordered[:count]}
    for row in ledger:
        if row["status"] in candidates:
            row["selection"] = "primary_candidate" if row["key"] in selected else "reserve_candidate"
    return ordered, ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--current-roster", type=Path, required=True)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--additional-training", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=463)
    args = parser.parse_args(argv)
    if args.count < 1 or args.output.exists():
        parser.error("Choose a positive candidate count and a new output directory")
    registration = json.loads(args.registration.read_text())
    old_keys = set(json.loads(args.current_roster.read_text()))
    repo = Path(__file__).resolve().parents[2]
    train = training(repo, args.corpus, args.additional_training)
    current = benchmarks(repo, args.frontier, registration, old_keys)
    rows, ledger = select(registration, old_keys, union(train), union(current), args.count)
    args.output.mkdir(parents=True)
    write_groups(args.output / "training-endpoints.json", train)
    write_groups(args.output / "benchmark-endpoints.json", current)
    for name, data in (("candidates.json", rows), ("primary-candidates.json", rows[:args.count]), ("ledger.json", ledger)):
        (args.output / name).write_text(json.dumps(data, indent=2) + "\n")
    receipt = dict(registration_sha256=hashlib.sha256(args.registration.read_bytes()).hexdigest(),
                   current_roster_sha256=hashlib.sha256(args.current_roster.read_bytes()).hexdigest(),
                   training_ids=len(union(train)), benchmark_ids=len(union(current)),
                   eligible=Counter(row["cohort"] for row in rows),
                   primary=Counter(row["cohort"] for row in rows[:args.count]),
                   exclusions=Counter(row["status"] for row in ledger))
    (args.output / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
