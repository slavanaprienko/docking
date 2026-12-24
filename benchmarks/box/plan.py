"""Register the external training pairs and separate whole target accessions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


def family(key):
    return key.strip().upper().split("-")[0]


def random_key(key):
    return int(sha256(key.encode("ascii")).hexdigest()[:8], 16)


def split(accession):
    # Reuse the held-out accessions of the external Quay/Spinnaker studies.
    return "valid" if random_key("quay-family17" + accession) % 5 == 0 else "train"


def plan(root, pairs, excluded):
    records = {}
    for path in sorted(root.iterdir()):
        if not re.fullmatch("[A-Za-z0-9]{4}_[A-Za-z0-9]+", path.name):
            raise ValueError(f"Unexpected complex name {path.name!r}")
        pdb = path.name[:4].upper()
        if pdb in excluded:
            continue
        meta = json.loads((path / "preparation.json").read_text())
        if meta["entry"].upper() != pdb:
            raise ValueError(f"Wrong training structure {path.name}")
        accession = family(meta["accession"])
        if not accession:
            raise ValueError(f"Missing protein accession for {path.name}")
        records[path.name] = accession
    examples = [(key, key) for key in records]
    for pair in sorted(set(pairs)):
        q, d = pair.split("__")
        if q == d or q[:4].upper() == d[:4].upper():
            continue
        if q[:4].upper() in excluded or d[:4].upper() in excluded:
            continue
        if records[q] != records[d]:
            raise ValueError(f"Different accessions {pair!r}")
        examples.append((q, d))
    roster = []
    for q, d in examples:
        key = q + "__" + d
        fold = split(records[q])
        coin = random_key("box-search:" + key) % 100
        # Vary the number of independent starts without changing the scoring basis.
        budget = (
            "full" if coin < 60 else "quarter" if coin < 82 else "eighth" if coin < 94 else "thirtysecond"
        )
        roster.append(dict(pair=key, family=records[q], split=fold, budget=budget, redock=q == d))
    return sorted(roster, key=lambda r: random_key("sounder:" + r["pair"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    opts = parser.parse_args()
    block = set((opts.root / "block.txt").read_text().upper().split())
    if not block or not all(re.fullmatch("[A-Z0-9]{4}", key) for key in block):
        raise ValueError("Expected an explicit list of excluded structure IDs")
    pairs = (opts.root / "pairs.txt").read_text().split()
    rows = plan(opts.root / "corpus", pairs, block)
    report = {
        "excluded": len(block),
        "families": len(set(r["family"] for r in rows)),
        "split": dict(Counter(r["split"] for r in rows)),
        "redocks": sum(r["redock"] for r in rows),
        "budget": dict(Counter(r["budget"] for r in rows)),
    }
    path = opts.root / "roster.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    report["sha256"] = sha256(path.read_bytes()).hexdigest()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
