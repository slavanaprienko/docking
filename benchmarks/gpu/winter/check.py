"""Validate the recent human structure panel without reading any predictions."""

from collections import Counter
import csv
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).parent


def validate(rows):
    by_id = {r["case"]: r for r in rows}
    if len(rows) != 178 or len(rows) != len(by_id):
        raise ValueError("Unexpected inventory")
    graphs = set()
    digests = {}
    for key, r in by_id.items():
        pdb, ccd = key.split("_")
        if not "2026-09-02" < r["released"] <= "2026-12-16":
            raise ValueError("Out-of-window structure")
        for token, field in [(pdb, "structure_sha256"), (ccd, "ccd_sha256")]:
            sha = r[field]
            if (
                not re.fullmatch("[a-f0-9]{64}", sha)
                or digests.setdefault((field, token), sha) != sha
            ):
                raise ValueError("Inconsistent source file")
        if r["status"] not in ("query", "repeat"):
            if any(
                r[k]
                for k in (
                    "graph",
                    "unseen_accession",
                    "asym",
                    "donor",
                    "stable_ca",
                    "fit_rmsd",
                )
            ):
                raise ValueError("Unexpected data for excluded case")
            continue
        if (
            not re.fullmatch("[a-f0-9]{64}", r["graph"])
            or not r["asym"]
            or r["unseen_accession"] not in ("0", "1")
        ):
            raise ValueError("Missing ligand identity")
        pair = (r["accession"], r["graph"])
        if r["status"] == "query":
            if pair in graphs:
                raise ValueError("Repeated accession and graph")
            graphs.add(pair)
        if r["donor"]:
            s = by_id[r["donor"]]
            if (
                r["status"] != "query"
                or s["status"] not in ("query", "repeat")
                or s["accession"] != r["accession"]
                or s["graph"] == r["graph"]
                or s["case"][:4] == pdb
                or int(r["stable_ca"]) < 8
                or not 0 <= float(r["fit_rmsd"]) <= 1.5
            ):
                raise ValueError("Ineligible donor")
        elif r["stable_ca"] or r["fit_rmsd"]:
            raise ValueError("Alignment without donor")
    if len(digests) != 281:
        raise ValueError("Missing file identity")
    for r in rows:
        if r["status"] == "repeat" and (r["accession"], r["graph"]) not in graphs:
            raise ValueError("Unrepresented repeat")
    return by_id


def clusters(rows):
    """Keep rows sharing an accession or ligand graph in the same bootstrap group."""
    labels = {r["accession"]: r["accession"] for r in rows}
    seen = {}
    for r in rows:
        a = labels[r["accession"]]
        b = labels[seen.setdefault(r["graph"], r["accession"])]
        if a != b:
            labels = {k: min(a, b) if v in (a, b) else v for k, v in labels.items()}
    return [labels[r["accession"]] for r in rows]


def main():
    path = HERE / "roster.csv"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != (HERE / "roster.sha256").read_text().split()[0]
    ):
        raise ValueError("Roster changed")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    print(Counter(r["status"] for r in rows))
    for name, column in [("redock", "graph"), ("cross", "donor")]:
        sub = [r for r in rows if r["status"] == "query" and r[column]]
        targets = Counter(r["accession"] for r in sub)
        print(
            name,
            len(sub),
            "targets",
            len(targets),
            "clusters",
            len(set(clusters(sub))),
            "unseen GPU",
            sum(r["unseen_gpu"] == "1" for r in sub),
            "unseen inventory",
            sum(r["unseen_accession"] == "1" for r in sub),
            "largest",
            max(targets.values()),
        )


if __name__ == "__main__":
    main()
