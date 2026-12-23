"""Tide 2026. Select one pair per accession without consulting poses or scores."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

groups = defaultdict(list)
for row in csv.DictReader(Path(sys.argv[1]).open(), delimiter="\t"):
    year = row["release_date"][:4]
    if year in ("2025", "2026") and row["protein_chain"] == "A" and row["candidate_ccds"] == "1":
        groups[row["uniprot"]].append(row)
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("target receptor site released_a query ligand released_b".split())
for key, group in sorted(groups.items()):
    first = [x for x in group if x["release_date"].startswith("2025")]
    later = [x for x in group if x["release_date"].startswith("2026")]
    pairs = [(a, b) for a in first for b in later if a["ccd"] != b["ccd"]]
    if pairs:
        a, b = min(pairs, key=lambda p: tuple((float(x["resolution"]), float(x["r_free"]), x["pdb"]) for x in p))
        out.writerow([key, a["pdb"], a["ccd"], a["release_date"], b["pdb"], b["ccd"], b["release_date"]])
