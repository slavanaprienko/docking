"""Recompute matched first-pose geometry and input-group sensitivities on human PoseX-CD."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from benchmarks.pose_ranking.aligned import read_panel, summarize

SOURCE = "efef2eb254e1e5c06f6440b1e19aa9105ed4e07b66e9d3ed59fb5dd811685343"
REFERENCE = "guided_contacts"
AF3 = "published_alphafold3"
SURF = "published_surfdock"


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return path


def groups(stream, cases):
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != ["case", "sequence_smiles", "smiles", "accession_match"]:
        raise ValueError("Wrong grouping columns")
    labels = {}
    ligands = {}
    for row in reader:
        name = row["case"]
        if name in labels or None in row or row["accession_match"] not in {"0", "1"}:
            raise ValueError("Duplicate or malformed grouping row")
        pair, ligand = int(row["sequence_smiles"]), int(row["smiles"])
        if min(pair, ligand) < 1 or ligands.setdefault(pair, ligand) != ligand:
            raise ValueError("Inconsistent ligand groups")
        labels[name] = (pair, ligand, int(row["accession_match"]))
    if set(labels) != set(cases):
        raise ValueError("Input grouping and aligned outcomes have different cases")
    return np.array([labels[k] for k in cases], dtype=int)


def source_groups(stream, cases):
    """Only exact strings enter the equality checks. No chemical standardization."""
    data, pairs, ligands = {}, {}, {}
    for row in csv.DictReader(stream, strict=True):
        key = "cross-" + row["PDB_CCD_ID"]
        if key in data:
            raise ValueError("Duplicate source identifier")
        data[key] = row["PROTEIN_SEQUENCE"], row["LIGAND_SMILES"]
    if not set(cases) <= data.keys():
        raise ValueError("Missing benchmark inputs")
    return np.array([(pairs.setdefault(data[k], len(pairs) + 1),
                      ligands.setdefault(data[k][1], len(ligands) + 1)) for k in cases])


def mean_per_group(values, labels):
    _, indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return float(np.mean(np.bincount(indices, weights=values) / counts))


def evaluate(panel, labels):
    pair, ligand, matched = labels.T
    base = summarize(panel, REFERENCE)
    results = {}
    for j, name in enumerate(panel.arms):
        if name != REFERENCE and not name.startswith("published_"):
            continue
        if name.endswith("_relaxation"):
            continue
        y = panel.outcomes[:, j, 0]
        stats = base["arms"][name]["geometry"]
        result = dict(hits=stats["successes"], cases_pct=stats["case_weighted_pct"],
                      groups_pct=stats["reference_group_weighted_pct"],
                      sequence_smiles_pct=100 * mean_per_group(y, pair),
                      smiles_pct=100 * mean_per_group(y, ligand))
        if name != REFERENCE:
            result["vs_guided"] = base["paired"][REFERENCE][name]["geometry"]
        results[name] = result
    index = {name: i for i, name in enumerate(panel.arms)}
    by_input = defaultdict(set)
    for p, hit in zip(pair, panel.outcomes[:, index[AF3], 0], strict=True):
        by_input[int(p)].add(int(hit))

    def subset(mask):
        selected = np.array(panel.groups)[mask]
        return dict(cases=int(mask.sum()), groups=len(set(selected)),
                    smiles=len(set(ligand[mask])), largest_two=sum(n for _, n in Counter(selected).most_common(2)),
                    surf_hits=int(panel.outcomes[mask, index[SURF], 0].sum()))

    return dict(cases=len(panel.cases), groups=len(set(panel.groups)), clusters=len(set(panel.clusters)),
                distinct_sequence_smiles=len(set(pair)), distinct_smiles=len(set(ligand)),
                af3_mixed_outcome_inputs=sum(len(hits) > 1 for hits in by_input.values()),
                any_training_accession_match=subset(matched == 1),
                no_observed_training_accession_match=subset(matched == 0),
                methods=results, bootstrap=dict(draws=base["draws"], seed=base["seed"]))


def run(benchmark=None):
    src = json.loads(checked(HERE / "source.json", SOURCE).read_bytes())["inputs_sha256"]
    table = checked(HERE.parent / "external07/aligned.csv.gz", src["base"])
    with gzip.open(table, "rt", newline="", encoding="utf-8") as stream:
        panel = read_panel(stream, "cross")
    with checked(HERE / "groups.csv", src["groups"]).open(newline="", encoding="utf-8") as stream:
        labels = groups(stream, panel.cases)
    if benchmark is not None:
        with checked(benchmark, src["benchmark"]).open(newline="", encoding="utf-8-sig") as stream:
            expected = source_groups(stream, panel.cases)
        if not np.array_equal(expected, labels[:, :2]):
            raise ValueError("Grouping disagrees with source sequence and SMILES")
    return evaluate(panel, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, help="Optional original PoseX cross-docking benchmark CSV")
    args = parser.parse_args()
    print(json.dumps(run(args.benchmark), indent=2, allow_nan=False, sort_keys=True))
