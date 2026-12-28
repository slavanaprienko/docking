"""Gnomon. Decompose errors in previously saved first poses on TRAINING ONLY.

This evaluator deliberately reads labels. Nothing here is imported by a prediction,
candidate filter or fitting script. The rigid alignments are diagnostics, never
submissions. It runs without validation, release, or external benchmark assets.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolAlign

from docking.tributary import chemistry
from docking.keystone import sites, skin
from research.tributary.kit import Training, load, sha, digest, write

BUCKETS = ("hit", "invalid", "shift", "turn", "shape", "unscored")
METRICS = (
    "shift_A",
    "centered_A",
    "aligned_A",
    "closer_to_center_A",
    "buried_A2",
    "polar_A2",
    "directional",
    "unhappy",
    "repulsion",
)
FLAGS = (
    "centered_at_2",
    "aligned_at_2",
    "aligned_at_1",
    "centroid_within_2",
    "surface_up",
    "direction_down",
    "both",
    "both_up",
    "closer",
    "closer_by_1",
    "excess_burial",
    "satisfaction_worse",
    "packing_easier",
    "mapping_gap",
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def classify(hit, rmsd, shift, aligned):
    if rmsd is None:
        check(not hit, "A success needs a measured distance")
        return "unscored"
    check(
        np.isfinite([rmsd, shift, aligned]).all()
        and 0 <= shift <= rmsd + 0.002
        and aligned >= 0,
        "Invalid decomposition",
    )
    if hit:
        check(rmsd <= 2.0, "Invalid success")
        return "hit"
    if rmsd <= 2:
        return "invalid"
    if rmsd**2 - shift**2 <= 4:
        return "shift"
    return "turn" if aligned <= 2 else "shape"


def rigid(molecule, xyz, truth):
    """Allow translations and proper rotations. Retain the internal heavy-atom geometry."""
    a = Chem.Mol(molecule)
    b = Chem.Mol(molecule)
    for mol, points in ((a, xyz), (b, truth)):
        conformer = mol.GetConformer()
        for i, point in enumerate(points):
            conformer.SetAtomPosition(i, tuple(map(float, point)))
    value, _, _ = rdMolAlign.GetBestAlignmentTransform(
        a,
        b,
        maxMatches=1000000,
        symmetrizeConjugatedTerminalGroups=True,
        reflect=False,
        numThreads=1,
    )
    return float(value)


def traits(s, poses):
    """Compare exactly the same protein and ligand graph at two sets of coordinates."""
    data = {}
    for measure in (skin.measure, sites.measure):
        labels, table = measure(s, poses)
        data.update(zip(labels, (table[0] - table[1]).astype(float), strict=True))
    return (
        data["skin.patch.buried"],
        data["skin.patch.buried_polar"],
        data["polar.directed"],
        data["polar.ligand_unhappy"] + data["polar.protein_unhappy"],
        data["polar.repulsion"],
    )


@lru_cache(maxsize=1)
def opened(kit):
    return Training(kit)


def evaluate(job):
    kit, root, row, hit, prior, rmsd = job
    t = opened(kit)
    case = row["id"]
    ref = t.targets.example(t.data, case)
    system = chemistry.prepare(*t.inputs(case))
    file = root / "truss" / (case + ".npz")
    check(
        file.is_file() and not file.is_symlink() and sha(file) == row["sha256"],
        "Changed coordinates",
    )
    truth = np.array(ref.coordinates)
    with np.load(file, allow_pickle=False) as buf:
        check(buf["xyz"].shape == (1, len(truth), 3), "Expected exactly one saved pose")
        xyz = np.asarray(buf["xyz"][0], float).round(4)
    check(len(truth) == len(system.ligand), "Different atom count")
    shift = float(np.linalg.norm(xyz.mean(0) - truth.mean(0)))
    aligned = rigid(system.mol, xyz, truth)
    bucket = classify(hit, rmsd, shift, aligned)
    if bucket == "unscored":
        return ref.task, ref.group, prior, bucket, [], [], []
    centered = float(np.sqrt(max(0, rmsd**2 - shift**2)))
    box = system.box[0]
    actual = np.linalg.norm(truth.mean(0) - box)
    closer = actual - np.linalg.norm(xyz.mean(0) - box)
    buried, polar, direction, unhappy, repulsion = traits(
        system, np.stack((xyz, truth))
    )
    metrics = [
        shift,
        centered,
        aligned,
        closer,
        buried,
        polar,
        direction,
        unhappy,
        repulsion,
    ]
    check(
        len(metrics) == len(METRICS) and np.isfinite(metrics).all(),
        "Missing measurements",
    )
    flags = [
        centered <= 2,
        aligned <= 2,
        aligned <= 1,
        shift <= 2,
        buried > 0,
        direction < 0,
        buried > 0 and direction < 0,
        buried > 0 and direction > 0,
        closer > 0,
        closer >= 1,
        buried >= 20,
        unhappy > 0,
        repulsion < 0,
        aligned > centered + 0.01,
    ]
    rings = system.mol.GetRingInfo().AtomRings()
    charge = sum(a.GetFormalCharge() for a in system.mol.GetAtoms())
    contacts = (
        np.linalg.norm(truth[:, None] - system.protein[None, :, :3], axis=2) < 4.5
    )
    fractions = float(np.mean(~contacts.any(axis=1)))
    stratum = {
        "small": len(truth) <= 17,
        "big": len(truth) > 45,
        "positive": charge > 0,
        "negative": charge < 0,
        "neutral": charge == 0,
        "ring": any(len(r) >= 8 for r in rings),
        "flexible": len(system.hinges) >= 9,
        "central": actual <= 1,
        "displaced": actual > 3,
        "exposed": 0.2 < fractions <= 0.4,
        "low_exposure": fractions <= 0.05,
    }
    return (
        ref.task,
        ref.group,
        prior,
        bucket,
        [float(x) for x in metrics],
        [int(x) for x in flags],
        [k for k, b in stratum.items() if b],
    )


def matched(t, root):
    # Authenticate all four pre-existing ledgers before opening the coordinates.
    frozen = load(root / "decision.json")
    source = load(root / "truss/manifest.json")
    selected = load(root / "truss-pb/manifest.json")
    baseline = load(root / "paired-pb/manifest.json")
    scores = load(root / "truss-pb/scores.json")
    jade = load(root / "paired-pb/scores.json")
    jobs = [json.loads(x) for x in (root / "truss/jobs.jsonl").read_text().splitlines()]
    check(
        frozen["train"]
        == source["data"]
        == selected["data"]
        == baseline["data"]
        == t.provenance()
        and frozen["control"] == digest(baseline)
        and frozen["scores"]["truss"]["poses"] == digest(source) == selected["input"]
        and frozen["scores"]["truss"]["score"] == digest(selected)
        and source["jobs_sha256"] == digest(jobs)
        and selected["scores"] == digest(scores)
        and baseline["scores"] == digest(jade),
        "Incorrect archived training prediction",
    )
    folds = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
    batch = []
    for i, r, new, old in zip(t.ids, jobs, scores, jade, strict=True):
        check(
            r["id"] == new["id"] == old["id"] == i and r["fold"] == folds[i],
            "Check cases differ",
        )
        ev = new["evaluations"]["truss"]
        batch.append(
            (t.path, root, r, ev["hit"], old["evaluations"]["wick"]["hit"], ev["rmsd"])
        )
    return batch


def report(rows):
    by_task = defaultdict(lambda: defaultdict(list))
    for task, group, prior, bucket, x, flags, sets in rows:
        check(bucket in BUCKETS and bool(group), "Unknown outcome")
        names = ["all", *sets]
        if bucket == "hit":
            names.append("kept" if prior else "gains")
        else:
            names.extend(("miss", "losses" if prior else "shared_miss"))
            names.extend(k + "_miss" for k in sets)
        for k in names:
            by_task[task][k].append((group, bucket, x, flags))
    output = {}
    for task, splits in by_task.items():
        result = {}
        for name, items in splits.items():
            group_rows = defaultdict(list)
            for g, k, x, flags in items:
                group_rows[g].append((k, x, flags))
            counts = []
            for g, part in sorted(group_rows.items()):
                c = Counter(a[0] for a in part)
                good = [f for k, _, f in part if k != "unscored"]
                sums = [sum(x[j] for x in good) for j in range(len(FLAGS))]
                counts.append([len(part), *[c[k] for k in BUCKETS], *sums])
            median = {}
            measured = [x for _, k, x, _ in items if k != "unscored"]
            if measured:
                median = dict(
                    zip(METRICS, np.median(measured, axis=0).tolist(), strict=True)
                )
            result[name] = dict(
                groups=len(counts),
                medians=median,
                totals=dict(
                    zip(
                        ("n", *BUCKETS, *FLAGS),
                        np.sum(counts, axis=0).tolist(),
                        strict=True,
                    )
                ),
                counts=counts,
            )
        output[task] = result
    return output


def run(kit, root, out, workers):
    with Training(kit) as t:
        t.data.verify()
        jobs = matched(t, root)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(evaluate, jobs, chunksize=10))
        data = report(results)
        for task, n, h in (("cross", 3521, 2134), ("redock", 948, 706)):
            total = data[task]["all"]["totals"]
            check(total["n"] == n and total["hit"] == h, "Missing archived cases")
            print(task, {k: total[k] for k in ("n", *BUCKETS)}, flush=True)
        write(
            out,
            dict(
                purpose="training_post_prediction_only",
                source=sha(__file__),
                decision=digest(load(root / "decision.json")),
                rdkit=rdBase.rdkitVersion,
                training=t.provenance(),
                columns=["n", *BUCKETS, *FLAGS],
                tasks=data,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("kit", "root", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
