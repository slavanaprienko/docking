"""Compare selectors on identical external poses before the physical repair stage."""

import argparse
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import monotonic

import gemmi
import numpy as np

from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import accurate, precision as P
from docking.refine._prepared import reuse_receptor
from docking.refine.context import ensemble_choice
from .generate import LIBRARY, WEIGHTS
from .learn import roster


def standard(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True).clip(0.15)


def vote(rec, ligand, graph, names, elements, poses, descriptors, *, motion=(), center=None):
    model = WEIGHTS / "refinement"
    if motion:
        from docking.refine import shearwater

        native = P.library(LIBRARY)
        x = poses.astype(float)
        local = shearwater.prepare(native, rec, ligand, graph, x, model, None, center, motion)
        base = P.Refined(np.arange(len(x)), x, x, -len(names) * descriptors[:, 0], {})
        updated = shearwater.correct(
            native, local, base, np.zeros(len(x)), support=0.0, learned=1.0, stiffness=5.0
        )
        changed, move = updated.xyz, {"rmsd": updated.diagnostics["displacement_A"]}
    else:
        changed, move = P.rigid.adjust(
            rec, ligand, names, poses.astype(float), model / "rigid", library_path=LIBRARY
        )
    rankings = []
    for n in (9, len(poses)):
        ranked = P.Refined(
            np.arange(n),
            poses[:n],
            changed[:n],
            -len(names) * descriptors[:n, 0],
            dict(atom_adjustment=descriptors[:n, 3], displacement_A=move["rmsd"][:n]),
        )
        scores = accurate.ensemble_rankings(
            model, rec, ligand, names, ranked, elements, P.library(LIBRARY), portable=True
        )
        values = np.stack([P._scaled(a - b * np.log1p(np.arange(n)), 0.2) for a, b, _ in scores])
        rankings.append((values.mean(0), ensemble_choice(scores)))
    return changed, rankings


def panel(row, root, motion=()):
    key = row["pair"]
    query, donor = key.split("__")
    receptor = root / "corpus" / donor / "receptor.cif"
    ligand = root / "ligands" / (query + ".cif")
    graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
    names = tuple(a.GetProp("ccd_name") for a in graph.GetAtoms())
    with np.load(root / "decoys/valid" / (key + ".npz")) as data:
        xyz = data["xyz"][:24]
        features = data["features"][:24].astype(float)
        with reuse_receptor():
            changed, ((nine, first), (wide, longer)) = vote(
                receptor,
                ligand,
                graph,
                names,
                data["elements"],
                xyz,
                features,
                motion=motion,
                center=data["box"][0],
            )
        adjusted_label = label_rmsd(changed, data["reference"], graph)
        return data["label"][:24], adjusted_label, nine, first, wide, longer


def baseline(root, upto, workers, out, *, prefix=None, helm=()):
    start = monotonic()
    groups, _ = roster(root, upto)
    valid = groups["valid"]
    motion = [(f, sha256(f.read_bytes()).hexdigest()) for f in helm]
    job = partial(panel, root=root, motion=motion)
    results = []
    if prefix is not None:
        with np.load(prefix) as data:
            pairs = data["pair"].tolist()
            if pairs != [r["pair"] for r in valid[: len(pairs)]]:
                raise ValueError("Expected the same external prefix in the same order")
            if data["redock"].tolist() != [r["redock"] for r in valid[: len(pairs)]] or data[
                "family"
            ].tolist() != [r["family"] for r in valid[: len(pairs)]]:
                raise ValueError("The external validation groups changed")
            names = ["y", "adjusted", "nine", "chosen", "wide", "chosen_wide"]
            results.extend(zip(*(data[name] for name in names), strict=True))
        if len(results) != len(pairs):
            raise ValueError("Missing external decisions")
        # The prefix is useful for large nested evaluations. Validate a panel
        # of independent recomputations before appending any new rows.
        for i in np.linspace(0, len(results) - 1, min(12, len(results)), dtype=int):
            if any(not np.array_equal(a, b) for a, b in zip(job(valid[i]), results[i], strict=True)):
                raise ValueError("A previous baseline changed on replay")
        print("Replayed and reused", len(results), flush=True)
    begin = len(results)
    with ProcessPoolExecutor(workers) as pool:
        for k, result in enumerate(pool.map(job, valid[begin:], chunksize=3), begin + 1):
            results.append(result)
            if k % 400 == 0 or k == len(valid):
                print("Processed", k, round(monotonic() - start, 1), flush=True)
    before, after, nine, chosen, wide, chosen_wide = (np.stack(cols) for cols in zip(*results, strict=True))
    np.savez_compressed(
        out,
        pair=[r["pair"] for r in valid],
        family=[r["family"] for r in valid],
        redock=[r["redock"] for r in valid],
        y=before,
        adjusted=after,
        nine=nine,
        chosen=chosen,
        wide=wide,
        chosen_wide=chosen_wide,
        helm=[digest for _, digest in motion],
    )


def compare(path, models, cutoff):
    with np.load(path) as d:
        base = dict(d)
    scores = {}
    for key, val in models.items():
        with np.load(val / "selection.npz") as d:
            if not np.array_equal(d["pair"], base["pair"]):
                raise ValueError("Use the same external group list")
            if "count" in d:
                idx = np.r_[0, d["count"].cumsum()[:-1]][:, None] + np.arange(24)[None]
                y, pred = d["label"][idx], d["scores"][idx]
            else:
                y, pred = d["label"], d["scores"]
            if not np.allclose(y, base["y"]):
                raise ValueError("Selector candidates differ")
            scores[key] = standard(pred)
    ids = np.arange(len(base["y"]))
    previous = base["chosen"]
    families, redock = base["family"], base["redock"]

    def summarize(chosen):
        def hits(y):
            use = y[ids, chosen] <= cutoff
            return int(use.sum()), int(use[~redock].sum()), int(use[redock].sum())

        before = base["adjusted"][ids, previous] <= cutoff
        now = base["adjusted"][ids, chosen] <= cutoff
        return dict(
            raw=hits(base["y"]),
            moved=hits(base["adjusted"]),
            gained=int((~before & now).sum()),
            lost=int((before & ~now).sum()),
        )

    selections = {
        "first": np.zeros(len(ids), dtype=int),
        "release9": previous,
        "release24": base["chosen_wide"],
    }
    for key, values in scores.items():
        selections[key + "9"] = values[:, :9].argmax(1)
        selections[key + "24"] = values.argmax(1)
    joined = np.stack(list(scores.values())).mean(0)
    for n, values in [(9, base["nine"]), (24, base["wide"])]:
        selections["new" + str(n)] = joined[:, :n].argmax(1)
        selections["all" + str(n)] = (standard(values) + joined[:, :n]).argmax(1)
    print(
        json.dumps(
            dict(
                groups=len(ids),
                families=len(set(families)),
                redock=int(redock.sum()),
                counts={name: summarize(value) for name, value in selections.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--helm", type=Path, action="append", default=[])
    p.add_argument("--model", type=Path, action="append")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--upto", type=int)
    p.add_argument("--cutoff", type=float, default=2.0)
    args = p.parse_args()
    if args.root:
        baseline(args.root, args.upto, args.workers, args.file, prefix=args.prefix, helm=args.helm)
    else:
        compare(args.file, {path.name: path for path in args.model}, args.cutoff)
