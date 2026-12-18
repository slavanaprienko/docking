#!/usr/bin/env python3
"""Replay partial docking acquisition on a frozen small-molecule library.

The simulate step uses the canonical structure and queries only requested raw
energies. The evaluate step opens the saved decisions before accessing labels
and the exhaustive score vector. Run with -h for a description of each mode.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter
from typing import Callable

import numpy as np
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "build-litpcba-pilot"
WORK = ROOT / "build-active-screen"
BUDGETS = (5, 10, 20, 40)
SEEDS = tuple(range(10))
BIT_COUNT = 512
N_TREES = 48
TRAIN_CAP = 8192
PREDICT_BLOCK = 4096
PICK_BLOCK = 2048
CLI_BLOCK = 256
STRATEGIES = ("random", "one_shot", "iterative")
Query = Callable[[np.ndarray], np.ndarray]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: object) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def ordered_inputs(manifest_path: Path, oracle_path: Path):
    manifest = json.loads(manifest_path.read_text())
    report = json.loads(oracle_path.read_text())
    if report["manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Score report belongs to a different worklist")
    # Keep only two fields. Native labels or run order never break ties.
    inputs = [(r["id"], r["smiles"]) for r in manifest["compounds"]]
    inputs.sort(key=lambda pair: hashlib.sha256(pair[1].encode()).digest())
    ids = [i for i, _ in inputs]
    smiles = [s for _, s in inputs]
    by_id = {r["id"]: r for r in report["compounds"]}
    if not (len(set(ids)) == len(ids) == len(set(smiles)) == len(report["compounds"])):
        raise ValueError("The worklist must contain unique IDs and canonical SMILES")
    if set(by_id) != set(ids) or any(by_id[i]["smiles"] != s for i, s in inputs):
        raise ValueError("Compound identities in the two inputs do not match")
    if len(ids) < 80:
        raise ValueError("The registered 2.5% seed requires at least 80 compounds")
    return ids, smiles, [by_id[i] for i in ids]


def energy(record):
    value = record["score"]
    if (
        record["status"] == "docked"
        and value is not None
        and math.isfinite(float(value))
    ):
        return float(value)
    if record["status"] in ("docking_failed", "conversion_failed") and value is None:
        return math.inf
    raise ValueError(f"Inconsistent status or invalid score for {record['id']}")


def oracle(rows) -> Query:
    """An acquisition run gets only this closure. Each attempt costs one query."""
    seen = np.zeros(len(rows), dtype=bool)

    def reveal(indices):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
            raise ValueError("Each query needs a nonempty integer vector")
        if (indices < 0).any() or (indices >= len(rows)).any():
            raise IndexError("Invalid query index")
        if seen[indices].any() or len(indices) != len(np.unique(indices)):
            raise ValueError("Repeated query within a strategy and seed")
        seen[indices] = True
        return np.fromiter((energy(rows[i]) for i in indices), dtype=np.float64)

    return reveal


@dataclass
class Features:
    bits: np.ndarray
    counts: np.ndarray

    def matrix(self, indices):
        binary = np.unpackbits(self.bits[indices], axis=1, bitorder="little")
        return np.concatenate([binary, self.counts[indices]], axis=1, dtype=np.float32)


def featurize(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BIT_COUNT)
    bits = np.empty((len(smiles), BIT_COUNT // 8), dtype=np.uint8)
    counts = np.empty((len(smiles), 6), dtype=np.float32)
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            raise ValueError(f"Unparseable structure at index {i}")
        fingerprint = generator.GetFingerprint(mol)
        bits[i] = np.frombuffer(
            DataStructs.BitVectToBinaryText(fingerprint), dtype=np.uint8
        )
        counts[i] = [
            mol.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcNumHeteroatoms(mol),
            sum(a.GetIsAromatic() for a in mol.GetAtoms()),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            abs(Chem.GetFormalCharge(mol)),
        ]
    return Features(bits, counts)


def diverse(bits, order, count):
    """Block-local Tanimoto MaxMin with a preferred first point per block."""
    if not 0 <= count <= len(order):
        raise ValueError("Invalid diversity allocation")
    selected = []
    for start in range(0, len(order), PICK_BLOCK):
        block = order[start : start + PICK_BLOCK]
        end = start + len(block)
        wanted = (end * count + len(order) - 1) // len(order) - len(selected)
        if wanted == 0:
            continue
        if wanted == 1:
            selected.append(block[0])
            continue
        fps = [DataStructs.CreateFromBinaryText(bits[i].tobytes()) for i in block]
        local = MaxMinPicker().LazyBitVectorPick(
            fps, len(block), wanted, firstPicks=[0], seed=0
        )
        selected.extend(block[list(local)])
    if len(selected) != count:
        raise RuntimeError("MaxMin did not return its allocation")
    return np.asarray(selected, dtype=np.int64)


def surrogate(features, observed, remaining, random_state, timers):
    start = perf_counter()
    # NaN means unqueried, +inf means a failed attempt. Neither is training data.
    known = np.flatnonzero(np.isfinite(observed))
    if len(known) > TRAIN_CAP:
        known = np.random.default_rng(random_state).choice(
            known, TRAIN_CAP, replace=False
        )
    if len(known) < 2:
        timers["fit"] += perf_counter() - start
        return np.full(len(remaining), np.inf), np.zeros(len(remaining))
    forest = ExtraTreesRegressor(
        n_estimators=N_TREES,
        max_features=0.4,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=1,
    )
    forest.fit(features.matrix(known), observed[known])
    timers["fit"] += perf_counter() - start
    start = perf_counter()
    mean = np.empty(len(remaining))
    std = np.empty(len(remaining))
    for i in range(0, len(remaining), PREDICT_BLOCK):
        block = slice(i, i + PREDICT_BLOCK)
        x = features.matrix(remaining[block])
        predictions = np.stack(
            [tree.predict(x, check_input=False) for tree in forest.estimators_]
        )
        mean[block] = predictions.mean(axis=0)
        std[block] = predictions.std(axis=0)
    timers["predict"] += perf_counter() - start
    return mean, std


def acquire(features, remaining, mean, std, number, iterative):
    # remaining is in seeded random order. Stable sorts preserve it on ties.
    cheap = np.argsort(mean, kind="stable")
    if not iterative:
        return remaining[cheap[:number]]
    explore = math.floor(number * 0.15 + 0.5)
    exploit = number - 2 * explore
    first = cheap[:exploit]
    used = np.zeros(len(remaining), dtype=bool)
    used[first] = True
    uncertainty = np.argsort(-std, kind="stable")
    second = uncertainty[~used[uncertainty]][:explore]
    used[second] = True
    shortlist = remaining[cheap[~used[cheap]][: 10 * explore]]
    third = diverse(features.bits, shortlist, explore)
    return np.concatenate([remaining[first], remaining[second], third])


def replay(features, reveal: Query, method, seed, budgets):
    """Yield a snapshot at each cumulative query boundary. No evaluation data."""
    if method not in STRATEGIES or (method == "one_shot" and len(budgets) != 1):
        raise ValueError("One-shot fits must be independent across budgets")
    n = len(features.bits)
    timers = dict(fit=0.0, predict=0.0, selection=0.0, lookup=0.0)
    start = perf_counter()
    order = np.random.default_rng(seed).permutation(n)
    observed = np.full(n, np.nan)
    rank_energy = np.full(n, np.inf)
    queried = []
    batches = []
    if method == "iterative":
        initial = diverse(features.bits, order, math.ceil(n * 0.025))
    elif method == "one_shot":
        initial = order[: math.ceil(budgets[0] / 2)]
    else:
        initial = None
    timers["selection"] += perf_counter() - start

    def request(indices):
        t = perf_counter()
        observed[indices] = reveal(indices)
        timers["lookup"] += perf_counter() - t
        queried.extend(indices)
        batches.append(len(indices))

    if initial is not None:
        request(initial)
    for b in budgets:
        needed = b - len(queried)
        if needed <= 0 or b > n:
            raise ValueError("Expected increasing feasible budgets")
        if method == "random":
            chosen = order[len(queried) : b]
        else:
            t = perf_counter()
            remaining = order[np.isnan(observed[order])]
            timers["selection"] += perf_counter() - t
            mean, std = surrogate(features, observed, remaining, seed, timers)
            t = perf_counter()
            chosen = acquire(
                features, remaining, mean, std, needed, method == "iterative"
            )
            rank_energy[remaining] = mean
            timers["selection"] += perf_counter() - t
        request(chosen)
        if len(queried) != b or len(set(queried)) != b:
            raise RuntimeError("Incorrect acquisition budget")
        indices = np.asarray(queried, dtype=np.int32)
        rank_energy[indices] = observed[indices]
        yield dict(
            indices=indices,
            observed=observed[indices],
            rank_energy=rank_energy.copy(),
            batches=list(batches),
            seconds=dict(timers),
        )


def simulate(manifest, source, out, seeds=SEEDS):
    ids, smiles, rows = ordered_inputs(manifest, source)
    n = len(ids)
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    features = featurize(smiles)
    elapsed = perf_counter() - start
    budgets = [math.ceil(n * p / 100) for p in BUDGETS]
    log = {
        "manifest_sha256": sha256(manifest),
        "oracle_sha256": sha256(source),
        "script_sha256": sha256(Path(__file__)),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rdkit": rdkit.__version__,
        "sklearn": sklearn.__version__,
        "ids": ids,
        "features_seconds": elapsed,
        "feature_bytes": features.bits.nbytes + features.counts.nbytes,
        "settings": {
            "budget_pct": BUDGETS,
            "seeds": seeds,
            "train_cap": TRAIN_CAP,
            "fingerprint_bits": BIT_COUNT,
            "trees": N_TREES,
            "threads": 1,
            "maxmin_block": PICK_BLOCK,
            "prediction_block": PREDICT_BLOCK,
        },
        "runs": [],
    }
    for seed in seeds:
        for method in STRATEGIES:
            schedules = [[b] for b in budgets] if method == "one_shot" else [budgets]
            for schedule in schedules:
                for b, snapshot in zip(
                    schedule,
                    replay(features, oracle(rows), method, seed, schedule),
                    strict=True,
                ):
                    path = out / f"{method}-{seed:02d}-{b}.npz"
                    np.savez_compressed(
                        path,
                        **{
                            key: snapshot[key]
                            for key in ("indices", "observed", "rank_energy")
                        },
                    )
                    log["runs"].append(
                        dict(
                            strategy=method,
                            seed=seed,
                            budget=b,
                            budget_pct=BUDGETS[budgets.index(b)],
                            batches=snapshot["batches"],
                            seconds=snapshot["seconds"],
                            file=path.name,
                            sha256=sha256(path),
                        )
                    )
    save(out / "decisions.json", log)
    (out / "decisions.sha256").write_text(
        f"{sha256(out/'decisions.json')}  decisions.json\n"
    )
    return log


def boundary_credit(values, k):
    """Fractional membership in the k smallest values, with ties split evenly."""
    if not 0 < k <= len(values):
        raise ValueError("Invalid top-k cutoff")
    cutoff = np.partition(values, k - 1)[k - 1]
    above = values < cutoff
    tied = values == cutoff
    return above.astype(float) + tied * ((k - int(above.sum())) / int(tied.sum()))


def activity_metrics(raw, labels):
    # Convert arbitrary finite scores and the shared +inf tail to dense ranks.
    rank = -np.unique(raw, return_inverse=True)[1]
    auc = float(roc_auc_score(labels, rank))
    ap = float(average_precision_score(labels, rank))
    output = {"roc_auc": auc, "ap": ap}
    for p in (1, 5):
        k = math.ceil(p * len(labels) / 100)
        hits = boundary_credit(raw, k) @ labels
        output[f"ef{p}"] = float((hits / k) / labels.mean())
    return output


def cost_model(timing, rows):
    """Scale measured work, paying a full mean grid cost at each CLI barrier."""
    convert = float(timing["conversion_wall_seconds"])
    dock = float(timing["docking_wall_seconds"])
    grid = float(timing["fixed_dock_grid_seconds"])
    blocks = int(timing["docking_cli_blocks"])
    if min(convert, dock, blocks) <= 0 or not 0 <= grid <= dock:
        raise ValueError("Invalid pilot wall times")
    conversion = np.array(
        [r.get("conversion_seconds") or 0.0 for r in rows], dtype=float
    )
    search = np.array([r.get("search_seconds") or 0.0 for r in rows], dtype=float)
    prepared = np.array([r["status"] != "conversion_failed" for r in rows])

    def fraction(work, indices):
        if work.sum() <= 0:
            return len(indices) / len(rows)
        return float(work[indices].sum() / work.sum())

    def estimate(indices, batches, overhead):
        grid_starts = 0
        start = 0
        for count in batches:
            grid_starts += math.ceil(
                int(prepared[indices[start : start + count]].sum()) / CLI_BLOCK
            )
            start += count
        c = convert * fraction(conversion, indices)
        d = grid * grid_starts / blocks + (dock - grid) * fraction(search, indices)
        full = c + d + overhead
        return {
            "grid_starts": grid_starts,
            "conversion_est_s": c,
            "dock_est_s": d,
            "total_est_s": full,
            "total_speedup_est": (convert + dock) / full,
            "preconverted_est_s": d + overhead,
            "preconverted_speedup_est": dock / (d + overhead),
        }

    return estimate


def aggregate(rows):
    output = {}
    for p in BUDGETS:
        group = output[str(p)] = {}
        for method in STRATEGIES:
            selected = [
                r["metrics"]
                for r in rows
                if r["strategy"] == method and r["budget_pct"] == p
            ]
            group[method] = {
                k: {
                    "mean": float(np.mean([r[k] for r in selected])),
                    "sd": (
                        float(np.std([r[k] for r in selected], ddof=1))
                        if len(selected) > 1
                        else 0.0
                    ),
                }
                for k in selected[0]
            }
    return output


def verify_log(manifest, source, out):
    path = out / "decisions.json"
    if sha256(path) != (out / "decisions.sha256").read_text().split()[0]:
        raise ValueError("Decision log was modified")
    log = json.loads(path.read_text())
    if log["manifest_sha256"] != sha256(manifest) or log["oracle_sha256"] != sha256(
        source
    ):
        raise ValueError("Evaluation inputs changed after replay")
    expected = {
        (method, seed, p)
        for method in STRATEGIES
        for seed in log["settings"]["seeds"]
        for p in BUDGETS
    }
    actual = {(r["strategy"], r["seed"], r["budget_pct"]) for r in log["runs"]}
    if expected != actual or len(expected) != len(log["runs"]):
        raise ValueError("Missing or duplicate replay")
    for item in log["runs"]:
        if sha256(out / item["file"]) != item["sha256"]:
            raise ValueError(f"Changed trace {item['file']}")
    return log


def evaluate(manifest, source, out):
    log = verify_log(manifest, source, out)
    ids, _, rows = ordered_inputs(manifest, source)
    if ids != log["ids"]:
        raise ValueError("Candidate order changed")
    # Label access and exhaustive energy extraction first occur here.
    manifest_rows = {
        row["id"]: row for row in json.loads(manifest.read_text())["compounds"]
    }
    labels = np.asarray([manifest_rows[i]["active"] for i in ids], dtype=np.int8)
    if set(labels) != {0, 1} or any(
        int(row["active"]) != label for row, label in zip(rows, labels)
    ):
        raise ValueError("Invalid or conflicting activity labels")
    heavy = np.asarray([manifest_rows[i]["heavy_atoms"] for i in ids], dtype=float)
    raw = np.array([energy(r) for r in rows])
    n = len(ids)
    complete = int(np.isfinite(raw).sum())
    if not complete:
        raise ValueError("No successful queries in the full screen")
    timing = json.loads(source.read_text())["timing"]
    estimate = cost_model(timing, rows)
    cutoffs = {
        "top1pct": math.ceil(n * 0.01),
        "top5pct": math.ceil(n * 0.05),
        "top10": 10,
        "top50": 50,
    }
    cutoffs = {name: min(k, complete) for name, k in cutoffs.items()}
    credit = {name: boundary_credit(raw, k) / k for name, k in cutoffs.items()}
    output = {
        "n": n,
        "actives": int(labels.sum()),
        "full_successes": complete,
        "cutoffs": cutoffs,
        "decisions_sha256": sha256(out / "decisions.json"),
        "feature_seconds": log["features_seconds"],
        "input_timing": timing,
        "baselines": {
            "full_dock": activity_metrics(raw, labels),
            "heavy_atoms": activity_metrics(-heavy, labels),
            "no_skill": {
                "roc_auc": 0.5,
                "ap": float(labels.mean()),
                "ef1": 1.0,
                "ef5": 1.0,
            },
        },
    }
    details = []
    for r in log["runs"]:
        with np.load(out / r["file"], allow_pickle=False) as snapshot:
            ix = snapshot["indices"]
            observed = snapshot["observed"]
            predicted = snapshot["rank_energy"]
        b = math.ceil(n * r["budget_pct"] / 100)
        if (
            len(ix) != b
            or len(set(ix)) != b
            or min(ix) < 0
            or max(ix) >= n
            or sum(r["batches"]) != b
            or r["budget"] != b
        ):
            raise ValueError("Query budget violated")
        if not np.array_equal(raw[ix], observed) or not np.array_equal(
            predicted[ix], observed
        ):
            raise ValueError("Saved trace disagrees with revealed scores")
        method = r["strategy"]
        costs = {name + "_s": v for name, v in r["seconds"].items()}
        costs["feature_s"] = log["features_seconds"] if method != "random" else 0.0
        overhead = sum(
            costs[k] for k in ("feature_s", "fit_s", "predict_s", "selection_s")
        )
        # Random prefixes need no intermediate model feedback, so a single
        # request suffices for the chosen budget, split by CLI capacity.
        batches = [b] if method == "random" else r["batches"]
        metrics = {
            f"recall_{name}": float(weights[ix].sum())
            for name, weights in credit.items()
        }
        metrics.update(
            {
                "budget": b,
                "query_fraction": b / n,
                "succeeded": int(np.isfinite(observed).sum()),
                "actives_queried": int(labels[ix].sum()),
                "actives_recall": float(labels[ix].sum() / labels.sum()),
                **activity_metrics(predicted, labels),
                **costs,
                **estimate(ix, batches, overhead),
            }
        )
        details.append(
            {
                "strategy": method,
                "seed": r["seed"],
                "budget_pct": r["budget_pct"],
                "metrics": metrics,
            }
        )
    output.update(summary=aggregate(details), runs=details)
    save(out / "metrics.json", output)
    return output


def display(results):
    print(
        f'{results["n"]} candidates, {results["actives"]} active, {results["full_successes"]} docked'
    )
    print(json.dumps(results["baselines"], indent=2))
    print(
        "Budget  Strategy   R@1%    R@5%    AUC      AP     EF1    EF5    est.s  speedup"
    )
    for pct, methods in results["summary"].items():
        for method, summary in methods.items():
            values = [
                summary[k]["mean"]
                for k in (
                    "recall_top1pct",
                    "recall_top5pct",
                    "roc_auc",
                    "ap",
                    "ef1",
                    "ef5",
                    "total_est_s",
                    "total_speedup_est",
                )
            ]
            print(f"{pct:>5}%  {method:<10}" + "".join(f"{x:7.3f}" for x in values))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode",
        choices=("simulate", "evaluate", "run"),
        help="run performs both phases in order",
    )
    parser.add_argument("--manifest", type=Path, default=PILOT / "manifest.json")
    parser.add_argument(
        "--oracle",
        type=Path,
        default=PILOT / "results.json",
        help="Raw Fixed Dock pilot report",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=WORK / "esr1",
        help="New output directory for simulate or run, existing traces for evaluate",
    )
    args = parser.parse_args()
    if args.mode in ("simulate", "run"):
        log = simulate(args.manifest, args.oracle, args.out)
        print(f"Saved {len(log['runs'])} traces in {args.out}")
    if args.mode in ("evaluate", "run"):
        display(evaluate(args.manifest, args.oracle, args.out))


if __name__ == "__main__":
    main()
