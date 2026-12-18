#!/usr/bin/env python3
"""Fixed supervised 2D rankings for a labeled assay with held-out scaffolds.

'register' freezes structure-only groups. 'predict' saves all held-out scores
without assessing any outcome. 'evaluate' checks the frozen scores and uses
the test labels. 'run' performs all three in order for a fresh panel.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter as now

import numpy as np
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    Crippen,
    Descriptors,
    rdFingerprintGenerator as FG,
    rdMolDescriptors as MD,
)
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .assay_labels import get_label
else:
    from assay_labels import get_label

HERE = Path(__file__).resolve()
OUT = HERE.parent.parent / "build-activity-ranking"
NFOLDS = 5
DIM = 2048
CUTOFF = 0.55
SPLITS = ("scaffold", "strict")
BUDGETS = (1, 5, 10, 20)
COMPONENTS = ("morgan", "nearest", "path", "trees")
LR = dict(
    C=1.0,
    class_weight="balanced",
    solver="liblinear",
    max_iter=1000,
    tol=1e-5,
    random_state=42,
)
RF = dict(
    n_estimators=128,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=1,
)
CONFIG = dict(
    folds=NFOLDS,
    bits=DIM,
    morgan_radius=2,
    chirality=False,
    path_max=5,
    path_bits=2,
    lr=LR,
    trees=RF,
    strict_exclusion_at=CUTOFF,
    rank_ensemble=list(COMPONENTS),
    budget_pct=list(BUDGETS),
    primary="morgan",
    primary_budget_pct=5,
)
RINGLESS = "<acyclic>"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def freeze(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    path.with_suffix(".sha256").write_text(f"{sha(path)}  {path.name}\n")


def checked(path):
    if sha(path) != path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError(f"Checksum mismatch for {path}")
    return read(path)


def morgan_generator():
    return FG.GetMorganGenerator(radius=2, fpSize=DIM, includeChirality=False)


def molecules(manifest):
    rows = read(manifest)["compounds"]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Expected unique compound IDs")
    start = now()
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in rows]
    if any(m is None for m in mols):
        raise ValueError("Input contains an invalid SMILES")
    return rows, mols, now() - start


def group_folds(scaffolds):
    counts = Counter(scaffolds)
    if len(counts) < NFOLDS:
        raise ValueError("Insufficient distinct scaffolds")
    sizes = [0] * NFOLDS
    groups = {}
    for group in sorted(counts, key=lambda s: (-counts[s], key(s))):
        j = min(range(NFOLDS), key=lambda k: sizes[k])
        groups[group] = j
        sizes[j] += counts[group]
    return np.array([groups[s] for s in scaffolds], dtype=int)


def split_data(folds, fps):
    """Remove near neighbors on the training side of each test fold."""
    parts = []
    for j in range(NFOLDS):
        train = np.flatnonzero(folds != j)
        test = np.flatnonzero(folds == j)
        pool = [fps[i] for i in train]
        nearest = np.zeros(len(train))
        for t in test:
            sim = DataStructs.BulkTanimotoSimilarity(fps[t], pool)
            np.maximum(nearest, np.asarray(sim), out=nearest)
        keep = nearest < CUTOFF
        parts.append(
            dict(
                fold=j,
                test=test.tolist(),
                scaffold=train.tolist(),
                strict=train[keep].tolist(),
                strict_excluded=int(sum(~keep)),
                max_similarity=float(nearest.max()),
                strict_max_similarity=(
                    float(nearest[keep].max()) if keep.any() else None
                ),
            )
        )
    return parts


def register(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    rows, mols, parse_time = molecules(args.manifest)
    start = now()
    canonical = [Chem.MolToSmiles(m, isomericSmiles=True) for m in mols]
    scaffolds = [
        MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or RINGLESS
        for m in mols
    ]
    folds = group_folds(scaffolds)
    if any(
        len({folds[i] for i in indices}) != 1
        for indices in _index_sets(canonical).values()
    ):
        raise ValueError("Identical structures have split assignments")
    scaffold_time = now() - start
    start = now()
    generator = morgan_generator()
    partitions = split_data(folds, [generator.GetFingerprint(m) for m in mols])
    data = dict(
        panel=args.panel,
        manifest_sha256=sha(args.manifest),
        score_sha256=sha(args.scores) if args.scores else None,
        config=CONFIG,
        rdkit=rdkit.__version__,
        sklearn=sklearn.__version__,
        script_sha256=sha(HERE),
        n=len(rows),
        unique_scaffolds=len(set(scaffolds)),
        ringless=scaffolds.count(RINGLESS),
        ids=[r["id"] for r in rows],
        scaffolds=scaffolds,
        fold=folds.tolist(),
        tie_hash=[key(s) for s in canonical],
        partitions=partitions,
        seconds=dict(parse=parse_time, scaffolds=scaffold_time, stress=now() - start),
    )
    freeze(out / "split.json", data)
    print(
        args.panel,
        "registered",
        len(rows),
        "compounds",
        data["unique_scaffolds"],
        "groups",
        [len(x["test"]) for x in partitions],
        flush=True,
    )


def _index_sets(keys):
    result = {}
    for i, k in enumerate(keys):
        result.setdefault(k, []).append(i)
    return result


def load_split(args):
    d = checked(args.out / "split.json")
    if (
        d["manifest_sha256"] != sha(args.manifest)
        or d["panel"] != args.panel
        or d["config"] != CONFIG
    ):
        raise ValueError("Cannot change registered inputs or protocol")
    if d["score_sha256"] != (sha(args.scores) if args.scores else None):
        raise ValueError("Cannot change docking reference")
    if d["script_sha256"] != sha(HERE):
        raise ValueError("Script changed since registration")
    for part in d["partitions"]:
        train, test, strict = (set(part[k]) for k in ("scaffold", "test", "strict"))
        if train & test or len(train | test) != d["n"] or not strict <= train:
            raise ValueError("Invalid split")
        if {d["scaffolds"][i] for i in train} & {d["scaffolds"][i] for i in test}:
            raise ValueError("Overlapping scaffolds")
    return d


def sparse_fp(mols, generator, counts):
    indptr = [0]
    ix = []
    values = []
    for mol in mols:
        if counts:
            row = generator.GetCountFingerprint(mol).GetNonzeroElements()
            ix.extend(row.keys())
            values.extend(row.values())
        else:
            idx = list(generator.GetFingerprint(mol).GetOnBits())
            ix.extend(idx)
            values.extend([1.0] * len(idx))
        indptr.append(len(ix))
    x = csr_matrix(
        (np.asarray(values, dtype=np.float64), ix, indptr), shape=(len(mols), DIM)
    )
    x.sort_indices()
    return x


def descriptors(m):
    return [
        m.GetNumHeavyAtoms(),
        Descriptors.MolWt(m),
        Crippen.MolLogP(m),
        MD.CalcTPSA(m),
        MD.CalcNumHBD(m),
        MD.CalcNumHBA(m),
        MD.CalcNumHeteroatoms(m),
        MD.CalcNumAromaticRings(m),
        MD.CalcNumRings(m),
        MD.CalcNumRotatableBonds(m),
        MD.CalcFractionCSP3(m),
        Chem.GetFormalCharge(m),
    ]


def features(mols):
    times = {}
    x = {}
    generator = morgan_generator()
    for name, fn in (
        ("hac", lambda: np.array([m.GetNumHeavyAtoms() for m in mols], dtype=float)),
        ("morgan", lambda: sparse_fp(mols, generator, True)),
        ("nearest", lambda: [generator.GetFingerprint(m) for m in mols]),
        ("physchem", lambda: np.asarray([descriptors(m) for m in mols])),
        (
            "path",
            lambda: sparse_fp(
                mols,
                FG.GetRDKitFPGenerator(
                    minPath=1, maxPath=5, fpSize=DIM, numBitsPerFeature=2
                ),
                False,
            ),
        ),
        ("trees", lambda: np.stack([generator.GetFingerprintAsNumPy(m) for m in mols])),
    ):
        start = now()
        x[name] = fn()
        times[name] = now() - start
    return x, times


def native_reference(rows, path, manifest_sha256):
    data = read(path)
    if data["manifest_sha256"] != manifest_sha256:
        raise ValueError("Native scores refer to a different panel")
    by_id = {r["id"]: r for r in data["compounds"]}
    if set(by_id) != {r["id"] for r in rows} or len(data["compounds"]) != len(rows):
        raise ValueError("Mismatched docking identities")
    values = np.array(
        [
            (
                -float(by_id[r["id"]]["score"])
                if by_id[r["id"]]["status"] == "docked"
                else -np.inf
            )
            for r in rows
        ]
    )
    good = np.isfinite(values)
    if not good.any():
        raise ValueError("No successful native scores")
    values[~good] = values[good].min() - 1
    return values


def fit_predict(name, x, train, test, y):
    """Only a vector of training labels reaches each model."""
    if len(np.unique(y)) < 2:
        return np.zeros(len(test)), dict(fit=0.0, predict=0.0, fallback=True), None
    start = now()
    if name == "nearest":
        active = [x[i] for i in train[y == 1]]
        fit = now() - start
        start = now()
        scores = np.array(
            [max(DataStructs.BulkTanimotoSimilarity(x[i], active)) for i in test]
        )
        return scores, dict(fit=fit, predict=now() - start), None
    a = x[train]
    if name == "physchem":
        scale = StandardScaler()
        a = scale.fit_transform(a)
    model = ExtraTreesClassifier(**RF) if name == "trees" else LogisticRegression(**LR)
    model.fit(a, y)
    fit = now() - start
    start = now()
    b = x[test]
    if name == "physchem":
        b = scale.transform(b)
    scores = (
        model.predict_proba(b)[:, 1] if name == "trees" else model.decision_function(b)
    )
    return scores, dict(fit=fit, predict=now() - start), model


def predict(args):
    d = load_split(args)
    rows, mols, parse_time = molecules(args.manifest)
    out = args.out
    (out / "weights").mkdir()
    x, times = features(mols)
    ref = {"hac": x["hac"]}
    if args.scores:
        ref["dock"] = native_reference(rows, args.scores, d["manifest_sha256"])
    log = dict(
        split_sha256=sha(out / "split.json"),
        parse_seconds=parse_time,
        feature_seconds=times,
        feature_storage_bytes=dict(
            morgan=sum(
                a.nbytes
                for a in (x["morgan"].indices, x["morgan"].data, x["morgan"].indptr)
            )
        ),
        partitions=[],
    )
    result = {}
    for split in SPLITS:
        oof = {
            **ref,
            **{
                name: np.full(len(rows), np.nan)
                for name in (*COMPONENTS, "physchem", "ensemble")
            },
        }
        for part in d["partitions"]:
            train = np.array(part[split], dtype=int)
            test = np.array(part["test"], dtype=int)
            y = np.array([get_label(rows[i]) for i in train], dtype=int)
            j = part["fold"]
            fit_log = dict(
                split=split,
                fold=j,
                train=len(train),
                train_actives=int(y.sum()),
                times={},
            )
            for name in ("morgan", "nearest", "physchem", "path", "trees"):
                scores, elapsed, model = fit_predict(name, x[name], train, test, y)
                fit_log["times"][name] = elapsed
                oof[name][test] = scores
                if name == "morgan" and model is not None:
                    file = out / "weights" / f"{split}-{j}.npz"
                    np.savez(
                        file,
                        coef=model.coef_[0],
                        intercept=model.intercept_[0],
                        train_index=train,
                        test_index=test,
                    )
                    fit_log["weights_sha256"] = sha(file)
                    np.testing.assert_allclose(
                        x[name][test] @ model.coef_[0] + model.intercept_[0],
                        scores,
                        atol=1e-10,
                    )
            start = now()
            oof["ensemble"][test] = np.mean(
                [
                    rankdata(oof[k][test], method="average") / len(test)
                    for k in COMPONENTS
                ],
                axis=0,
            )
            fit_log["times"]["ensemble"] = dict(fit=0.0, predict=now() - start)
            log["partitions"].append(fit_log)
        for name, values in oof.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete predictions for {name}")
            result[split + "_" + name] = values
        print(args.panel, split, "predictions complete", flush=True)
    np.savez_compressed(out / "predictions.npz", **result)
    log["prediction_sha256"] = sha(out / "predictions.npz")
    log["methods"] = list(oof)
    freeze(out / "prediction-log.json", log)


def allocate(sizes, budget):
    """Largest remainders give exactly budget decisions, proportional to fold size."""
    nums = np.asarray(sizes, dtype=int) * budget
    total = int(sum(sizes))
    n = nums // total
    remainder = budget - int(n.sum())
    n[np.argsort(-(nums % total), kind="stable")[:remainder]] += 1
    return n


def fractional_hits(scores, labels, k):
    if k == 0:
        return 0.0
    cutoff = np.partition(scores, -k)[-k]
    above = scores > cutoff
    tied = scores == cutoff
    return float(
        labels[above].sum() + labels[tied].sum() * (k - above.sum()) / tied.sum()
    )


def ranking(scores, y):
    auc = float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else None
    ap = float(average_precision_score(y, scores)) if y.sum() else None
    result = dict(
        n=len(y), actives=int(y.sum()), prevalence=float(y.mean()), roc_auc=auc, ap=ap
    )
    for p in (1, 5):
        n = math.ceil(len(y) * p / 100)
        hits = fractional_hits(scores, y, n)
        result[f"ef{p}"] = hits / (n * y.mean()) if y.sum() else None
        result[f"expected_hits{p}"] = hits
    return result


def metrics(scores, y, folds, scaffolds, tie):
    per_fold = [ranking(scores[f], y[f]) for f in folds]
    macro = {}
    for metric in ("roc_auc", "ap", "ef1", "ef5"):
        values = [row[metric] for row in per_fold if row[metric] is not None]
        macro[metric] = dict(
            folds=len(values), mean=float(np.mean(values)) if values else None
        )
    active_groups = set(scaffolds[y > 0])
    budgets = {}
    order = [f[np.lexsort((tie[f], -scores[f]))] for f in folds]
    for pct in BUDGETS:
        budget = math.ceil(len(y) * pct / 100)
        amounts = allocate(list(map(len, folds)), budget)
        chosen = np.concatenate([ix[:n] for ix, n in zip(order, amounts)])
        if len(chosen) != budget or len(set(chosen)) != budget:
            raise ValueError("Duplicate selections")
        expected = sum(
            fractional_hits(scores[f], y[f], n) for f, n in zip(folds, amounts)
        )
        hits = chosen[y[chosen] > 0]
        groups = set(scaffolds[hits])
        budgets[str(pct)] = dict(
            attempts=budget,
            allocation=amounts.tolist(),
            actives=len(hits),
            active_recall=len(hits) / int(y.sum()),
            precision=len(hits) / budget,
            active_scaffolds=len(groups),
            ring_scaffolds=len(groups - {RINGLESS}),
            scaffold_recall=len(groups) / len(active_groups),
            expected_hits=float(expected),
            ef=float(expected / (budget * y.mean())),
            selected=chosen.tolist(),
        )
    return dict(
        local=budgets, pooled=ranking(scores, y), per_fold=per_fold, macro=macro
    )


def evaluate(args):
    out = args.out
    d = load_split(args)
    log = checked(out / "prediction-log.json")
    if log["split_sha256"] != sha(out / "split.json") or log[
        "prediction_sha256"
    ] != sha(out / "predictions.npz"):
        raise ValueError("Predictions or assignments changed")
    predictions = np.load(out / "predictions.npz", allow_pickle=False)
    y = np.asarray([get_label(r) for r in read(args.manifest)["compounds"]])
    if len(np.unique(y)) != 2:
        raise ValueError("Both classes required for evaluation")
    groups = np.asarray(d["scaffolds"])
    tie = np.asarray(d["tie_hash"])
    folds = [np.array(part["test"]) for part in d["partitions"]]
    output = dict(
        panel=args.panel,
        manifest_sha256=d["manifest_sha256"],
        prediction_log_sha256=sha(out / "prediction-log.json"),
        n=len(y),
        active=int(y.sum()),
        prevalence=float(y.mean()),
        scaffolds=len(set(groups)),
        active_scaffolds=len(set(groups[y > 0])),
        active_ring_scaffolds=len(set(groups[y > 0]) - {RINGLESS}),
        ringless=d["ringless"],
        folds=[
            dict(
                n=len(f),
                active=int(y[f].sum()),
                strict_excluded=d["partitions"][j]["strict_excluded"],
            )
            for j, f in enumerate(folds)
        ],
        splits={},
    )
    print(
        args.panel,
        "active",
        output["active"],
        "of",
        len(y),
        "active scaffolds",
        output["active_scaffolds"],
        flush=True,
    )
    for split in SPLITS:
        result = {}
        print(
            split, "model       OOF ROC    AP     EF1    EF5   at1%   at5%  scaffolds5%"
        )
        for name in log["methods"]:
            values = predictions[split + "_" + name]
            r = metrics(values, y, folds, groups, tie)
            times = [
                p["times"][name]
                for p in log["partitions"]
                if p["split"] == split and name in p["times"]
            ]
            r["cv_fit_seconds"] = sum(t["fit"] for t in times)
            r["cv_predict_seconds"] = sum(t["predict"] for t in times)
            result[name] = r
            q, b = r["pooled"], r["local"]
            print(
                f'{name:16} {q["roc_auc"]:.4f} {q["ap"]:.4f} {q["ef1"]:6.2f} {q["ef5"]:6.2f} {b["1"]["actives"]:4d} {b["5"]["actives"]:6d} {b["5"]["active_scaffolds"]:6d}',
                flush=True,
            )
        output["splits"][split] = result
    predictions.close()
    freeze(out / "metrics.json", output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stage", choices=("register", "predict", "evaluate", "run"))
    parser.add_argument("--panel", required=True, help="Name of one assay")
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="JSON compounds with id, smiles and binary active",
    )
    parser.add_argument(
        "--scores", type=Path, help="Optional hash-matched native score report"
    )
    parser.add_argument(
        "--out", type=Path, help="New output directory when registering a panel"
    )
    args = parser.parse_args()
    args.out = args.out or OUT / args.panel
    with threadpool_limits(limits=1):
        for stage in (register, predict, evaluate):
            if args.stage in ("run", stage.__name__):
                stage(args)


if __name__ == "__main__":
    main()
