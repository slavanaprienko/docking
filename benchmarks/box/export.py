"""Export numeric CPU trees and verify them on held-out, full-archive examples."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from .learn import WIDTH, load as training_values
from docking.refine import sounder_tree, sounder


def export(model, columns, path):
    features, thresholds, left, right, values = [], [], [], [], []

    def visit(node):
        if "leaf_value" in node:
            values.append(node["leaf_value"])
            return -len(values)
        if node["decision_type"] != "<=" or node["missing_type"] not in ("None", "NaN"):
            raise ValueError("Expected finite numerical splits")
        here = len(features)
        features.append(columns[node["split_feature"]])
        thresholds.append(node["threshold"])
        left.append(None)
        right.append(None)
        left[here] = visit(node["left_child"])
        right[here] = visit(node["right_child"])
        return here

    roots = [visit(item["tree_structure"]) for item in model.dump_model()["tree_info"]]
    arrays = dict(
        roots=np.array(roots, np.int32),
        feature=np.array(features, np.int32),
        threshold=np.array(thresholds, np.float64),
        left=np.array(left, np.int32),
        right=np.array(right, np.int32),
        value=np.array(values, np.float64),
    )
    np.savez_compressed(path, schema=sounder.schema(), width=WIDTH, **arrays)
    return sha256(path.read_bytes()).hexdigest()


def main(args):
    import lightgbm as lgb

    meta = json.loads((args.model / "study.json").read_text())
    weights = args.model / "best.txt"
    if (
        meta["schema"] != sounder.schema()
        or sha256(weights.read_bytes()).hexdigest() != meta["weight_sha256"]
    ):
        raise ValueError("Training artifact mismatch")
    model = lgb.Booster(model_file=str(weights))
    digest = export(model, meta["columns"], args.output)
    forest = sounder_tree.load(str(args.output), digest)
    count, maximum = 0, 0.0
    for line in (args.root / "roster.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "valid" or row["pair"] in meta["failed"]:
            continue
        x, _ = training_values(row, root=args.root, width=WIDTH, limit=1152, schema=meta["schema"])
        x = x.astype(np.float32)
        ref = model.predict(x[:, meta["columns"]], raw_score=True, num_threads=1)
        diff = float(np.abs(forest.predict(x) - ref).max())
        if diff > 1.0e-10:
            raise ValueError(f"Export changes a vote by {diff}")
        maximum = max(maximum, diff)
        count += len(x)
        if count >= args.minimum:
            break
    if not count:
        raise ValueError("Missing validation check")
    print(json.dumps(dict(sha256=digest, poses=count, deviation=maximum, trees=model.num_trees())))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum", type=int, default=10000)
    main(parser.parse_args())
