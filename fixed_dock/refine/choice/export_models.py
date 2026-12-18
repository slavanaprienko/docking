"""Convert the five fitted true LightGBM text models into choice inference files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ._environment import FEATURE_NAMES
from ._trees import FEATURE_SHA256, FOLD_COUNT, MAGIC, MAX_LEAVES, TREE_COUNT, TREE_DTYPE, Forest


def _fields(lines):
    return dict(line.split("=", 1) for line in lines if "=" in line)


def _numbers(fields, field, length, convert):
    tokens = fields[field].split()
    if len(tokens) != length:
        raise ValueError(f"Wrong count for {field}")
    return [convert(token) for token in tokens]


def convert(data):
    text, suffix_marker, _ = data.decode("ascii").partition("\nend of trees\n")
    if not suffix_marker or "\naverage_output\n" in text:
        raise ValueError("Expected a summed scalar LightGBM forest")
    header, *records = text.split("\nTree=")
    header = _fields(header.splitlines())
    if (header.get("version") != "v4" or header.get("num_class") != "1"
            or header.get("num_tree_per_iteration") != "1"
            or header.get("objective") != "lambdarank"
            or int(header["max_feature_idx"]) != len(FEATURE_NAMES) - 1
            or len(records) != TREE_COUNT):
        raise ValueError("Incompatible LightGBM forest")
    result = np.zeros(TREE_COUNT, dtype=TREE_DTYPE)
    for index, (record, tree) in enumerate(zip(records, result, strict=True)):
        number, rest = record.split("\n", 1)
        fields = _fields(rest.splitlines())
        leaves = int(fields["num_leaves"])
        if (int(number) != index or not 2 <= leaves <= MAX_LEAVES
                or fields.get("num_cat") != "0" or fields.get("is_linear") != "0"):
            raise ValueError(f"Incompatible LightGBM tree {index}")
        nodes = leaves - 1
        # 2 denotes a numerical <= split with no missing-value treatment.
        if _numbers(fields, "decision_type", nodes, int) != [2] * nodes:
            raise ValueError(f"Unsupported decision type in tree {index}")
        features = _numbers(fields, "split_feature", nodes, int)
        left = _numbers(fields, "left_child", nodes, int)
        right = _numbers(fields, "right_child", nodes, int)
        if (any(not 0 <= feature < len(FEATURE_NAMES) for feature in features)
                or any(not -leaves <= child < nodes for child in left + right)):
            raise ValueError(f"Invalid split in tree {index}")
        tree["leaves"] = leaves
        tree["feature"][:nodes] = features
        tree["threshold"][:nodes] = _numbers(fields, "threshold", nodes, float)
        tree["left"][:nodes] = left
        tree["right"][:nodes] = right
        tree["value"][:leaves] = _numbers(fields, "leaf_value", leaves, float)
    output = MAGIC + result.tobytes()
    Forest.from_bytes(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing true-0.txt through true-4.txt")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    manifest = {"format": "fixed-dock-choice-v1", "feature_sha256": FEATURE_SHA256, "folds": []}
    files = {}
    for fold in range(FOLD_COUNT):
        source = args.source / f"true-{fold}.txt"
        data = source.read_bytes()
        digest = sha256(data).hexdigest()
        receipt = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        if (receipt.get("mode") != "true" or receipt.get("fold") != fold
                or receipt.get("model") != digest
                or receipt.get("indices") != list(range(len(FEATURE_NAMES)))):
            raise ValueError(f"Source model receipt disagrees for fold {fold}")
        name = f"fold-{fold}.bin"
        files[name] = convert(data)
        manifest["folds"].append({"file": name, "sha256": sha256(files[name]).hexdigest(),
                                  "source_sha256": digest})
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.destination / name).write_bytes(data)
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (args.destination / "manifest.json").write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    main()
