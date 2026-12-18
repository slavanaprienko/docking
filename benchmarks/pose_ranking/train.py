"""Fit the three small forests used by the native FDPOSE1 pose selector.

Training archives are separate from prediction inputs. Every archive contains
the same in-box pool used for inference and one extra array of reference RMSDs.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


def sample(energy, baseline, rng):
    """Use hard decoys, ordinary output modes and a uniform sample, regardless of RMSD."""
    low = np.argsort(energy, kind="stable")[:72]
    random = rng.choice(len(energy), size=min(40, len(energy)), replace=False)
    return rng.permutation(np.unique(np.r_[low, random, baseline]))


def load_training_set(manifest, directory, fold, seed):
    rows = json.loads(manifest.read_text(encoding="utf-8"))["items"]
    keys = [row["directory"] for row in rows]
    if len(keys) != len(set(keys)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in keys):
        raise ValueError("Expected unique case identifiers")
    if fold is not None:
        # Preserve the original purges even if an eligibility amendment
        # subsequently removed some of the overlapping validation cases.
        validation = [row for row in rows if row["fold"] == fold]
        rows = [row for row in rows if fold in row["train_folds"]]
        if not validation:
            raise ValueError("No cases in the requested validation fold")
        for field in ("component_id", "graph", "component"):
            if {x[field] for x in rows} & {x[field] for x in validation}:
                raise ValueError(f"Training and validation overlap at {field}")
    if not rows:
        raise ValueError("No training cases")
    counts = Counter(x["component_id"] for x in rows)
    rng = np.random.default_rng(seed)
    features, rmsd, weights, lengths = [], [], [], []
    for row in rows:
        key = row["directory"]
        with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
            energy = data["native_energy"]
            base = data["baseline_indices"]
            x, y = data["features"], data["rmsd_A"]
            if (energy.ndim != 1 or not len(energy) or x.shape != (len(energy), 195)
                    or y.shape != energy.shape or base.ndim != 1 or not len(base)
                    or not np.issubdtype(base.dtype, np.integer)
                    or np.any(base < 0) or np.any(base >= len(energy)) or np.any(y < 0)
                    or not all(np.isfinite(a).all() for a in (energy, x, y))):
                raise ValueError(f"Invalid training pool for {key}")
            ids = sample(energy, base, rng)
            lengths.append(len(ids))
            features.append(x[ids].astype(np.float32))
            rmsd.append(y[ids])
            weights.append(np.full(len(ids), counts[row["component_id"]] ** -.5))
    return np.concatenate(features), np.concatenate(rmsd), np.concatenate(weights), lengths


def fit(data, name, seed):
    import lightgbm as lgb

    x, rmsd, weights, lengths = data
    if name == "density":
        x = np.column_stack((x[:, :4], x[:, 166:]))
    parameters = dict(metric="None", verbosity=-1, seed=seed, num_threads=1,
                      deterministic=True, force_col_wise=True, num_leaves=19, learning_rate=.055,
                      min_data_in_leaf=150, lambda_l2=4., max_bin=55, feature_fraction=.56,
                      max_depth=6, device_type="cpu")
    if name == "rank":
        parameters.update(objective="lambdarank", lambdarank_truncation_level=12)
        labels = ((rmsd < 5).astype(int) + (rmsd < 3.5) + (rmsd < 2.5)
                  + 2 * (rmsd < 2) + (rmsd < 1))
    else:
        parameters.update(objective="binary")
        labels = (rmsd < 2).astype(np.int32)
        weights = weights * np.where(rmsd < 2, 3., 1.)
        lengths = None
    if len(np.unique(labels)) < 2:
        raise ValueError("Training labels must contain more than one class")
    dataset = lgb.Dataset(x, label=labels, weight=weights / weights.mean(), group=lengths)
    return lgb.train(parameters, dataset, num_boost_round=120)


def emit_node(node, name):
    if "leaf_value" in node:
        yield f"L {node['leaf_value']:.17g}"
        return
    if node["decision_type"] != "<=" or node["missing_type"] != "None":
        raise ValueError("Only finite numerical splits can be exported")
    feature = node["split_feature"]
    if name == "density" and feature >= 4:
        feature += 162
    yield f"S {feature} {node['threshold']:.17g}"
    yield from emit_node(node["left_child"], name)
    yield from emit_node(node["right_child"], name)


def export(data, seed):
    """Encode original fitted parameters as bounded, non-executable prefix trees."""
    lines = ["FDPOSE1"]
    for name in ("binary", "rank", "density"):
        model = fit(data, name, seed).dump_model()
        if model["average_output"] or model["num_tree_per_iteration"] != 1:
            raise ValueError("Unsupported ensemble aggregation")
        trees = model["tree_info"]
        lines.append(f"{name} {len(trees)}")
        for tree in trees:
            lines.extend(emit_node(tree["tree_structure"], name))
    return ("\n".join(lines) + "\n").encode("ascii")


def input_fingerprints(data):
    """Fingerprint the actual sampled arrays before fitting the three forests."""
    arrays = dict(zip(("features", "rmsd_A", "weights", "group_lengths"),
                      (*data[:3], np.asarray(data[3], dtype=np.int64)), strict=True))
    result = {}
    for name, value in arrays.items():
        packed = np.ascontiguousarray(value)
        result[name] = {
            "shape": list(packed.shape),
            "dtype": packed.dtype.str,
            "sha256": sha256(packed).hexdigest(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--input-fingerprints", action="store_true",
                        help="Report sampled input checksums without fitting forests")
    parser.add_argument("--fold", type=int, choices=range(5), help="Exclude this development fold")
    args = parser.parse_args()
    if args.input_fingerprints == (args.output is not None):
        parser.error("Specify an output path or --input-fingerprints")
    seed = 167 + (args.fold or 0)
    data = load_training_set(args.manifest, args.archives, args.fold, seed)
    receipt = dict(cases=len(data[-1]), sampled_poses=len(data[1]), fold=args.fold, seed=seed,
                   numpy=np.__version__)
    if args.input_fingerprints:
        print(json.dumps({**receipt, "inputs": input_fingerprints(data)}))
        return
    import lightgbm as lgb

    model = export(data, seed)
    with args.output.open("xb") as stream:
        stream.write(model)
    print(json.dumps({**receipt, "sha256": sha256(model).hexdigest(), "lightgbm": lgb.__version__}))


if __name__ == "__main__":
    main()
