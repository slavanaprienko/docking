"""Train within-complex boosted ranking trees on a prepared feature bank."""

import argparse
import numpy as np
from pathlib import Path


def fit(x, rms, proteins, cross):
    import lightgbm as lgb

    if (
        x.shape[:2] != rms.shape
        or len(x) != len(proteins)
        or len(cross) != len(x)
        or not np.isfinite(rms).all()
    ):
        raise ValueError("Unaligned training inputs")
    _, index, n = np.unique(proteins, return_inverse=True, return_counts=True)
    weight = (1 + cross) / np.sqrt(n[index])
    rng = np.random.default_rng(713)
    order = rng.random(rms.shape).argsort(axis=1)
    i = np.arange(len(x))[:, None]
    labels = (rms[i, order, None] < np.arange(1, 5)).sum(-1)
    # Shuffle candidates to break ties independently of the archived ordering.
    group = np.full(len(x), x.shape[1])
    train = lgb.Dataset(
        x[i, order].reshape(-1, x.shape[-1]),
        label=labels.ravel(),
        group=group,
        weight=np.repeat(weight / weight.mean(), x.shape[1]),
    )
    params = dict(
        objective="lambdarank",
        learning_rate=0.045,
        num_leaves=15,
        label_gain=[0, 1, 2, 8, 9],
        lambdarank_truncation_level=5,
        min_data_in_leaf=100,
        lambda_l2=2.0,
        feature_fraction=0.65,
        max_bin=63,
        num_threads=5,
        seed=713,
        verbosity=-1,
        force_col_wise=True,
        deterministic=True,
    )
    return lgb.train(params, train, num_boost_round=180)


def prepare(bank, root):
    """Project the same archived atom arrays used by train.py, omitting held-out RMSD."""
    import json
    from fixed_dock.gpu.contrast import describe

    root.mkdir(parents=True, exist_ok=False)
    for f in sorted(bank.glob("b*.npz")):
        with np.load(f) as z:
            meta = z["meta"]
            x = np.stack(
                [
                    describe(dict(scalar=a[:, :n], pos=b[:, :n]))
                    for a, b, n in zip(z["scalar"], z["pos"], meta[:, 2], strict=True)
                ]
            )
            labels = np.array(json.loads(f.with_suffix(".json").read_text()))
            if labels.shape != (len(meta), 2):
                raise ValueError("Invalid case IDs")
            np.savez(
                root / f.name,
                x=x,
                meta=meta,
                labels=labels,
                rms=z["rms"][meta[:, 0] == 0],
            )


def main(root):
    train = []
    hold = []
    names = []
    test = []
    rms = []
    for f in sorted(root.glob("b*.npz")):
        with np.load(f) as z:
            idx = z["meta"][:, 0] == 0
            x = z["x"]
            if not np.isin(z["meta"][:, 0], [0, 1]).all():
                raise ValueError("Invalid split")
            train.append(x[idx])
            hold.append(x[~idx])
            names.append(z["labels"][idx])
            test.append(z["labels"][~idx])
            rms.append(z["rms"])
    train_ids = np.vstack(names)
    test_ids = np.vstack(test)
    if set(train_ids[:, 1]) & set(test_ids[:, 1]):
        raise ValueError("Accession overlap")
    print(len(train_ids), len(test_ids), flush=True)
    model = fit(
        np.vstack(train),
        np.vstack(rms),
        train_ids[:, 1],
        np.char.startswith(train_ids[:, 0], "cross-"),
    )
    model.save_model(str(root / "contrast.txt"))
    x = np.vstack(hold)
    pred = model.predict(x.reshape(-1, x.shape[-1]), num_threads=4).reshape(x.shape[:2])
    np.savez(root / "scores.npz", labels=test_ids, pred=pred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--prepare-from", type=Path)
    args = parser.parse_args()
    if args.prepare_from is not None:
        prepare(args.prepare_from, args.bank)
    main(args.bank)
