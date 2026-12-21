"""Regenerate interface rankings and coordinates from the private extension bank."""

from pathlib import Path
import argparse
import numpy as np
import torch
from fixed_dock.gpu.interface import Interface, rigid_step, predict
from fixed_dock.gpu.portfolio import merge
from .check_verifier import scale, save, historical
from .check_panel import HERE, read


def replay(root, rows, folder):
    torch.set_num_threads(2)
    model = Interface()
    model.load_state_dict(
        torch.load(folder / "progress.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    (root / "updates").mkdir(exist_ok=True)
    for k, r in read(HERE / "extension_paired.csv", "case").items():
        if r["prepared"] == "0":
            continue
        with (
            np.load(rows / (k + ".npz")) as z,
            np.load(root / "inputs" / (k + ".npz")) as d,
        ):
            scores, delta = predict(model, z, np.load(root / "live" / (k + ".npy")))
            orders = np.stack(
                [
                    merge(d["x"], *np.arange(27).reshape(3, 9), logits=v)
                    for v in (d["scores"], scores, d["scores"] + 0.5 * scale(scores))
                ]
            )
            np.testing.assert_array_equal(orders[0], d["ix"])
            ix = orders[-1, :1]
            update = rigid_step(d["x"][ix], delta[ix])
            np.savez(
                root / "updates" / (k + ".npz"),
                names=d["names"],
                orders=orders,
                x=update,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "features", "checkpoints", "contest"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    save(
        HERE / "interface_history.csv",
        historical(args.contest, args.checkpoints / "validation.json"),
    )
    replay(args.root, args.features, args.checkpoints)
