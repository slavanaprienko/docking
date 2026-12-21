"""Train on a prepared assay and save independent library rankings."""

import argparse
import numpy as np
from fixed_dock.gpu.screen import rank_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        sid = data["sid"]
        order, scores = rank_library(
            data["features"],
            data["phys"],
            data["y"],
            data["groups"],
            sid,
            data["valid"],
            device=args.device,
        )
        with open(args.output, "xb") as f:
            np.savez_compressed(
                f, sid=sid, valid=data["valid"], order=order, pred=scores
            )


if __name__ == "__main__":
    main()
