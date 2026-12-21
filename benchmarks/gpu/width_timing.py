"""Measure CPU reranking only on the 225 cached extension feature tensors."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from fixed_dock.gpu.ranking import Ranker
from .check_panel import HERE, read


def timing(folder, wide):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rows = []
    for k, r in read(HERE / "extension_paired.csv", "case").items():
        if r["prepared"] != "1":
            continue
        with np.load(folder / (k + ".npz")) as f:
            rows.append(dict(f))
    if len(rows) != 225 or any(len(row["scalar"]) != 27 for row in rows):
        raise ValueError("Expected 225 full 27-pose lists")
    models = [Ranker(HERE.parent / "weights/contest"), Ranker(wide)]
    for m in models:
        for row in rows[:6]:
            m.scores(row, prior=0)
    elapsed = np.zeros((len(models), len(rows)))
    for i, row in enumerate(rows):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            models[j].scores(row, prior=0)
            elapsed[j, i] = perf_counter() - start
    print("PyTorch", torch.__version__, torch.get_num_threads(), "threads")
    for scores in elapsed:
        print(
            "total seconds, median ms, p90 ms",
            scores.sum(),
            np.percentile(scores, [50, 90]) * 1000,
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("checkpoints", type=Path)
    a = p.parse_args()
    timing(a.features, a.checkpoints)
