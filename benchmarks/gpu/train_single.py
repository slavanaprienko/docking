"""Train on lists containing one correct pose where feasible."""

from functools import partial
from pathlib import Path
import sys
import torch

from .train import fit, load
from .train_extra import augment, resample


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_float32_matmul_precision("high")
    data = load(root / "bank")
    augment(data, root / "extra")
    for strategy in ("single", "ranked"):
        target = root / strategy
        (target / "checkpoints").mkdir(parents=True)
        for seed in (41, 113, 997):
            fit(seed, data, target, sampler=partial(resample, strategy=strategy))
    print("complete", flush=True)
