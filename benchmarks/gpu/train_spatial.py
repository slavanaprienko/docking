"""Evaluate spatial ligand attention on the historical split."""

from pathlib import Path
import argparse
import torch
from .train import load, fit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--low", action="store_true")
    args = parser.parse_args()
    root = args.root
    torch.set_float32_matmul_precision("high")
    data = load(root / "bank")
    (root / "checkpoints").mkdir()
    for seed in (41, 113, 997):
        fit(
            seed,
            data,
            root,
            width=512,
            learning_rate=0.00015 if args.low else 0.0007,
            architecture="spatial",
        )
    print("complete", flush=True)
