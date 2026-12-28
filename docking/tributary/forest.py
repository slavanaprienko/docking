"""Compact numerical decision trees for inference. No model deserialization code."""

import numpy as np


class Forest:
    """One vectorized tree traversal across all poses and trees."""

    def __init__(self, artifact, width):
        # A leaf has feature -1. Every tree has its own start offset.
        self.roots = np.asarray(artifact["roots"], dtype=np.int32)
        self.feature = np.asarray(artifact["feature"], dtype=np.int32)
        self.value = np.asarray(artifact["value"], dtype=np.float64)
        self.left = np.asarray(artifact["left"], dtype=np.int32)
        self.right = np.asarray(artifact["right"], dtype=np.int32)
        n = len(self.feature)
        if (
            not n
            or self.roots.ndim != 1
            or not 0 < len(self.roots) <= 4096
            or any(
                x.shape != (n,)
                for x in (self.feature, self.value, self.left, self.right)
            )
            or not np.isfinite(self.value).all()
            or self.feature.min() < -1
            or self.feature.max() >= width
            or any(
                x.min() < 0 or x.max() >= n for x in (self.roots, self.left, self.right)
            )
        ):
            raise ValueError("Invalid Canopy forest")
        self.width = width

    def predict(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid tree observation")
        row = np.arange(len(x))[:, None]
        nodes = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        for _ in range(64):
            feature = self.feature[nodes]
            leaves = feature < 0
            if leaves.all():
                return self.value[nodes].sum(axis=1)
            chosen = x[row, feature] <= self.value[nodes]
            nodes = np.where(
                leaves, nodes, np.where(chosen, self.left[nodes], self.right[nodes])
            )
        raise ValueError("Invalid tree depth")


def normalize(scores):
    return (scores - scores.mean()) / max(scores.std(), 1.0e-6)


def blend(physics, forest, fraction):
    if fraction == 1:
        return forest
    return (1 - fraction) * normalize(physics) + fraction * normalize(forest)
