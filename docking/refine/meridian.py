"""A nonlinear pose ranker trained on independent prepared docking archives."""

from functools import lru_cache
from pathlib import Path

import numpy as np


def features(matrix, energy, heavy):
    """Use both absolute receptor interactions and competition within a pose pool."""
    values = np.asarray(matrix, dtype=np.float32) * np.sqrt(25.0 / heavy)
    energy = np.asarray(energy, dtype=np.float32)
    raw = np.column_stack([values, energy / heavy, np.full(len(energy), np.log1p(heavy))])
    relative = (raw - raw.mean(0)) / np.maximum(raw.std(0), 0.08)
    return np.ascontiguousarray(np.column_stack([raw, np.clip(relative, -6, 6)]), dtype=np.float32)


@lru_cache(maxsize=4)
def load(path):
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


def scores(model_path, matrix, energy, heavy):
    """Apply one tree ensemble to a fixed set of candidate poses."""
    model = load(str(Path(model_path).resolve()))
    return model.predict(features(matrix, energy, heavy), num_threads=1)
