"""Rerank a saved screening prefix without validation activities."""

from pathlib import Path
import sys
import numpy as np
from fixed_dock.gpu.screen_residual import residual, reorder


def rerank(library, bank, results):
    out = {}
    with np.load(library) as source:
        for key in sorted(source.files):
            if not key.endswith("_geometric"):
                continue
            name = key.removesuffix("_geometric")
            ranking = source[key]
            n = (len(ranking) + 19) // 20
            with (
                np.load(bank / (name + ".npz")) as f,
                np.load(results / (name + ".npz")) as pred,
            ):
                idx = f["ids"]
                np.testing.assert_array_equal(pred["ids"], idx)
                np.testing.assert_array_equal(pred["n"], f["mask"].sum(1))
                attr = f["types"][f["idx"]]
                energy = residual(attr, f["mask"], -pred["energy"].mean(1, dtype=float))
                contact = residual(
                    attr, f["mask"], pred["contacts"].mean(1, dtype=float)
                )
                signals = {
                    "energy": energy,
                    "contact": contact,
                    "both": (energy + contact) / 2,
                }
                out[key] = ranking
                out[name + "_sid"] = source[name + "_sid"]
                for method, z in signals.items():
                    for alone in (False, True):
                        result = ranking.copy()
                        result[:n] = ranking[reorder(n, idx, z, alone=alone)]
                        out[name + "_" + method + ("_alone" if alone else "")] = result
    return out


if __name__ == "__main__":
    library, bank, results, dest = map(Path, sys.argv[1:])
    np.savez_compressed(dest, **rerank(library, bank, results))
