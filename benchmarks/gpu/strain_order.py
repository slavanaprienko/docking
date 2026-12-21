"""Compare strain-aware rankings of the saved rigid and flexible lists."""

from pathlib import Path
import sys
import numpy as np
from fixed_dock.gpu.screen_residual import residual, reorder
from fixed_dock.gpu.strain import flexible_weight


def rank(library, bank, rigid, flex, strain):
    out = {}
    rng = np.random.default_rng(711)
    with np.load(library) as source:
        for key in sorted(source.files):
            if not key.endswith("_geometric"):
                continue
            name = key.removesuffix("_geometric")
            path = name + ".npz"
            ranking = source[key]
            n = (len(ranking) + 19) // 20
            with (
                np.load(bank / path) as f,
                np.load(rigid / path) as a,
                np.load(flex / path) as b,
                np.load(strain / path) as t,
            ):
                idx = f["ids"]
                for z in (a, b, t):
                    np.testing.assert_array_equal(z["ids"], idx)
                attr = f["types"][f["idx"]]

                def score(z, field):
                    sign = -1 if field == "energy" else 1
                    return residual(
                        attr, f["mask"], sign * z[field].mean(1, dtype=float)
                    )

                delta = t["delta"]
                w = flexible_weight(delta)
                perm = rng.permutation(w)
                r, s = [score(z, "contacts") for z in (a, b)]
                u, v = [score(z, "energy") for z in (a, b)]
                signals = dict(
                    rigid=r,
                    flex=s,
                    equal=(r + s) / 2,
                    weighted=(1 - w) * r + w * s,
                    shuffle=(1 - perm) * r + perm * s,
                    penalty=s
                    - np.where(np.isfinite(delta), np.clip(delta / 10, 0, 2), 0),
                    equal_energy=(u + v) / 2,
                    weighted_energy=(1 - w) * u + w * v,
                )
                out[key] = ranking
                out[name + "_sid"] = source[name + "_sid"]
                for method, z in signals.items():
                    result = ranking.copy()
                    result[:n] = ranking[reorder(n, idx, z)]
                    out[name + "_" + method] = result
    return out


if __name__ == "__main__":
    *paths, dest = map(Path, sys.argv[1:])
    np.savez_compressed(dest, **rank(*paths))
