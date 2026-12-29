"""Compare the fitting shortcut with all physical checks on eligible poses.

Keep the held blocks masked. A training proposal repeated under two distinct
exclusions counts twice, once for each model to which it supplies a label.
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.tributary.kit import Training, write, sha
from . import polaris, gloaming
from .samples import require


def describe(values, proxy, verdict):
    active = np.isfinite(values)
    require(
        np.all(verdict[~active] == -1) and np.isin(verdict[active], [0, 1]).all(),
        "Held label visible",
    )
    d = values[active]
    positive = (d <= 2.0) & proxy[active]
    physical = verdict[active] == 1
    require(not (physical & (d > 2.0)).any(), "Impossible valid hit")
    return dict(
        proposals=len(d),
        checked=int(np.sum(d <= 2.001)),
        geometry=int(np.sum(d <= 2.0)),
        proxy=int(positive.sum()),
        valid=int(physical.sum()),
        false_positive=int((positive & ~physical).sum()),
        false_negative=int((physical & ~positive).sum()),
    )


def run(kit, base, out):
    folder = base / "gloaming"
    with Training(kit) as t:
        s, old = polaris.layout(t, base)[:2]
        full, shallow, key = gloaming.labels(base, folder, s, old)
        r = describe(s.d, s.y > 0, full)
        earlier = describe(old.distance, old.common[:, 10] >= 0.75, shallow)
        with open(folder / "checks.jsonl") as stream:
            expected = sum(json.loads(line)["checks"] for line in stream)
        eligible = r["checked"] + earlier["checked"]
        require(0 < expected <= eligible, "Different eligible set")
        print(len(t.ids), expected, r, earlier)
        write(
            out,
            dict(
                code=sha(__file__),
                source=key,
                cases=len(t.ids),
                unique_checks=expected,
                eligible=eligible,
                duplicate_sdf=eligible - expected,
                full=r,
                shorter=earlier,
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
