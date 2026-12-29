"""Re-serialize the archived training controls with the pinned scorer writer.

RDKit 2024.09.1 sometimes writes an explicit valence where 2024.09.6
leaves the field implicit. Never interchange the two byte digests.
"""

from pathlib import Path
import argparse
from hashlib import sha256
import numpy as np
from rdkit import rdBase
from research.tributary.kit import Training, load, sha, write, digest
from docking.tributary.output import as_sdf


def run(kit, folder, source, out):
    ctrl = load(folder / "control.json")
    with Training(kit) as t:
        if ctrl["data"] != t.provenance():
            raise ValueError("Unexpected controls")
        if rdBase.rdkitVersion == "2024.09.6":
            from .samples import read

            s = read(t, source)
            if digest(s.certificate) != ctrl["cache"]:
                raise ValueError("Wrong source")
            xyz = [s.coords(j)[-1] for j in s.check]
            with out.open("xb") as file:
                np.savez(
                    file,
                    xyz=np.concatenate(xyz),
                    offset=np.r_[0, np.cumsum([len(x) for x in xyz])],
                )
            return
        if rdBase.rdkitVersion != "2024.09.1":
            raise ValueError("Use one pinned environment")
        with np.load(source, allow_pickle=False) as f:
            points = f["xyz"]
            cut = f["offset"]
        if len(cut) != len(t.ids) + 1 or cut[-1] != len(points):
            raise ValueError("Incomplete reference")
        results = []
        for key, left, right in zip(t.ids, cut[:-1], cut[1:], strict=True):
            mol, _ = t.targets.molecule(t.inputs(key)[1])
            results.append(
                sha256(
                    as_sdf(mol, points[left:right], engine="keystone").encode()
                ).hexdigest()
            )
        write(
            out,
            dict(
                control=digest(ctrl),
                expected=results,
                poses=sha(source),
                source=sha(__file__),
            ),
        )
        print(
            "Writer differences",
            sum(a != b for a, b in zip(results, ctrl["expected"], strict=True)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "folder", "source", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
