"""Verify pose 24 as a shared anchor, then pack only additional training poses."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

CHANNELS = ("scalar", "pos", "err", "rms")


def bucket(meta, base, rows):
    if len(rows) != len(meta):
        raise ValueError("Mismatched case count")
    counts = np.zeros(len(meta), np.int32)
    for i, row in enumerate(rows):
        if meta[i, 0] != 0:
            if row is not None:
                raise ValueError("Unexpected validation row")
            continue
        if row is None or set(row) != set(CHANNELS) or not len(row["rms"]):
            raise ValueError("Expected an anchor and optional additions")
        n = meta[i, 2]
        counts[i] = len(row["rms"]) - 1
        for col, a in row.items():
            reference = base[col][i, 23]
            if col != "rms":
                reference = reference[:n]
            if (
                a.shape != (counts[i] + 1, *reference.shape)
                or a.dtype != base[col].dtype
                or not np.isfinite(a).all()
                or not np.array_equal(a[0], reference)
            ):
                raise ValueError(f"Invalid {col} or anchor mismatch at row {i}")
    out = {
        k: np.zeros((len(rows), counts.max(), *base[k].shape[2:]), dtype=base[k].dtype)
        for k in CHANNELS
    }
    for i, m in enumerate(counts):
        if m:
            for k in CHANNELS:
                if k == "rms":
                    out[k][i, :m] = rows[i][k][1:]
                else:
                    out[k][i, :m, : meta[i, 2]] = rows[i][k][1:]
    return dict(counts=counts, **out)


def pack(root):
    dest = root / "extra"
    dest.mkdir()
    manifest = []
    for f in sorted((root / "bank").glob("b*.json")):
        with np.load(f.with_suffix(".npz")) as z:
            base = dict(z)
        rows = []
        for (case, _), meta in zip(
            json.loads(f.read_text()), base["meta"], strict=True
        ):
            if meta[0]:
                rows.append(None)
            else:
                with np.load(root / "rows" / (case + ".npz")) as row:
                    rows.append(dict(row))
        payload = bucket(base["meta"], base, rows)
        target = dest / f.with_suffix(".npz").name
        np.savez_compressed(target, **payload)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.append(f"{digest}  {target.name}\n")
    (dest / "manifest").write_text("".join(manifest))


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
