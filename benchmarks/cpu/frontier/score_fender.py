"""Reuse verified scores for byte-identical predictions before rechecking moved poses."""

from pathlib import Path
import json


ROOT = Path("build/frontier")
EXPERIMENT = ROOT / "remote/results/fender-pilot"


if __name__ == "__main__":
    unchanged = changed = 0
    for receipt in EXPERIMENT.glob("*/*/result.json"):
        directory = receipt.parent
        panel, key = directory.parent.name, directory.name
        variants = [directory / "fender-rigid.sdf", directory / "fender.sdf"]
        if not all(path.is_file() for path in variants):
            continue
        baseline = "wide" if panel == "posebusters" else "quay"
        original = ROOT / "final-rankers" / panel / key / f"{baseline}.sdf"
        if not all(path.read_bytes() == original.read_bytes() for path in variants):
            changed += 1
            continue
        if panel == "posex":
            score = json.loads((Path("../trim-final-quay/frozen") / key / "raw.json").read_text())
        else:
            score = json.loads((original.parent / "scores.json").read_text())[baseline]
        (directory / "scores.json").write_text(json.dumps({path.stem: score for path in variants}))
        unchanged += 1
    print("reused", unchanged, "changed", changed, flush=True)
