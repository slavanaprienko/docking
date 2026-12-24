"""Restore verified site markers beside the independent benchmark's box-only inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

PANELS = ("astex", "posex", "posebusters", "wierbowski", "tide",
          "posex-added", "wierbowski-added", "tide-added")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def marker_root(base, panel):
    if panel == "posex":
        return base / "build/posex-original"
    if panel == "tide":
        return base / "build/tide"
    if panel.endswith("-added"):
        return base / "build/expanded" / panel.removesuffix("-added")
    return base / "work" / (panel + "-inputs")


def stage(base, inputs, markers, *, sources=None, repairs=None):
    """Keep the comparison inputs immutable. Copy only registered, matching SDFs."""
    sys.path.insert(0, str(base))
    from docking_benchmarks.evaluate import validate_roster
    from docking_benchmarks.fingerprints import hashes

    if markers.exists():
        raise FileExistsError(markers)
    markers.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=markers.parent) as tmp:
        target = Path(tmp) / "markers"
        manifest = {}
        for panel in PANELS:
            root = inputs / panel
            keys = validate_roster(root, panel)
            site = sources[panel] if sources and panel in sources else marker_root(base, panel)
            expected = hashes(panel)
            fixed = hashes("repairs") if panel in ("astex", "wierbowski-added") else {}
            fixdir = repairs or base / "work" / ("repairs-" + panel) / "inference"
            count = 0
            for row in keys:
                if row["status"] != "included":
                    raise ValueError("Use the repaired comparison inputs")
                name = row["target"]
                ref = f"inputs/{name}/site.sdf"
                if ref not in fixed and ref not in expected:
                    continue
                src = (fixdir if ref in fixed else site) / ref
                signature = sha(src)
                if signature != fixed.get(ref, expected.get(ref)):
                    raise ValueError(f"Wrong site file for {panel}/{name}")
                relative = f"{panel}/{name}.sdf"
                (target / panel).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target / relative)
                manifest[relative] = signature
                count += 1
            print(f"{panel}: {count} site markers, {len(keys)-count} boxes")
        (target / "sha256.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        target.rename(markers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path, help="docking-benchmarks checkout after benchmark.sh prepare main")
    p.add_argument("markers", type=Path)
    args = p.parse_args()
    base = args.benchmark.resolve()
    stage(base, base / "work/inputs", args.markers.resolve())


if __name__ == "__main__":
    main()
