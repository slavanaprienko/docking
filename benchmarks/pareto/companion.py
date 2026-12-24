"""Restore occupied-pocket markers for the two Astex companion studies."""
import argparse
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
from tempfile import TemporaryDirectory

from .stage import sha
from .study import read, require

EXTRA = {"astex-reverse": 488, "redocking": 352, "astex-sites": 16}


def marker_molecules(benchmark, archives):
    """Read only the independently bound molecule named in each roster."""
    sys.path.insert(0, str(benchmark.resolve()))
    from docking_benchmarks.original.astex import marker_molecule, native_ligand
    from docking_benchmarks.original.common import source_hash
    from docking_benchmarks.sites import roster

    groups = {}
    for row in read(benchmark / "datasets/companions/astex-reverse/roster.csv"):
        groups.setdefault(row["group"].lower(), []).append(row["target"])
    path = archives / "astex_diverse_set.tar.gz"
    source_hash(path, path.name)
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if len(parts) == 3 and parts[0] == "astex_diverse_set" and parts[2] == "ligand.mol":
                targets = groups.pop(parts[1], ())
                if targets:
                    ligand = native_ligand(tar.extractfile(member).read())
                    for target in targets:
                        yield "astex-reverse", target, ligand
    require(not groups, "Missing native receptor markers")
    selected = {row["target"]: row["selected"] for row in roster(benchmark / "datasets")}
    path = archives / "astex_non_native_set.tar.gz"
    source_hash(path, path.name)
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            if len(parts) != 4 or parts[0] != "astex_non_native_set":
                continue
            key = parts[1].upper() + "_" + parts[2].upper()
            if selected.get(key) == parts[3]:
                del selected[key]
                yield "astex-sites", key, marker_molecule(tar.extractfile(member).read())
    require(not selected, "Missing alternate markers")


def stage(benchmark, archives, inputs, out):
    from rdkit import Chem
    from docking.site import site_box

    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "markers"
        for panel, key, ligand in marker_molecules(benchmark, archives):
            name = f"{panel}/{key}.sdf"
            require(name not in manifest, f"Duplicate marker {name}")
            path = folder / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(Chem.MolToMolBlock(ligand) + "$$$$\n")
            expected = json.loads((inputs / panel / "inputs" / key / "box.json").read_text())
            require(all(abs(x-y) < 1e-7 for a, b in zip(site_box(path), expected, strict=True)
                        for x, y in zip(a, b, strict=True)), f"Box mismatch {name}")
            manifest[name] = sha(path)
        require(len(manifest) == 504, "Expected all 504 reference markers")
        (folder / "sha256.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        folder.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path)
    p.add_argument("archives", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    stage(args.benchmark, args.archives, args.inputs, args.out)


if __name__ == "__main__":
    main()
