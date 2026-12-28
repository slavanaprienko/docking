"""Archive the tracked runtime of a specific Git revision with no other models or datasets."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

from .runner import MODELS, PACKET, WORKERS, TIMEOUT, invocation, sha

CORE = "docking/tributary"
PROTOCOL = "research/tributary/validation"
FILES = (
    "bin/docking",
    "docking/__init__.py",
    "docking/cli.py",
    *(
        f"{CORE}/{name}.py"
        for name in (
            "__init__",
            "build",
            "chemistry",
            "cli",
            "eddy",
            "engine",
            "forest",
            "observables",
            "output",
            "sampling",
        )
    ),
    *(
        f"{CORE}/native/{name}.hpp"
        for name in ("chemistry", "contacts", "field", "geometry", "minimize", "search")
    ),
    f"{CORE}/native/module.cpp",
    *(f"{CORE}/models/{name}.json" for name in ("recipe", "canopy", "flint", "eddy")),
    *(
        f"{PROTOCOL}/{name}"
        for name in ("infer-linux.lock", "isolated.c", "runner.py", "setup.sh")
    ),
)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=Path(__file__).resolve().parents[3]
    )


def archive(directory, revision):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    raw = {name: git("show", f"{commit}:{name}") for name in sorted(FILES)}
    if (
        raw[f"{PROTOCOL}/runner.py"]
        != Path(__file__).with_name("runner.py").read_bytes()
    ):
        raise ValueError("Use the runner from the declared revision")
    recipe = json.loads(raw[f"{CORE}/models/recipe.json"])
    if recipe["provenance"]["role"] != "train" or "fold" in recipe["provenance"]:
        raise ValueError("Only the full training fit can go to validation")
    for model, expected in recipe["sha256"].items():
        if hashlib.sha256(raw[f"{CORE}/models/{model}"]).hexdigest() != expected:
            raise ValueError("Committed weights have changed")
    directory.mkdir(parents=True, exist_ok=False)
    tar = directory / "tributary.tar"
    with tarfile.open(tar, "x", format=tarfile.USTAR_FORMAT) as out:
        for name, data in raw.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if name == "bin/docking" else 0o644
            out.addfile(info, io.BytesIO(data))
    metadata = dict(
        role="validation",
        candidate=recipe["candidate"],
        suite=recipe["provenance"]["suite"],
        commit=commit,
        archive_sha256=sha(tar),
        search=recipe["search"],
        packet=PACKET,
        workers=WORKERS,
        timeout=TIMEOUT,
        commands={m: invocation(m) for m in MODELS},
        files={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
    )
    (directory / "freeze.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n"
    )
    return metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--revision", default="HEAD")
    a = p.parse_args()
    print(archive(a.out, a.revision)["archive_sha256"])
