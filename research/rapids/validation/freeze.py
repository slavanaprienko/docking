"""Export only the single qualified Jade model and its input-only command."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from research.tributary.kit import digest
from research.tributary.validation.freeze import git
from research.tributary.validation.runner import PACKET, WORKERS, TIMEOUT, sha
from .runner import COMMAND

BASE = "research/tributary/validation"
PROTOCOL = "research/rapids/validation"
MODEL = "docking/rapids/jade.json"
FILES = (
    "bin/jade",
    "docking/__init__.py",
    MODEL,
    *(
        "docking/tributary/" + name + ".py"
        for name in (
            "__init__",
            "build",
            "chemistry",
            "sampling",
            "observables",
            "eddy",
            "output",
        )
    ),
    *(
        "docking/tributary/native/" + name + ".hpp"
        for name in ("chemistry", "contacts", "field", "geometry", "minimize", "search")
    ),
    "docking/tributary/native/module.cpp",
    *(
        "docking/rapids/" + name + ".py"
        for name in (
            "__init__",
            "__main__",
            "jade",
            "sounding",
            "brim",
            "cairn",
            "ford",
            "sluice",
            "wick",
        )
    ),
    *(BASE + "/" + name for name in ("infer-linux.lock", "isolated.c", "runner.py")),
    *(PROTOCOL + "/" + name for name in ("launcher.c", "runner.py", "setup.sh")),
)


def hash_map(raw):
    return {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}


def verify_input(raw, decision, training):
    model = json.loads(raw[MODEL])
    candidate = model.pop("candidate")
    src = model["provenance"]
    if (
        model["format"] != "jade/1"
        or digest(model) != candidate
        or candidate != training["candidate"]
        or training["sha256"] != hash_map(raw)[MODEL]
        or not model["decision"] == training["decision"] == digest(decision)
        or decision["improvement"] < 0.05
        or src["scope"] != "complete"
        or src["role"] != "train"
        or src["fit_ids"] != training["training"]["train_ids_sha256"]
        or src["files"] != training["training"]["files"]
        or src["cases"] != 4469
        or src["suite"] != training["training"]["suite"]
        or len(model["score"]) != 373
        or len(model["force"]) != 306
        or model["search"] != decision["search"]
        or model["policy"] != decision["policy"]
        or model["hydrogens"] != decision["hydrogens"]
    ):
        raise ValueError("Different model or unqualified training result")
    return candidate, model


def archive(directory, revision):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()

    def read(name):
        return git("show", f"{commit}:{name}")

    raw = {name: read(name) for name in sorted(FILES)}
    for name in ("runner.py", "freeze.py", "setup.sh", "launcher.c"):
        if read(PROTOCOL + "/" + name) != Path(__file__).with_name(name).read_bytes():
            raise ValueError("Use the evaluation code from the frozen revision")
    decision = json.loads(read("research/rapids/evidence/selection.json"))
    training = json.loads(read("research/rapids/evidence/training.json"))
    record = json.loads(read("research/rapids/evidence/folds.json"))
    replay = json.loads(read("research/rapids/evidence/parity.json"))
    candidate, model = verify_input(raw, decision, training)
    change = record["paired"]["cross"]["rank to " + decision["comparison"]]
    if (
        digest(record) != decision["scorecard"]
        or digest(replay) != decision["parity"]
        or record["evidence"][decision["comparison"]]["entry"] != replay["candidate"]
        or abs(change["group_difference"] - decision["improvement"]) > 1.0e-10
    ):
        raise ValueError("Wrong decision record")
    sources = {
        **training["code"],
        **{
            "docking/tributary/" + k: v
            for k, v in training["environment"]["source"].items()
        },
    }
    for path, check in sources.items():
        if hashlib.sha256(read(path)).hexdigest() != check:
            raise ValueError(f"Changed fit or inference source {path}")
    directory.mkdir(parents=True, exist_ok=False)
    tar = directory / "jade.tar"
    with tarfile.open(tar, "x", format=tarfile.USTAR_FORMAT) as out:
        for name, b in raw.items():
            info = tarfile.TarInfo(name)
            info.size = len(b)
            info.mode = 0o755 if name == "bin/jade" else 0o644
            out.addfile(info, io.BytesIO(b))
    metadata = dict(
        role="validation",
        candidate=candidate,
        suite=model["provenance"]["suite"],
        commit=commit,
        archive_sha256=sha(tar),
        search=model["search"],
        packet=PACKET,
        workers=WORKERS,
        timeout=TIMEOUT,
        command=COMMAND,
        decision=digest(decision),
        files=hash_map(raw),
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
