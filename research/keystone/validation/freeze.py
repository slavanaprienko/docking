"""Export just the qualified box-only Truss runtime from a clean commit."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

from research.tributary.kit import digest, sha
from research.tributary.validation.freeze import git
from research.tributary.validation.runner import PACKET, WORKERS, TIMEOUT
from research.rapids.validation.freeze import FILES as BASE_FILES
from .runner import COMMAND

HERE = "research/keystone/validation"
EVIDENCE = "research/keystone/evidence"
MODEL = "docking/keystone/truss.json"
RUNTIME = (
    *(
        x
        for x in BASE_FILES
        if x.startswith(("docking/", "research/tributary/"))
        and x
        not in (
            "docking/rapids/jade.py",
            "docking/rapids/jade.json",
            "docking/rapids/__main__.py",
        )
    ),
    *(
        "docking/keystone/" + k + ".py"
        for k in (
            "__init__",
            "build",
            "truss",
            "graft",
            "studio",
            "canopy",
            "origami",
            "folio",
            "sites",
            "skin",
            "trellis",
            "dovetail",
            "resonance",
            "filament",
        )
    ),
    *("docking/keystone/" + k + ".cpp" for k in ("key", "skin", "trellis")),
)
FILES = (
    *RUNTIME,
    MODEL,
    "bin/truss",
    *(HERE + "/" + k for k in ("launcher.c", "runner.py", "setup.sh")),
)
POLICY = dict(
    primary="cross",
    measure="group",
    min_rate=0.55,
    require_gain_over="jade",
    max_redock_loss=0.02,
    validation_uses=1,
    release_after_validation_only=True,
)
COUNT = {"energy": 609, "force": 306, "selector": 84}


def check(raw, train, decision, physical, replay, kernels):
    data = train["training"]
    scoring = decision["scores"]["truss"]
    result = scoring["results"]["truss"]
    c = result["cross"]
    model = json.loads(raw[MODEL])
    if not (
        train["sha256"] == hashlib.sha256(raw[MODEL]).hexdigest()
        and digest(model) == train["candidate"]
        and data == decision["train"] == physical["data"] == replay["data"]
        and data["role"] == "train"
        and data["cases"] == 4469
        and train["decision"] == digest(decision)
        and scoring["score"] == digest(physical)
        and scoring["poses"]
        == physical["input"]
        == train["lineage"]["truss/manifest.json"]
        and result["qualifies"]
        and result["parameters"] == 999
        and c["cases"] == 3521
        and c["groups"] == 92
        and c["group"] >= 0.63
        and c["hits"] >= 1972
        and c["within_1"] >= 760
        and c["versus_jade"]["interval"][0] > 0
        and sum(p["delta"] > 0 for p in c["folds"]) >= 4
        and result["redock"]["versus_jade"]["group_difference"] >= -0.02
        and {k: len(v) for k, v in model.items()} == train["coefficients"] == COUNT
    ):
        raise ValueError("Wrong fit or unqualified training assessment")
    for task in ("cross", "redock"):
        for k, v in physical["metrics"]["truss"][task].items():
            if result[task][k] != v:
                raise ValueError("Contradictory training results")
    if any(
        type(value) not in (float, int) or not math.isfinite(value)
        for values in model.values()
        for value in (values.values() if isinstance(values, dict) else values)
    ):
        raise ValueError("Nonfinite or nonscalar fitted value")
    if (
        replay["replayed"] != 500
        or replay["threads"] != 1
        or replay["inputs"]["truss"]["pool"] != scoring["poses"]
        or replay["seconds"]["random"]["truss"]["n"] != 160
        or replay["seconds"]["groups"]["truss"]["n"] != 92
    ):
        raise ValueError("Missing training-fold replay")
    for name in RUNTIME:
        if kernels[name] != hashlib.sha256(raw[name]).hexdigest():
            raise ValueError(f"Inference source differs from training worker: {name}")


def pack(path, raw):
    with tarfile.open(path, "x", format=tarfile.USTAR_FORMAT) as tar:
        for name, b in sorted(raw.items()):
            info = tarfile.TarInfo(name)
            info.size = len(b)
            info.mode = 0o755 if name == "bin/truss" else 0o644
            tar.addfile(info, io.BytesIO(b))


def archive(directory, revision):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()

    def read(name):
        return git("show", f"{commit}:{name}")

    def evidence(stem):
        return json.loads(read(EVIDENCE + "/" + stem + ".json"))

    for k in ("freeze.py", "runner.py", "setup.sh", "launcher.c"):
        if read(HERE + "/" + k) != Path(__file__).with_name(k).read_bytes():
            raise ValueError("Use the evaluation scripts from the frozen commit")
    raw = {name: read(name) for name in sorted(FILES)}
    train = evidence("training")
    decision = evidence("decision")
    replay = evidence("replay")
    kernels = evidence("source")
    check(raw, train, decision, evidence("physical"), replay, kernels)
    for key, fp in train["code"].items():
        if hashlib.sha256(read(key.replace(".", "/") + ".py")).hexdigest() != fp:
            raise ValueError("Changed training code")
    for script, h in (
        ("freeze_fit", train["source"]),
        ("clock", replay["source"]),
        ("census", decision["source"]),
    ):
        if hashlib.sha256(read("research/keystone/" + script + ".py")).hexdigest() != h:
            raise ValueError("Different fit, replay, or scoring script")
    directory.mkdir(parents=True, exist_ok=False)
    archive = directory / "truss.tar"
    pack(archive, raw)
    meta = dict(
        role="validation",
        candidate=train["candidate"],
        suite=train["training"]["suite"],
        commit=commit,
        archive_sha256=sha(archive),
        packet=PACKET,
        workers=WORKERS,
        timeout=TIMEOUT,
        command=COMMAND,
        decision=digest(decision),
        replay=digest(replay),
        policy=POLICY,
        files={name: hashlib.sha256(b).hexdigest() for name, b in raw.items()},
    )
    (directory / "freeze.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2) + "\n"
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--revision", default="HEAD")
    print(archive(**vars(p.parse_args()))["archive_sha256"])
