"""Freeze the selected and replayed Saros runtime before opening validation."""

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
from research.keystone.validation.freeze import RUNTIME as BASE
from .runner import COMMAND

HERE = "research/armillary/validation"
EVIDENCE = "research/armillary/evidence"
MODEL = "docking/saros/model.json"
RUNTIME = (
    *BASE,
    "bin/saros",
    *(
        "docking/saros/" + k
        for k in (
            "build.py",
            "__init__.py",
            "model.py",
            "starts.py",
            "support.py",
            "response.py",
            "rings.py",
            "assembly.py",
            "libration.py",
            "libration.cpp",
            "sundog.cpp",
        )
    ),
)
ENVIRONMENT = HERE + "/infer-linux.lock"
FILES = (
    ENVIRONMENT,
    *RUNTIME,
    MODEL,
    *(HERE + "/" + k for k in ("launcher.c", "runner.py", "setup.sh")),
)
POLICY = dict(
    primary="cross",
    measure="group",
    min_rate=0.55,
    require_gain_over="truss",
    max_redock_loss=0.02,
    validation_uses=1,
    release_after_validation_only=True,
)
COUNT = {"base": 999, "motion": 1944, "balance": 330, "smooth": 358, "kepler": 358}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fitted(obj):
    if isinstance(obj, dict):
        return sum(map(fitted, obj.values()))
    if isinstance(obj, list):
        return sum(map(fitted, obj))
    require(type(obj) in (float, int) and math.isfinite(obj), "Unexpected fitted value")
    return 1


def check(raw, training, decision, replay, source):
    # The replay uses SciPy for triangular solves, softmax and log-sum-exp.
    # Preserve the historical Truss manifest and bind the new worker to
    # exactly the five wheels used on the replay host.
    require(
        hashlib.sha256(raw[ENVIRONMENT]).hexdigest()
        == "dc5e636790882d9e0ae67fbcc9406ebb2b5c58f5f3a29fdc51e922af8477fd6f",
        "Different Linux inference dependencies",
    )
    w = json.loads(raw[MODEL])
    chosen = decision["selected"]
    data = training["training"]
    require(
        data == decision["training"]
        and data["role"] == "train"
        and data["cases"] == 4469
        and len(data["folds"]) == 5
        and decision["stage"] == "replay"
        and chosen
        and decision["qualified"]
        and chosen == decision["qualified"][0]
        and training["selected"] == chosen
        and training["selection"] == digest(decision)
        and chosen["kind"] == "prediction"
        and chosen["gate"]
        and chosen["cross_valid"] >= 2240
        and chosen["cross_within_1"] >= 972
        and chosen["cross_folds_up"] >= 4
        and chosen["cross_group_pct"] >= 67.25,
        "Missing or unqualified candidate",
    )
    require(
        training["sha256"] == hashlib.sha256(raw[MODEL]).hexdigest()
        and digest(w) == training["candidate"]
        and {k: fitted(v) for k, v in w.items()} == COUNT == training["coefficients"]
        and sum(COUNT.values()) == chosen["coefficients"] == training["total"] <= 4096,
        "Different fitted values",
    )
    require(
        training["replay"] == digest(replay)
        and not replay["smoke"]
        and replay["threads"] == 1
        and replay["replayed"] == 4719
        and replay["cases"] == 4469
        and replay["comparisons"] == 250
        and replay["timings"]["random"]["n"] == 160
        and replay["timings"]["groups"]["n"] == 92,
        "Missing fresh prediction checks",
    )
    require(
        set(source) == {*RUNTIME, "bin/truss"}
        and all(
            source[name] == hashlib.sha256(raw[name]).hexdigest() for name in RUNTIME
        ),
        "Different inference source",
    )


def pack(path, files):
    with tarfile.open(path, "x", format=tarfile.USTAR_FORMAT) as out:
        for name, content in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            member.mode = 0o755 if name.startswith("bin/") else 0o644
            out.addfile(member, io.BytesIO(content))


def archive(directory, revision):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()

    def read(name):
        return git("show", f"{commit}:{name}")

    def evidence(stem):
        return json.loads(read(EVIDENCE + "/" + stem + ".json"))

    for file in ("freeze.py", "launcher.c", "runner.py", "setup.sh", "infer-linux.lock"):
        require(
            read(HERE + "/" + file) == Path(__file__).with_name(file).read_bytes(),
            "Use evaluation sources from the frozen commit",
        )
    raw = {name: read(name) for name in FILES}
    training = evidence("training")
    replay = evidence("replay")
    decision = evidence("selection")
    check(raw, training, decision, replay, evidence("source"))
    code = {
        **training["code"],
        "research.armillary.pennant": decision["source"],
        "research.armillary.verify": decision["criteria"],
        "research.armillary.astrometry": replay["source"],
        "research.armillary.fit_saros": training["source"],
    }
    for module, checksum in code.items():
        require(
            hashlib.sha256(read(module.replace(".", "/") + ".py")).hexdigest()
            == checksum,
            "Training or assessment code changed",
        )
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "saros.tar"
    pack(path, raw)
    meta = dict(
        role="validation",
        candidate=training["candidate"],
        suite=training["training"]["suite"],
        commit=commit,
        archive_sha256=sha(path),
        packet=PACKET,
        workers=WORKERS,
        timeout=TIMEOUT,
        command=COMMAND,
        decision=digest(decision),
        replay=digest(replay),
        policy=POLICY,
        files={k: hashlib.sha256(b).hexdigest() for k, b in raw.items()},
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
