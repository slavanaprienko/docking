"""Authenticated Headwaters training handoff. No role or manifest override."""

import hashlib
import json
from pathlib import Path
from types import ModuleType

ALLOWLIST = "44310c6ca79cef0a7c73a13e6ed5e746e983c67399538dca2e5ea87fe6d8b288"
PINNED = ("training.zip", "reader.py", "targets.py", "folds.csv")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(path, obj):
    with Path(path).open("x", encoding="utf8") as writer:
        json.dump(obj, writer, indent=2, sort_keys=True, allow_nan=False)
        writer.write("\n")


def load(path):
    return json.loads(Path(path).read_bytes())


def checked(path, fingerprint):
    if path.is_symlink() or not path.is_file() or sha(path) != fingerprint:
        raise ValueError(f"Expected a pinned Headwaters 1.0.0 file at {path}")


def adapter(path, fingerprint):
    # Do not import a module named 'reader' or its .pyc from the search path.
    # Execute only the exact bytes authenticated by the pinned release.
    src = path.read_bytes()
    if hashlib.sha256(src).hexdigest() != fingerprint:
        raise ValueError(f"Unrecognized adapter at {path}")
    module = ModuleType("hw_" + path.stem)
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


class Training:
    def __init__(self, kit):
        self.path = Path(kit)
        lock = self.path / "allowlist.json"
        checked(lock, ALLOWLIST)
        spec = load(lock)
        self.suite = spec["suite"]
        self.files = {k: spec["files"][k]["sha256"] for k in PINNED}
        for k, h in self.files.items():
            checked(self.path / k, h)
        reader = adapter(self.path / "reader.py", self.files["reader.py"])
        self.targets = adapter(self.path / "targets.py", self.files["targets.py"])
        data = reader.PoseData(self.path / "training.zip", kind="training")
        if data.role != "train" or len(data) != spec["files"]["training.zip"]["cases"]:
            raise ValueError("Unexpected role or case count")
        self.data = data
        self.ids = list(data)
        self.folds = [data.fold(self.path / "folds.csv", n) for n in range(1, 6)]
        if sorted(i for _, check in self.folds for i in check) != sorted(self.ids):
            raise ValueError(
                "Expected exactly one held-out prediction per training example"
            )

    def close(self):
        self.data.__exit__()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def inputs(self, case):
        return tuple(
            self.data.read(case, f) for f in ("protein.pdb", "query.sdf", "box.json")
        )

    def provenance(self):
        return dict(
            suite=self.suite,
            role="train",
            files=self.files,
            cases=len(self.ids),
            train_ids_sha256=digest(self.ids),
            folds=[
                dict(
                    fit=len(fit),
                    check=len(check),
                    purge=len(self.ids) - len(fit) - len(check),
                    fit_sha256=digest(fit),
                    check_sha256=digest(check),
                )
                for fit, check in self.folds
            ],
        )
