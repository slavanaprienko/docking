"""Prepare, label, or fit one registered pose refinement development fold."""

import argparse
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from . import CHOICE_MODES, inputs


def _settings(package, kind, manifest):
    here = Path(__file__).parent
    training = "choice_fit.py" if kind == "choice" else "rigid_rows.py"
    recipe = ("__init__.py", "__main__.py", "inputs.py", "sampling.py", training)
    source = {f"recipe/{name}": inputs.digest(here / name) for name in recipe}
    for name in ("benchmarks.run", "fixed_dock.inputs", "benchmarks.pose_ranking.dataset"):
        module = import_module(name)
        source[name] = inputs.digest(Path(module.__file__))
    if kind == "choice":
        names = ("choice._environment", "choice._site_geometry", "choice._site_inputs")
    else:
        names = ("rigid._inputs", "rigid._native", "rigid._twist", "rigid._map", "rigid._models")
        source["recipe/_mlx_fit.py"] = inputs.digest(Path(__file__).with_name("_mlx_fit.py"))
    for name in names:
        module = import_module(package + "." + name)
        source[name] = inputs.digest(Path(module.__file__))
    env = {}
    packages = ["numpy", "scipy", "gemmi", "rdkit", "lightgbm" if kind == "choice" else "mlx"]
    if kind == "rigid":
        packages.append("mlx-metal")
    for name in packages:
        try:
            env[name] = version(name)
        except PackageNotFoundError:
            if name != "mlx-metal":
                raise
    return {"manifest": manifest, "sources": source, "environment": env}


def _rigid_modules(package):
    mapping = {"map": "_map", "models": "_models", "inputs": "_inputs",
               "native": "_native", "twist": "_twist"}
    return SimpleNamespace(**{key: import_module(f"{package}.rigid.{name}")
                              for key, name in mapping.items()})


def _update_digest(h, arrays):
    for array in arrays:
        value = np.asarray(array)
        little = value.astype(value.dtype.newbyteorder("<"), copy=False)
        h.update(str(little.dtype).encode())
        h.update(np.asarray(little.shape, dtype="<i8").tobytes())
        h.update(little.tobytes(order="C"))


def _write(output, name, payload, receipt):
    output.mkdir(parents=True, exist_ok=True)
    target = output / name
    note = target.with_suffix(".json")
    if target.exists() or note.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=output) as directory:
        model = Path(directory) / name
        if isinstance(payload, str):
            model.write_text(payload, encoding="utf-8")
        else:
            np.savez_compressed(model, **payload)
        temp_note = model.with_suffix(".json")
        inputs.save(temp_note, {**receipt, "model": inputs.digest(model)})
        target.hardlink_to(model)
        note.hardlink_to(temp_note)


def _choice(args, rows, manifest):
    from . import choice_fit

    evidence = _settings(args.refine_package, "choice", manifest)
    env = import_module(args.refine_package + ".choice._environment")
    samples, cases = [], {}
    h = sha256()
    for row in rows:
        case = inputs.load_case(args.data_root, row, manifest)
        loaded = choice_fit.sample(case, inputs.graph(case), env, args.mode)
        if loaded is None:
            raise ValueError(f"Training case has no usable site competitions: {case.key}")
        _update_digest(h, loaded)
        samples.append((row, *loaded))
        cases[case.key] = case.receipt
    model, receipt = choice_fit.fit(samples, rows, env, args.fold, args.mode)
    receipt["inputs"] = {**evidence, "samples_sha256": h.hexdigest(), "cases": cases}
    _write(args.output, f"{args.mode}-{args.fold}.txt", model, receipt)


def _rigid(args, rows, manifest):
    from . import _mlx_fit, rigid_rows

    evidence = _settings(args.refine_package, "rigid", manifest)
    modules = _rigid_modules(args.refine_package)
    native = modules.native.library(args.library)
    native_path = Path(native._name)
    evidence["native_library_sha256"] = inputs.digest(native_path)
    data, audits, cases = [], [], {}
    h = sha256()
    for row in rows:
        case = inputs.load_case(args.data_root, row, manifest)
        labels, receipt = inputs.load_labels(case, args.labels)
        arrays, audit = rigid_rows.sample(case, inputs.graph(case), labels, modules, args.library)
        _update_digest(h, (arrays[key] for key in sorted(arrays)))
        data.append(dict(key=case.key, component=row["component_id"], **arrays))
        audits.append(audit)
        cases[case.key] = {"case": case.receipt, "label_sha256": receipt["sha256"],
                           "label_rdkit": receipt["rdkit"]}
    scales = rigid_rows.weights(data)
    shape = args.mode == "shape"
    model, trace, disparity = _mlx_fit.train(data, scales, args.fold, shape, modules)
    if inputs.digest(native_path) != evidence["native_library_sha256"]:
        raise ValueError("Native rigid library changed during training")
    receipt = {"signature": {**evidence, "samples_sha256": h.hexdigest(), "cases": cases},
               "fold": args.fold, "shape": shape, "train_keys": sorted(scales), "trace": trace,
               "parity": disparity, "sampling": audits}
    _write(args.output, f"{args.mode}-{args.fold}.npz", model, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text, *, cases=False):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--manifest", type=Path, default=Path("benchmarks/pose_ranking/development.json"))
        sub.add_argument("--fold", type=int, choices=range(5), required=True)
        sub.add_argument("--data-root", type=Path, required=True)
        if cases:
            sub.add_argument("--case", action="append", default=[])
        return sub

    prep = command("prepare", "Generate prepared inputs and frozen native pools", cases=True)
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--binary", type=Path, required=True)
    labels = command("labels", "Recompute fixed-frame RMSD on the selected training cases", cases=True)
    labels.add_argument("--output", type=Path, required=True)
    choice = command("choice", "Fit one choice model")
    choice.add_argument("--mode", choices=CHOICE_MODES, default="true")
    rigid = command("rigid", "Fit one rigid model")
    rigid.add_argument("--mode", choices=("full", "shape"), default="full")
    rigid.add_argument("--labels", type=Path, required=True)
    rigid.add_argument("--library", type=Path)
    for sub in (choice, rigid):
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--refine-package", default="fixed_dock.refine")
    args = parser.parse_args()
    manifest = inputs.digest(args.manifest)
    rows = inputs.fold_rows(args.manifest, args.fold, getattr(args, "case", ()))
    if args.command == "prepare":
        for row in rows:
            inputs.prepare_case(row, args.source, args.binary, args.data_root, manifest)
    elif args.command == "labels":
        for row in rows:
            inputs.write_labels(inputs.load_case(args.data_root, row, manifest), args.output)
    elif args.command == "choice":
        _choice(args, rows, manifest)
    else:
        _rigid(args, rows, manifest)


if __name__ == "__main__":
    main()
