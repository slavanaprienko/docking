"""Contrast forward and reversed 0.25 angstrom translation gradients."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .check_panel import HERE, read, difference

NAMES = ["base", "plain", "reverse_plain", "shift", "reverse_shift"]


def predict(weights, archive, features, pockets, out):
    import torch
    from fixed_dock.gpu.shift import Shift, translation_gradient

    torch.set_num_threads(2)
    out.mkdir(exist_ok=True)
    models = []
    for label in ("plain", "shift"):
        model = Shift()
        model.load_state_dict(
            torch.load(weights / (label + ".pt"), map_location="cpu", weights_only=True)
        )
        models.append(model.eval().requires_grad_(False))
    for k, r in read(HERE / "extension_paired.csv", "case").items():
        if r["prepared"] == "0":
            continue
        with (
            np.load(features / (k + ".npz")) as row,
            np.load(archive / (k + ".npz")) as d,
        ):
            pose = int(d["ix"][0])
            p = np.load(pockets / (k + ".npy"))
            steps = []
            for model in models:
                g = translation_gradient(model, row, p, pose)
                step = 0.25 * g / max(np.linalg.norm(g), 1e-8)
                steps.extend([step, -step])
            np.savez(
                out / (k + ".npz"),
                names=d["names"],
                x=d["x"][pose] + np.array(steps)[:, None, :],
            )


def collect(baseline, updates):
    rows = []
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            rows.append([k, *(["", 0] * 5)])
            continue
        first = int(r["mix"].split()[0])
        original = json.loads((baseline / (k + ".json")).read_text())[first]
        results = [original, *json.loads((updates / (k + ".json")).read_text())]
        if len(results) != 5 or any(
            not np.isfinite(d) or (d < 2 and valid is None) for d, valid, _ in results
        ):
            raise ValueError(k)
        rows.append(
            [k, *[v for d, valid, _ in results for v in [d, int(d < 2 and valid)]]]
        )
    with (HERE / "shift_step.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", *[n + s for n in NAMES for s in ("_rms", "_hit")]])
        w.writerows(rows)


def check():
    data = read(HERE / "shift_step.csv", "case")
    cases = read(HERE / "extension_paired.csv", "case")
    base = read(HERE / "contrast_replay.csv", "case")
    if data.keys() != cases.keys():
        raise ValueError("Missing cases")
    for k, r in data.items():
        if r["base_hit"] != base[k]["mix1"]:
            raise ValueError(k)
        for name in NAMES:
            d = float(r[name + "_rms"] or "inf")
            if (
                int(r[name + "_hit"]) not in (0, 1)
                or (d >= 2 and int(r[name + "_hit"]))
                or np.isfinite(d) != bool(int(cases[k]["prepared"]))
                or d < 0
            ):
                raise ValueError(k)
            if cases[k]["prepared"] == "1" and abs(d - float(r["base_rms"])) > 0.25001:
                raise ValueError("Movement bound")
    for panel in ("cross", "self"):
        keys = [k for k in cases if k.startswith(panel + "-")]
        groups = [cases[k]["cluster"] for k in keys]
        hits = {n: np.array([int(data[k][n + "_hit"]) for k in keys]) for n in NAMES}
        rms = {
            n: np.array([float(data[k][n + "_rms"] or "inf") for k in keys])
            for n in NAMES
        }
        print(panel, len(keys))
        for name in NAMES:
            x, y = hits[name], hits["base"]
            print(
                name,
                "geometry",
                sum(rms[name] < 2),
                "joint",
                sum(x),
                "wins/losses",
                sum(x > y),
                sum(x < y),
                difference(x, y, groups),
            )
            if name in ("shift", "plain"):
                print(
                    "closer than reverse",
                    sum(rms[name] < rms["reverse_" + name]),
                    "closer than original",
                    sum(rms[name] < rms["base"]),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predict", nargs=5, type=Path)
    p.add_argument("--collect", nargs=2, type=Path)
    args = p.parse_args()
    if args.predict:
        predict(*args.predict)
    else:
        if args.collect:
            collect(*args.collect)
        check()
