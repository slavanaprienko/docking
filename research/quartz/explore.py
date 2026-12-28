"""Build the standalone, offline accuracy and time comparison."""

import argparse
import json
from pathlib import Path
from research.tributary.kit import load


def measurements(root):
    timing = load(root / "timing.json")
    folds = load(root / "folds.json")
    metrics = folds["models"]
    if timing["data"] != folds["training"] or set(timing["seconds"]["groups"]) != set(
        metrics
    ):
        raise ValueError("Expected matched training and timing records")
    methods = []
    for name, r in sorted(metrics.items()):
        c = r["cross"]
        h = c["versus_jade"]
        methods.append(
            dict(
                name=name,
                group=c["group"],
                case=c["case"],
                n=c["hits"],
                one=c["within_1"],
                redock=r["redock"]["group"],
                timing={
                    k: {m: v[name][m] for m in ("mean", "median", "p90")}
                    for k, v in timing["seconds"].items()
                },
                delta=h["group_difference"],
                interval=h["interval"],
                rescued=h["gains"],
                lost=h["losses"],
                folds=[a["delta"] for a in c["folds"]],
            )
        )
    return methods


def render(data):
    template = Path(__file__).with_name("chart.html").read_text()
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    if template.count("@@QUARTZ@@") != 1:
        raise ValueError("Missing chart data placeholder")
    return template.replace("@@QUARTZ@@", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--folder", type=Path, default=Path(__file__).with_name("evidence"))
    args = p.parse_args()
    content = render(measurements(args.folder))
    with args.output.open("x", encoding="utf8") as f:
        f.write(content)
