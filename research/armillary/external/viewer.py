"""Build an offline comparison of CPU pose recovery, uncertainty and timing."""

import argparse
import json
from pathlib import Path

from research.tributary.kit import load
from research.tributary.verify import check
from .. import hosts, receipt, release
from . import stats, tables

HERE = Path(__file__).resolve().parent
FOLDER = receipt.FOLDER


def results():
    frozen = receipt.fitted(FOLDER)
    held, gate = receipt.validation(FOLDER, frozen)
    check(gate["eligible"], "validation eligibility")
    record = release.registered(FOLDER, frozen, held)
    builds = load(FOLDER / "hosts.json")
    hosts.confirm(builds)
    stats.verify(FOLDER, frozen, record["result"]["measured"])
    study = load(FOLDER / "external.json")
    tables.grid(study, "brief")
    heads = [record, *(load(p / "release/report.json") for p in tables.CONTROLS)]
    panels = []
    for task, title in tables.TEST.items():
        ref = record["result"]["tasks"][task]
        records = []
        for name, doc in zip(stats.LABELS[:3], heads, strict=True):
            m = doc["result"]["tasks"][task]
            clock = doc["timing_seconds"][task]
            check(all(m[k] == ref[k] for k in ("cases", "groups")), "test denominators")
            records.append(
                dict(
                    name=name,
                    hits=m["valid_2A"],
                    strict=m["valid_1A"],
                    rate=m["valid_2A_rate"],
                    interval=m["group_bootstrap_95"],
                    macro=m["family_macro_2A"],
                    macro_interval=m["family_macro_95"],
                    mean=clock["mean"],
                    median=clock["median"],
                )
            )
        panels.append(
            dict(
                id="test-" + task,
                title="Headwaters test · " + title.lower(),
                kind="test",
                cases=ref["cases"],
                groups=ref["groups"],
                timed=ref["cases"],
                largest=record["timing_seconds"][task]["largest_group"],
                rows=records,
            )
        )
    for key, name in tables.PANELS.items():
        q = study["panels"][key]
        fields = (
            "hits",
            "geometry",
            "failures",
            "macro",
            "macro_interval",
            "rate",
            "interval",
            "gained",
            "lost",
            "delta",
            "delta_interval",
            "delta_macro",
            "delta_macro_interval",
        )
        records = [
            dict(
                name=title,
                strict=q["within_1"][j],
                **{f: q[f][j] for f in fields},
                **{k: q["timing_common"][j][k] for k in ("mean", "median")},
            )
            for j, title in enumerate(stats.LABELS)
        ]
        panels.append(
            dict(
                id=key,
                title=name,
                kind="redock" if key in {"posebusters", "redocking"} else "cross",
                cases=q["cases"],
                groups=q["groups"],
                timed=q["timing_common"][0]["n"],
                rows=records,
            )
        )
    return dict(panels=panels, cpu={k: v["cpu"] for k, v in builds.items()})


def render(data):
    template = (HERE / "viewer.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "results template")
    payload = json.dumps(
        data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return template.replace("@@DATA@@", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    document = render(results())
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(document)
