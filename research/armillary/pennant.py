"""Verify the complete development comparison before choosing a release candidate.

A passing decision authorizes replay and timing. A release test still requires
a separate successful, frozen evaluation on the Headwaters validation panel.
"""

from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

from research.tributary.kit import Training, load, write, digest, sha
from . import daybreak, ephemeris, ledger, verify
from .samples import require

FIRST = "bezel navigator longitude parallax gimbal portolan transit telltale glint glintmap roseglass arc coronet solstice seamark portolanjoint transitjoint telltalejoint glintjoint glintmapjoint arcjoint roseglassjoint hoarfrost hoarfrostjoint hairspring vane vanejoint ebb escapement analemma balance hairspring-late dial kepler pleiades tellurion almagest".split()
MATCHED = {
    "clockwork": "hairspring",
    "seasons": "hairspring-late",
    **{
        k: "hairspring-" + k
        for k in "aphelion cassini galileo halley rhea gemini".split()
    },
}


def order(paired, groups):
    n = [v for v, _ in groups]
    require(len(n) == len(paired) and min(n) > 0, "Wrong number of groups")
    return sum(
        Fraction(hit, size) for (hit, _, _), size in zip(paired, n, strict=True)
    ) / len(n)


def candidates(store):
    """Rank by unrounded group average and break ties exactly as specified."""
    passing = []
    count = 0
    for row, src in zip(ledger.recap(store), store["rows"], strict=True):
        if row["kind"] == "prediction":
            count += 1
        if not row["gate"]:
            continue
        key = (
            -order(src["paired"]["cross"], store["groups"]["cross"]),
            -row["cross_valid"],
            -row["cross_within_1"],
            row["coefficients"],
            row["method"],
            row["study"],
        )
        passing.append((key, row))
    return [r for _, r in sorted(passing)], count


def selected(t, base, study, dest):
    report = load(base / (study + "-stats.json"))
    original, stamp = daybreak.check(t, base, base / study)
    dist = base / {"clockwork": "ruler", "seasons": "ecliptic"}.get(
        study, study + "-dist"
    )
    scored = load(dist / "manifest.json")
    require(
        scored["source"] == stamp
        and report["geometry"] == digest(scored)
        and scored["values"] == sha(dist / "distance.npy")
        and set(report["results"]) == set(original["models"])
        and report["models"] == original["models"],
        "Missing geometry evidence",
    )
    if not report["selected"]:
        return None
    later, _ = daybreak.check(t, base, base / dest)
    model = load(base / (dest + ".json"))
    review = load(base / "analysis" / (dest + ".json"))
    require(
        later["comparison"] == digest(report)
        and later["predictions"] == digest(original)
        and later["names"] == ["truss", *report["selected"]]
        and model["coordinates"] == digest(later)
        and digest(model) == review["input"]
        and set(review["results"]) == set(later["names"]),
        "Missing physical checks",
    )
    for name, record in review["results"].items():
        require(
            bool(verify.qualify(record)) == record["qualifies"]
            and later["models"][name]
            == report["models"][name]
            == model["models"][name]["count"],
            "Wrong development outcome",
        )
        for task in ("cross", "redock"):
            require(
                all(
                    record[task][k] <= report["results"][name][task][k]
                    for k in ("hits", "within_1")
                ),
                "Physical hits exceed geometric hits",
            )
    return dict(
        methods=report["selected"],
        geometry=digest(report),
        positions=digest(later),
        physical=digest(review),
    )


def decision(t, base, more=()):
    ctrl = load(base / "ephemeris/control.json")
    ephemeris.verify(t, ctrl)
    matched = dict(MATCHED)
    for key in more:
        require(key.isidentifier() and key not in matched, "Unrecognized study")
        matched[key] = "hairspring-" + key
    studies = list(FIRST)
    verified = {}
    for name, dest in matched.items():
        item = selected(t, base, name, dest)
        verified[name] = item
        if item and dest not in studies:
            studies.append(dest)
    store = ledger.gather(base, studies)
    choices, n = candidates(store)
    choice = choices[0] if choices else None
    for line in choices:
        lookup = load(base / "analysis" / (line["study"] + ".json"))
        actual = lookup["results"][line["method"]]
        require(
            verify.qualify(actual)
            and actual["cross"]["hits"] == line["cross_valid"]
            and actual["cross"]["within_1"] == line["cross_within_1"]
            and actual["redock"]["hits"] == line["redock_valid"],
            "Recount disagrees with score",
        )
    return dict(
        training=t.provenance(),
        control=digest(ctrl),
        studies=studies,
        ledger=digest(store),
        source=sha(__file__),
        criteria=sha(verify.__file__),
        geometry=verified,
        comparisons=len(store["rows"]),
        predictions=n,
        qualified=choices,
        selected=choice,
        stage="replay" if choice else "development",
    )


def run(kit, base, out, add):
    with Training(kit) as t:
        info = decision(t, base, add)
    write(out, info)
    print(info["stage"], info["predictions"], len(info["qualified"]), info["selected"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--add", nargs="+", default=[])
    run(**vars(p.parse_args()))
