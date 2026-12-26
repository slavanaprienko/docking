"""Audit external validation records independently of the benchmark outcomes."""

from argparse import ArgumentParser
import csv
import gzip
import io
from pathlib import Path

from .contrast import compare, load
from .generate import roster

# Every column here is a 2 Å geometry decision on the registered validation
# split. Misses include failed requests. The pool columns are oracle diagnostics.
FITS = {
    "native": ("diag-p10", "native"),
    "pool": ("diag-p10", "pool"),
    "energy": ("diag-p10", "complete"),
    "without_radial": ("diag-p10", "omit_distance"),
    "without_packing": ("diag-p10", "omit_contacts"),
    "wake": ("diag-wake10", "complete"),
    "wake_top9": ("diag-wake10", "first_9"),
    "wake_top128": ("diag-wake10", "first_128"),
    "vote": ("bend10", "mode/base"),
    "flexible": ("bend10", "mode/bend2"),
    "shells": ("bend10caravel", "mode/bend2"),
    "mined": ("bend10tack", "mode/bend2"),
    "vote_fit": ("bend10regatta", "mode/bend2"),
}
SEARCH = {
    "standard": ("trial", "ordinary/mode/force"),
    "extra_seed": ("trial", "twice/mode/force"),
    "extra_starts": ("trial", "paired/mode/force"),
    "mixed": ("trial", "mixed/mode/force"),
    "mixed_motion": ("third", "original/mode/mean"),
    "fine": ("shoal", "fine/mean"),
    "fine_pool": ("shoal", "fine/pool"),
    "coarse": ("shoal", "coarse/mean"),
    "split": ("shoal", "split/mean"),
    "hybrid": ("shoal", "hybrid/mean"),
    "hybrid_pool": ("shoal", "hybrid/pool"),
    "hybrid_first": ("shoal", "hybrid/first"),
    "hybrid_top9": ("shoal", "hybrid/top9"),
    "hybrid_top50": ("shoal", "hybrid/top50"),
    "hybrid_top128": ("shoal", "hybrid/top128"),
    "hybrid_vote": ("shoal", "hybrid/vote"),
}
SCALE = {
    "tack_vote": ("abridge", "mode/base"),
    "tack": ("abridge", "mode/bend2"),
    "all_vote": ("bendall", "mode/base"),
    "all_rigid": ("bendall", "mode/rigid2"),
    "all": ("bendall", "mode/bend2"),
}
CURRENT = {
    method + "_" + measurement: ("crosswind", method + "/" + measurement)
    for method in ("hybrid", "triple", "guided", "current")
    for measurement in ("pool", "first", "vote", "mean")
}
THIRD = {
    method + "_" + measurement: ("crosswind", method + "/" + measurement)
    for method in ("hybrid", "triple", "guided", "current")
    for measurement in ("top9", "top128", "raw_vote")
}
VOTING = {
    name: ("foresail", name) for name in ("mode", "medoid", "soft", "decisive", "sharp")
}
SURFACE = {
    method + "_" + choice: (filename, "mode/" + step)
    for method, filename in (
        ("shell", "caravel-base-ext"),
        ("solvent", "nacre-base-ext"),
        ("mined_shell", "abridge"),
        ("mined_solvent", "nacre-tack-ext"),
        ("large_shell", "bendall"),
        ("large_solvent", "pearl-ext"),
    )
    for choice, step in (("vote", "base"), ("moved", "bend2"))
}
DIRECT = {
    name + "_" + step: (filename, "mode/" + kind)
    for name, filename in (
        ("shell", "bend10caravel"),
        ("direct", "bend-dry10"),
        ("solvent", "bend-nacre10"),
        ("both", "bend-cove10"),
        ("mined_shell", "bend10tack"),
        ("mined_solvent", "bend-nacretack"),
        ("mined_both", "bend-covetack"),
    )
    for step, kind in (("vote", "base"), ("moved", "bend2"))
}
WATER = {
    name + "_" + step: ("bend-" + name, "mode/" + kind)
    for name in ("jetty10", "littoral10", "jettytack", "littoraltack")
    for step, kind in (("vote", "base"), ("moved", "bend2"))
}
BACKSTAY = {
    name + "_" + step: ("testlaunch", name + "/" + step + "/mode")
    for name in (
        "tack10",
        "launch10",
        "backstay10",
        "final10",
        "capstan10",
        "pennant10",
        "jib10",
    )
    for step in ("start", "average", "finish")
}


def competing_poses(filename, names):
    """Record whether the pool, shortlist and final choice contained a hit."""
    return {"pool": (filename, "pool")} | {
        name + "_" + label: (filename, name + "/" + key)
        for name in names
        for label, key in (
            ("available", "available"),
            ("raw", "raw"),
            ("start", "start/mode"),
            ("average", "average/mode"),
            ("finish", "finish/mode"),
        )
    }


RIGGING = competing_poses(
    "rigging", ("tack10", "pennant10", "jib10", "jibraw", "shackle", "downhaul")
)
CLASP = competing_poses("clasp", ("tack10", "shackle", "clasp"))
LATCH = competing_poses("trials", ("tack10", "shackle", "clasp", "latch", "muted"))
GRAPNEL = competing_poses("trials", ("covetack", "stays10", "grapnel"))
CINCH = competing_poses("trials", ("lanyard", "sling", "cinch"))
PILOT_TF = competing_poses(
    "pilot-tf",
    ("covetack", "spar10", "taffrail10", "taffrailstart", "stays10", "vang10"),
)
FULL_TF = competing_poses(
    "test-tf", ("covetack", "spar", "taffrail", "taffrailraw", "stays", "vang")
)
SEICHE = competing_poses("trials", ("covetack", "stays10", "surge", "seiche", "ripple"))
NOMINATIONS = {
    name + "_" + step: ("testlaunch", name + "/" + step)
    for name in ("tack10", "pennant10", "jib10")
    for step in ("available", "raw", "start/mode")
}
NOMINATIONS["pool"] = ("testlaunch", "pool")
COMPACT = {
    name + "_" + step: (filename, "mode/" + kind)
    for name, filename in (
        ("wake", "bend10"),
        ("scull", "bend-scull"),
        ("lugsail", "bend-lugsail"),
        ("tack", "bend10tack"),
        ("cove", "bend-covetack"),
    )
    for step, kind in (("vote", "base"), ("moved", "bend2"))
}
CONTOUR = {
    name + "_" + step: (filename, "mode/" + kind)
    for name, filename in (
        ("shell", "caravel-base-ext"),
        ("direct", "dry-ext"),
        ("solvent", "nacre-base-ext"),
        ("both", "cove-base-ext"),
        ("mined_shell", "abridge"),
        ("mined_solvent", "nacre-tack-ext"),
        ("mined_both", "cove-tack-ext"),
    )
    for step, kind in (("vote", "base"), ("moved", "bend2"))
}
VOLUME = {
    name + "_" + step: (filename, "mode/" + kind)
    for name, filename in (
        ("tack", "abridge"),
        ("lugsail", "lugsail-ext"),
        ("cove", "cove-tack-ext"),
        ("pearl", "pearl-ext"),
        ("sandbar", "sandbar-ext"),
    )
    for step, kind in (("vote", "base"), ("moved", "bend2"))
}
COVERAGE = {
    name + "_" + key: ("diag-" + name, key)
    for name in ("nacretack", "covetack")
    for key in ("complete", "first_9", "first_50", "first_128", "pool")
}
SUBSTITUTIONS = {
    name + "_" + step: ("bend-" + source, "mode/" + kind)
    for name, source in (
        ("bare", "quay"),
        ("support", "covetack"),
        ("strain", "lanyard"),
        ("chemistry", "beacon"),
        ("relative", "lookout"),
        ("paired", "meniscus10"),
    )
    for step, kind in (("vote", "base"), ("moved", "bend2"))
}
SMALL = {
    name + "_" + key: ("bend-" + source, rule)
    for name, source in (
        ("skiff", "compact10"),
        ("sprit", "sprit"),
        ("coracle", "coracle"),
        ("davit", "davit"),
    )
    for key, rule in (
        ("equal", "equal/base"),
        ("mode", "mode/base"),
        ("moved", "mode/bend2"),
    )
}
BALANCE = {
    name: ("diag-" + source, "complete")
    for name, source in (
        ("uniform", "unweighted"),
        ("usual", "covetack"),
        ("capped", "plimsoll"),
    )
}
DECOMPOSE = {
    k: ("decompose", k)
    for k in (
        "native",
        "context",
        "contact",
        "contact_surface",
        "contact_shell",
        "physical",
        "no_surface",
        "no_vote_signal",
        "no_box_signal",
        "all",
        "pool",
    )
}
CALIBRATION = {
    key: ("calibration", key)
    for key in (
        "native",
        "energy_only",
        "directions",
        "equal16",
        "fitted16",
        "shape_and_search",
        "chemistry",
        "fit64",
        "fit256",
        "fit1024",
        "fit4096",
        "fit7063",
        "full",
        "pool",
    )
}
STUDIES = {
    "fits": FITS,
    "search": SEARCH,
    "scale": SCALE,
    "current": CURRENT,
    "voting": VOTING,
    "third": THIRD,
    "calibration": CALIBRATION,
    "decompose": DECOMPOSE,
    "surface": SURFACE,
    "direct": DIRECT,
    "water": WATER,
    "backstay": BACKSTAY,
    "nominations": NOMINATIONS,
    "compact": COMPACT,
    "volume": VOLUME,
    "coverage": COVERAGE,
    "contour": CONTOUR,
    "substitutions": SUBSTITUTIONS,
    "small": SMALL,
    "balance": BALANCE,
    "rigging": RIGGING,
    "clasp": CLASP,
    "latch": LATCH,
    "grapnel": GRAPNEL,
    "cinch": CINCH,
    "taffrail": PILOT_TF,
    "scale_tf": FULL_TF,
    "seiche": SEICHE,
}
LARGE = {
    "scale",
    "calibration",
    "surface",
    "decompose",
    "voting",
    "contour",
    "volume",
    "coverage",
    "balance",
}
PREFIX = {"fits", "direct", "water", "compact", "substitutions", "small"}


def cases(name):
    if name not in STUDIES:
        raise ValueError("Unknown validation study")
    records = roster()
    if name in PREFIX:
        records = records[:10000]
    elif name not in LARGE:
        records = records[10000:]
    rows = [r for r in records if r["split"] == "valid"]
    if name not in LARGE and name not in PREFIX:
        rows = rows[:1600]
    size = 11965 if name in LARGE else (2707 if name in PREFIX else 1600)
    if len(rows) != size:
        raise ValueError("Unexpected cohort size")
    return rows


def export(name, directory, destination):
    spec = STUDIES[name]
    rows = cases(name)
    expected = {r["pair"]: r for r in rows}
    results = {}
    for key, (file, rule) in spec.items():
        series = load(directory / (file + ".json"), rule)
        if {k: r for k, (r, _) in series.items()} != expected:
            raise ValueError("Validation roster changed")
        results[key] = series
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["pair", *spec])
    for pair in expected:
        writer.writerow([pair, *(int(results[k][pair][1]) for k in spec)])
    with destination.open("xb") as f:
        f.write(gzip.compress(out.getvalue().encode(), mtime=0))


def read(name, file):
    rows = cases(name)
    spec = STUDIES[name]
    result = {k: {} for k in spec}
    with gzip.open(file, "rt", newline="") as f:
        data = csv.DictReader(f)
        if data.fieldnames != ["pair", *spec]:
            raise ValueError("Validation table columns changed")
        for r, record in zip(rows, data, strict=True):
            key = r["pair"]
            if key != record["pair"] or None in record:
                raise ValueError("Validation table order changed")
            for label, series in result.items():
                value = record[label]
                if value not in ("0", "1"):
                    raise ValueError("Missing validation decision")
                series[key] = (r, value == "1")
    return result


def partition(values):
    """Decompose changes by whether a raw candidate was already close."""
    counts = {
        name: [0, 0, 0] for name in ("neither", "hybrid_only", "fine_only", "both")
    }
    for key, (_, before) in values["fine"].items():
        after = values["hybrid"][key][1]
        bits = 2 * int(values["fine_pool"][key][1]) + int(values["hybrid_pool"][key][1])
        row = counts[tuple(counts)[bits]]
        row[0] += 1
        row[1] += int(after and not before)
        row[2] += int(before and not after)
    return counts


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("study", choices=tuple(STUDIES))
    p.add_argument("--source", type=Path)
    p.add_argument("--file", type=Path)
    args = p.parse_args()
    output = args.file or Path(__file__).parent / "evidence" / (args.study + ".csv.gz")
    if args.source:
        export(args.study, args.source, output)
    observations = read(args.study, output)
    for label, series in observations.items():
        print(label, sum(v for _, v in series.values()), len(series))
    if args.study == "search":
        print("Raw candidate overlap", partition(observations))
        pairs = [
            ("standard", "mixed"),
            ("fine", "coarse"),
            ("fine", "hybrid"),
            ("hybrid_vote", "hybrid"),
        ]
    elif args.study == "calibration":
        pairs = [
            ("equal16", "fitted16"),
            ("native", "full"),
            ("chemistry", "full"),
            ("shape_and_search", "full"),
            ("fit1024", "full"),
            ("fit7063", "full"),
        ]
    elif args.study == "scale":
        pairs = [("tack_vote", "all_vote"), ("tack", "all"), ("all_rigid", "all")]
    elif args.study == "current":
        pairs = [
            ("hybrid_pool", "triple_pool"),
            ("hybrid_mean", "triple_mean"),
            ("triple_mean", "guided_mean"),
            ("hybrid_mean", "guided_mean"),
            ("hybrid_mean", "current_mean"),
        ]
    elif args.study == "voting":
        pairs = [("mode", b) for b in VOTING if b != "mode"]
    elif args.study == "third":
        pairs = [
            ("hybrid_top128", "triple_top128"),
            ("hybrid_raw_vote", "triple_raw_vote"),
            ("triple_raw_vote", "guided_raw_vote"),
        ]
    elif args.study == "decompose":
        pairs = [
            ("context", "all"),
            ("contact", "contact_surface"),
            ("contact_shell", "physical"),
            ("physical", "all"),
            ("no_surface", "all"),
            ("no_box_signal", "all"),
            ("no_vote_signal", "all"),
        ]
    elif args.study == "nominations":
        pairs = [
            ("tack10_" + step, "jib10_" + step)
            for step in ("available", "raw", "start/mode")
        ]
    elif args.study == "backstay":
        pairs = [
            ("tack10_start", b)
            for b in (
                "tack10_average",
                "tack10_finish",
                "launch10_start",
                "backstay10_average",
                "final10_finish",
                "capstan10_average",
                "pennant10_average",
                "jib10_average",
                "pennant10_start",
                "jib10_start",
            )
        ] + [("pennant10_start", "jib10_start")]
    elif args.study in {
        "rigging",
        "clasp",
        "latch",
        "grapnel",
        "cinch",
        "taffrail",
        "scale_tf",
        "seiche",
    }:
        if args.study == "latch":
            for step in ("raw", "available"):
                if observations["clasp_" + step] != observations["muted_" + step]:
                    raise ValueError("Suppressing the 48 terms changed the nominees")
        comparisons = {
            "rigging": (
                ("tack10", "pennant10"),
                ("pennant10", "jib10"),
                ("tack10", "jibraw"),
                ("pennant10", "jibraw"),
                ("jib10", "jibraw"),
                ("jibraw", "shackle"),
                ("shackle", "downhaul"),
                ("jib10", "downhaul"),
            ),
            "clasp": (("tack10", "shackle"), ("shackle", "clasp")),
            "latch": (
                ("shackle", "latch"),
                ("latch", "clasp"),
                ("shackle", "muted"),
                ("muted", "clasp"),
            ),
            "grapnel": (("covetack", "stays10"), ("stays10", "grapnel")),
            "cinch": (("lanyard", "sling"), ("sling", "cinch"), ("lanyard", "cinch")),
            "taffrail": (
                ("covetack", "spar10"),
                ("spar10", "taffrail10"),
                ("taffrail10", "taffrailstart"),
                ("covetack", "taffrailstart"),
                ("taffrailstart", "stays10"),
                ("stays10", "vang10"),
                ("covetack", "vang10"),
            ),
            "scale_tf": (
                ("covetack", "spar"),
                ("spar", "taffrail"),
                ("taffrail", "taffrailraw"),
                ("covetack", "taffrailraw"),
                ("taffrailraw", "stays"),
                ("stays", "vang"),
                ("covetack", "vang"),
            ),
            "seiche": (
                ("stays10", "surge"),
                ("stays10", "seiche"),
                ("stays10", "ripple"),
                ("seiche", "ripple"),
            ),
        }[args.study]
        for key in observations["pool"]:
            for model in {m for pair in comparisons for m in pair}:
                if not (
                    observations[model + "_raw"][key][1]
                    <= observations[model + "_available"][key][1]
                    <= observations["pool"][key][1]
                ):
                    raise ValueError("First pose or shortlist inconsistent with pool")
        pairs = [
            (a + "_" + step, b + "_" + step)
            for a, b in comparisons
            for step in ("available", "raw", "start")
        ]
    elif args.study == "water":
        pairs = [
            ("jetty" + fit + "_" + step, "littoral" + fit + "_" + step)
            for fit in ("10", "tack")
            for step in ("vote", "moved")
        ]
    elif args.study == "balance":
        pairs = [("usual", "uniform"), ("usual", "capped")]
    elif args.study == "substitutions":
        pairs = [
            ("bare_" + step, model + "_" + step)
            for model in ("support", "strain", "chemistry", "relative", "paired")
            for step in ("vote", "moved")
        ]
    elif args.study == "small":
        pairs = [
            (a + "_" + step, b + "_" + step)
            for a, b in (("skiff", "sprit"), ("sprit", "coracle"), ("sprit", "davit"))
            for step in ("equal", "mode", "moved")
        ]
    elif args.study == "coverage":
        keys = ("complete", "first_9", "first_50", "first_128", "pool")
        for name in ("nacretack", "covetack"):
            cols = [observations[name + "_" + key] for key in keys]
            for pair in cols[0]:
                values = [col[pair][1] for col in cols]
                if values != sorted(values):
                    raise ValueError("A larger shortlist lost a hit")
        if observations["nacretack_pool"] != observations["covetack_pool"]:
            raise ValueError("Different validation pools")
        pairs = [("nacretack_" + key, "covetack_" + key) for key in keys]
    elif args.study in {"compact", "volume"}:
        methods = (
            [("wake", "scull"), ("scull", "lugsail"), ("wake", "lugsail")]
            if args.study == "compact"
            else [("pearl", "sandbar"), ("cove", "sandbar")]
        )
        pairs = [
            (a + "_" + step, b + "_" + step)
            for a, b in (*methods, ("tack", "lugsail"), ("lugsail", "cove"))
            for step in ("vote", "moved")
        ]
    elif args.study in {"direct", "contour"}:
        pairs = [
            (a + "_" + step, b + "_" + step)
            for a, b in (
                ("shell", "direct"),
                ("shell", "both"),
                ("solvent", "both"),
                ("mined_shell", "mined_both"),
                ("mined_solvent", "mined_both"),
            )
            for step in ("vote", "moved")
        ]
    elif args.study == "surface":
        pairs = [
            (a + "_" + step, b + "_" + step)
            for a, b in (
                ("shell", "solvent"),
                ("mined_shell", "mined_solvent"),
                ("large_shell", "large_solvent"),
                ("mined_solvent", "large_solvent"),
            )
            for step in ("vote", "moved")
        ]
    else:
        pairs = [
            ("energy", "wake"),
            ("wake", "vote"),
            ("vote", "flexible"),
            ("flexible", "mined"),
            ("mined", "vote_fit"),
        ]
    for a, b in pairs:
        delta = compare(observations[a], observations[b])
        print(
            a,
            b,
            *[
                delta[k]
                for k in ("gain", "lost", "pp", "ci", "mean_group_pp", "group_ci")
            ],
        )
