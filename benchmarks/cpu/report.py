"""Summarize fixed CPU outcomes, including failures and paired successful calls."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
NAMES = {
    "trim": "Trim", "vina": "AutoDock Vina", "qvina2": "QuickVina 2",
    "smina": "smina", "gnina": "GNINA fast", "ensemble": "GNINA default",
}
COUNTS = {"Astex": 1112, "PoseBusters-v2": 308, "Tide-2026": 33, "Wierbowski": 178, "PoseX-CD": 463}
METHODS = {"trim", "vina", "qvina2", "smina", "gnina", "ensemble"}


def summarize(records):
    data = defaultdict(dict)
    for row in records:
        assert row["engine"] not in data[row["case"]], row["case"]
        data[row["case"]][row["engine"]] = row
    engines = set(next(iter(data.values())))
    assert all(set(entry) == engines for entry in data.values())
    successful = [entry for entry in data.values()
                  if all(row["status"] == "0" and not row["evaluation_error"]
                         for row in entry.values())]
    rows = []
    for engine in engines:
        a = [entry[engine] for entry in data.values()]
        t = [float(row["seconds"]) for row in a]
        a_success = [float(entry[engine]["seconds"]) for entry in successful]
        rows.append(dict(engine=engine, cases=len(a),
                         within_2A=sum(int(row["within_2A"]) for row in a),
                         valid_top1=sum(int(row["valid_top1"]) for row in a),
                         failures=sum(row["status"] != "0" for row in a),
                         evaluation_errors=sum(row["evaluation_error"] == "evaluation_failure" for row in a),
                         seconds=mean(t), common_successes=len(successful),
                         common_success_seconds=mean(a_success) if a_success else None))
    return sorted(rows, key=lambda r: (-r["valid_top1"], r["seconds"]))


def read():
    data = list(csv.DictReader((HERE / "outcomes.csv").open()))
    groups = {}
    for panel, count in COUNTS.items():
        rows = [row for row in data if row["panel"] == panel]
        assert len({row["case"] for row in rows}) == count
        assert len(rows) == count * (2 if panel == "PoseX-CD" else 6)
        assert {r["engine"] for r in rows} == ({"gnina", "ensemble"} if panel == "PoseX-CD" else METHODS)
        groups[panel] = summarize(rows)
        if panel == "Astex":
            for site, size in [("occupied", 877), ("apo", 235)]:
                subset = [row for row in rows if row["site"] == site]
                assert len(subset) == size * 6
                groups[f"Astex-{site}"] = summarize(subset)
    return groups


def markdown(rows):
    print("| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |")
    print("|---|---:|---:|---:|---:|")
    for row in rows:
        name = NAMES[row["engine"]]
        n, k = row["cases"], row["valid_top1"]
        valid = f"{k}/{n} ({100*k/n:.1f}%)"
        if row["engine"] == "trim":
            name, valid = f"**{name}**", f"**{valid}**"
        print(f"| {name} | {valid} | {row['within_2A']} | {row['failures']} | {row['seconds']:.2f} |")


if __name__ == "__main__":
    groups = read()
    with (HERE / "summary.csv").open("w") as stream:
        columns = ["panel", *list(next(iter(groups.values()))[0])]
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for panel, rows in groups.items():
            writer.writerows(dict(row, panel=panel) for row in rows)
    for panel, rows in groups.items():
        print("\n## " + panel + "\n")
        markdown(rows)
