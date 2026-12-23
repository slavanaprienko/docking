"""Import the packaged 0.14 AlignDockBench CLI replay for the pinned scorer."""

from pathlib import Path
import json
import shutil


ROOT = Path("build/frontier")
SOURCE = ROOT / "remote/results/trim014-aligndock-replay"
DESTINATION = ROOT / "aligndock-runs/release014"


if __name__ == "__main__":
    roster = json.loads((SOURCE / "campaign.json").read_text())["roster"]
    assert len(roster) == 369
    for row in roster:
        key = row["key"]
        source = SOURCE / "runs/aligndock" / key / "trim"
        target = DESTINATION / key
        target.mkdir(parents=True, exist_ok=True)
        result = json.loads((source / "result.json").read_text())
        if result["status"] == 0:
            shutil.copyfile(source / "out/poses/ligand-1-poses.sdf", target / "poses.sdf")
            shutil.copyfile(source / "out/ranking.jsonl", target / "ranking.jsonl")
        (target / "result.json").write_text(json.dumps(dict(status=result["status"], seconds=result["seconds"])))
    print("Imported", len(roster), "AlignDockBench attempts", flush=True)
