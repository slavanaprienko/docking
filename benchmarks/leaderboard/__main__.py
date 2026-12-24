"""Build or check the benchmark leaderboards."""

import argparse
from pathlib import Path

from .model import Leaderboard, REGISTRY, ROOT
from .report import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root containing registered evidence")
    parser.add_argument("--registry", type=Path, default=REGISTRY, help="Registry path relative to the repository root")
    parser.add_argument("--baselines", type=Path, help="Local independent benchmark repository checkout (required for combined tables)")
    parser.add_argument("--output", type=Path, help="Directory for generated Markdown (defaults to the registry directory)")
    parser.add_argument("--check", action="store_true", help="Validate evidence and check that generated files are current")
    args = parser.parse_args()
    output = args.output or (args.root / args.registry).parent
    try:
        documents = generate(Leaderboard(args.root, args.registry, baselines=args.baselines))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.check:
        stale = [name for name, content in documents.items() if not (output / name).is_file() or (output / name).read_text() != content]
        if stale:
            parser.exit(1, "Outdated benchmark tables: " + ", ".join(stale) + "\n")
        print("Benchmark evidence and generated tables are current.")
    else:
        output.mkdir(parents=True, exist_ok=True)
        for name, content in documents.items():
            (output / name).write_text(content)
            print(output / name)


if __name__ == "__main__":
    main()
