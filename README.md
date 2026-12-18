# Fixed Dock

**37 ms median per Astex redock, compared with 4.41 s for AutoDock Vina.** On 80 complexes completed by both engines, each recovered 61 near-native poses in its top nine. The median paired speedup was **117.7×**. This was a four-thread Apple M2 comparison of Fixed Dock 0.2.1 and Vina 1.2.7 using each engine's preparation and search settings. [Recorded comparison](benchmarks/results/runtime/astex-vina.json) · [Timing protocol](benchmarks/checkpoint.md)

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author does not maintain it or provide support, fixes, or updates.

Fixed Dock is an independent CPU engine for small-molecule docking. Run it directly on prepared CIF files or use the Python frontend to convert PDB receptors and SMILES, SDF, MOL, or MOL2 ligands. The source includes library ranking, pocket calibration, and receptor ensemble workflows.

## Measured performance

| Benchmark | Fixed Dock | Comparator |
| --- | --- | --- |
| 15 human PoseBusters v2 subpanel complexes | **34 ms** median, **12/15** geometric top nine | Vina **4.70 s**, **12/15**. Median paired speedup **187×**. |
| 13 held-out scaffolds in three prepared pockets, two seeds | **13/26** geometric top nine | Vina receptor ensemble **4/26** |
| 24 human structures with protein-predicted sites | **7/24** physically valid top nine | Vina **9/24** |
| 5,850 later assay compounds across eight human targets | Six-kernel ligand model **282/298** measured actives in the shortlist | Nearest-active similarity **260/298** |

Geometric hits use symmetry-aware heavy-atom RMSD below 2 Å. Physically valid hits also pass the reported PoseBusters checks. The PoseBusters speed row uses Fixed Dock 0.2.0. The retrospective activity panels were rich in actives. On the dated pose panel, reranking the first 36 native candidates with one GNINA checkpoint reached **9/24** physically valid top-nine hits. The [research report](benchmarks/results/README.md) includes the conditions, per-case records, and negative results. The [historical checkpoints](benchmarks/checkpoint.md) also report a five-complex rDock comparison and summarize published GNINA and Uni-Dock results under their own protocols.

## Install and run

Use the **source package** for the complete workflows, benchmark evidence, and agent skills. Use the **native archive** for a ready-to-run docking binary on the labeled platform. [Installation and package guide](docs/installation.md)

To build the source, install a C++20 compiler, CMake 3.20 or newer, and the Gemmi C++ headers. On macOS with Homebrew, install the latter with `brew install cmake gemmi`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements.txt
```

Dock the included SMILES library into a pocket defined by a benzamidine co-crystal. The new output directory contains `scores.tsv` with original ligand IDs and a pose file for each success.

```sh
build/.venv/bin/python -m fixed_dock \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --ligand examples/ligands.smi --out-dir build/first-docking
```

For a PDB receptor and SDF library, use `--receptor protein.pdb --ligand candidates.sdf` and supply the pocket with `--center X Y Z`. PDB or mmCIF receptors and ligand files may be gzip-compressed. Run `python -m fixed_dock --help` for conversion, box, and output options. For prepared CCD inputs, `build/fixed-dock --help` lists the native search and streaming options.

## Choose a workflow

| Starting information | Example |
| --- | --- |
| A co-crystal with a known site | [Redock at the observed pocket](docs/workflows.md#redock-at-a-co-crystal-pocket) |
| Known binders or measured actives and inactives | [Rank a library and dock the shortlist](docs/workflows.md#rank-with-known-binders) |
| A receptor with no known ligands | [Use a supplied or protein-predicted site](docs/workflows.md#dock-without-known-ligands) |
| Several structures of the same pocket | [Compare states with a shared shortlist](docs/workflows.md#compare-receptor-states) |
| Co-crystals and assay controls | [Fit and qualify a receptor ensemble](docs/workflows.md#fit-and-qualify-a-pocket-campaign) |

## Documentation and agent skills

- [Command reference](docs/command-reference.md) covers file formats, docking, streaming, preparation, ranking, and evaluation.
- [Runnable inputs](examples/) include a SMILES library, a two-receptor CA II panel, and a small campaign manifest.
- [Benchmark protocols](benchmarks/README.md), [research results](benchmarks/results/README.md), and [dataset sources](benchmarks/datasets/README.md) document the comparisons and their artifacts.
- [Local experiment notes](benchmarks/local-workflows.md) record historical workflows and external dependencies.
- [Codex skill](.agents/skills/fixed-dock/SKILL.md) and [Claude Code skill](.claude/skills/fixed-dock/SKILL.md) route agent sessions to the appropriate workflow. From a checkout, invoke `$fixed-dock` in [Codex](https://developers.openai.com/api/reference/cli) or `/fixed-dock` in [Claude Code](https://code.claude.com/docs/en/skills).

The C++ engine is in [`src/`](src/), the format-aware Python frontend in [`fixed_dock/`](fixed_dock/), and its integration tests in [`tests/`](tests/). Follow the [verification steps](docs/installation.md#verify) to check a fresh checkout.
