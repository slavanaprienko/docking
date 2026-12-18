# Fixed Dock

Fixed Dock is an independent CPU docking engine for small molecules. Generate poses, compare receptor structures or rank a library from measured assay results. The engine runs locally without an external docking program or neural checkpoint.

**Fixed Dock 0.6 recovered a physically valid first pose on 20 of 32 human Astex complexes** with its new interaction weights. The previous fit and AutoDock Vina each recovered 15. The gain was smaller on a broader panel and disappeared on unbound receptors. The new weights are optional.

> **Unmaintained research artifact.** AI coding agents created this software autonomously. The author provides no maintenance or support.

[Latest release](https://github.com/slavanaprienko/fixed-dock/releases/latest) · [Quick start](#install-and-run) · [Workflows](docs/workflows.md) · [Benchmark report](benchmarks/results/transfer/README.md)

## How does it compare?

Each cell counts correct first poses. A geometric hit requires symmetry-aware heavy-atom RMSD below 2 Å. The Astex and PoseBusters rows also require physical validity. Both Fixed Dock columns use the same thorough search.

| Test | Earlier weights | Refitted weights | Vina 1.2.7 |
| --- | ---: | ---: | ---: |
| Human Astex, supplied pocket | 15/32 | **20/32** | 15/32 |
| Human PoseBusters, held-out receptor groups | 55/115 | **57/115** | — |
| Unbound receptors, supplied pocket, geometry only | 3/21 | 3/21 | 3/21 |

Astex excluded receptors linked to PoseBusters training by accession or identical sequence. The refit gained nine first poses and lost four against Vina. Both found a correct pose in the first nine for 24 of 32 cases. The sample is too small to establish superiority. [Per-case results, training overlap and uncertainty](benchmarks/results/transfer/README.md#pose-recovery-with-refitted-weights)

**Virtual screening.** A ligand-only ensemble recovered 48 actives in 492 shortlist slots across five assays with held-out scaffolds. Adding 20% native docking rank reduced the count to 40. On the separate six-assay official validation split, those methods found 10 and 7 actives in 274 slots. Both used known assay labels. [Screening results and matched comparisons](benchmarks/results/transfer/README.md#screening-with-known-assay-labels)

**Speed.** In an earlier four-thread Apple M2 test, Fixed Dock 0.2.1 and Vina 1.2.7 each recovered 61 top-nine hits on 80 Astex complexes. Median times were 37 ms and 4.41 s. The median paired speedup was **117.7×**. Each engine used its own preparation and search settings. This timing predates the thorough preset. [Timing records](benchmarks/results/runtime/astex-vina.json) · [Search budgets](benchmarks/results/deep-search/README.md)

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

To try the refitted weights, add `--thorough --score-weights benchmarks/weights/pb-pairwise.fdweights` and use a new output directory. See [the thorough and iterative presets](docs/workflows.md#spend-more-cpu-time-on-pose-accuracy). On 24 targets with protein-predicted sites, both fitted profiles recovered 8 physically valid top-nine hits versus 9 for Vina. [Results and limitations](benchmarks/results/deep-search/README.md)

## Choose a workflow

| Starting information | Example |
| --- | --- |
| A co-crystal with a known site | [Redock at the observed pocket](docs/workflows.md#redock-at-a-co-crystal-pocket) |
| Measured actives and inactives | [Train a ligand ensemble and rank a library](docs/workflows.md#rank-an-unlabeled-library-with-measured-controls) |
| Known binders only | [Rank a library and dock the shortlist](docs/workflows.md#rank-with-known-binders) |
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
