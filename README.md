# Fixed Dock

Fixed Dock is an independent CPU docking engine for small molecules. Use it to generate binding poses, rank a library, or compare several structures of the same pocket. It runs locally and needs no external docking engine or neural checkpoint.

**A larger search helped most when the pocket center was slightly wrong.** With the center shifted by 3 Å, Fixed Dock recovered a near-native pose in the top nine in **85 of 90 runs**, up from **61** with the default search. Median time rose from **44 to 194 ms**. This comparison used 30 human complexes, three seeds each, and fitted weights for the thorough search. [Search settings and repeat runs](benchmarks/results/deep-search/README.md)

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author provides no maintenance or support.

## How does it compare?

On 59 distinct human proteins with supplied pocket centers, thorough search found a near-native pose in the top nine more often than Vina. Vina put one first slightly more often. The sample is too small to establish a winner.

| Engine and search | First pose correct | At least one correct in the top nine |
| --- | ---: | ---: |
| Fixed Dock default | 17/59 | 36/59 |
| Fixed Dock `--thorough` | 26/59 | 42/59 |
| AutoDock Vina 1.2.7 | 27/59 | 38/59 |

Here, “correct” means symmetry-aware heavy-atom RMSD below 2 Å. The panel combines 38 ligand-bound structures with the ligand removed and 21 unbound structures. The top-nine difference was **+6.8 percentage points** for thorough search, with a paired 95% interval from **−5.1 to +18.6**. [All five search profiles, individual cases and uncertainty](benchmarks/results/comparison/README.md)

**Speed.** In an earlier four-thread Apple M2 test on 80 Astex complexes, Fixed Dock 0.2.1 and Vina 1.2.7 each recovered 61 top-nine hits. Median times were 37 ms and 4.41 s. The median paired speedup was **117.7×**. Each engine used its own preparation and search settings. This timing predates the new presets. [Timing records](benchmarks/results/runtime/astex-vina.json) · [Protocol](benchmarks/checkpoint.md)

**Virtual screening.** On four LIT-PCBA assays, the default ranking kept only 21 of 173 actives in the top 5%. Redocking that shortlist raised the number of actives in the top 1% from two to three. A published AutoDock-GPU plus GNINA ranking found eight on the same compound IDs. Check enrichment on known actives and inactives before relying on a shortlist. [Screening comparisons and caveats](benchmarks/results/comparison/README.md#virtual-screening)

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

For a larger search budget, try [the thorough and iterative presets](docs/workflows.md#spend-more-cpu-time-on-pose-accuracy). On 24 targets with protein-predicted sites, fitted thorough search recovered 8 physically valid top-nine hits versus 9 for Vina. [Results and limitations](benchmarks/results/deep-search/README.md)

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
