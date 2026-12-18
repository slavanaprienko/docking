# Fixed Dock

**Fixed Dock recovered a correct, physically valid pose in its first nine predictions for 394 of 612 human PoseX cross-docking cases (64.4%). Vina 1.2.7 did so for 263 (43.0%).** Both engines knew the pocket and started from the same ligand geometry. A hit had to pass the physical checks and fall within 2 Å of the experimental pose. The difference was 21.4 percentage points (paired 95% interval +11.6 to +32.4).

At rank one the counts were 222 versus 159. Among the 236 cases with no receptor overlap with an earlier PoseBusters study, the rank-one counts were 87 versus 88 and the top-nine counts were 163 versus 119. The clearest gain is in the set of poses available for review. [See all 860 cases, including failures and overlap checks](benchmarks/results/external07/README.md).

[Download Fixed Dock 0.7.0](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.7.0) · [Release notes](docs/release-notes.md) · [Quick start](#install-and-run)

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author provides no maintenance or support.

Fixed Dock is an independent CPU docking engine for small molecules. Use it to predict poses, transfer binding patterns from earlier co-crystals, compare receptor structures or prioritize a library using measured assay data. It runs locally. The optional pose model runs in C++ and requires no external docking engine or downloaded neural checkpoint.

[Install and run](#install-and-run) · [Prepare a pocket](docs/preparation.md) · [Screen a library](docs/workflows.md#rank-an-unlabeled-library-with-measured-controls) · [Review the evidence](benchmarks/results/README.md)

## How does it compare?

**Against 24 published methods.** A separate PoseX evaluation measures first-pose geometry after local alignment. On the same 638 cross-docking identifiers, the independent ranker recovered 205 cases and the version with guided contacts recovered 279. Published GNINA recovered 298, AlphaFold 3 recovered 440 and SurfDock recovered 487. Inputs, training sets and relaxation procedures differ. [Read the comparison and its limits](benchmarks/results/external07/ALIGNED.md)

**What changed in 0.7?** Fixed Dock now ranks the full pool of candidate poses. On the 638 human PoseX cross-docking cases, this raised valid first poses from 102 to 227 using the same search and counting failures as misses. When earlier co-crystals were available, matching the older ligands and their contacts raised that count to 288. This last method uses extra experimental data. [Compare the methods](benchmarks/results/external07/README.md#when-earlier-co-crystals-are-available) · [Review the 905 development complexes](benchmarks/results/preparation/README.md)

In the published **0.6** comparison, the new energy weights recovered 20 first poses on 32 human Astex complexes. Vina and the earlier fit each recovered 15. The advantage did not carry over to the unbound-receptor test. Each cell counts correct first poses. A geometric hit requires symmetry-aware heavy-atom RMSD below 2 Å. The Astex and PoseBusters rows also require physical validity. Both Fixed Dock columns use the same thorough search. This table predates the full-pool ranker.

| Test | Earlier weights | Refitted weights | Vina 1.2.7 |
| --- | ---: | ---: | ---: |
| Human Astex, supplied pocket | 15/32 | **20/32** | 15/32 |
| Human PoseBusters, held-out receptor groups | 55/115 | **57/115** | — |
| Unbound receptors, supplied pocket, geometry only | 3/21 | 3/21 | 3/21 |

Astex excluded receptors linked to PoseBusters training by accession or identical sequence. The refit gained nine first poses and lost four against Vina. Both found a correct pose in the first nine for 24 of 32 cases. The sample is too small to establish superiority. [Per-case results, training overlap and uncertainty](benchmarks/results/transfer/README.md#pose-recovery-with-refitted-weights)

**Virtual screening.** A ligand-only ensemble recovered 48 actives in 492 shortlist slots across five assays with held-out scaffolds. Adding 20% native docking rank reduced the count to 40. On the separate six-assay official validation split, those methods found 10 and 7 actives in 274 slots. Both used known assay labels. [Screening results and matched comparisons](benchmarks/results/transfer/README.md#screening-with-known-assay-labels)

**Speed.** In an earlier four-thread Apple M2 test, Fixed Dock 0.2.1 and Vina 1.2.7 each recovered 61 top-nine hits on 80 Astex complexes. Median times were 37 ms and 4.41 s. The median paired speedup was **117.7×**. Each engine used its own preparation and search settings. This timing predates the thorough preset. [Timing records](benchmarks/results/runtime/astex-vina.json) · [Search budgets](benchmarks/results/deep-search/README.md)

## Install and run

Use the [source package](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.7.0/fixed-dock-0.7.0-source.tar.gz) for the complete workflows, benchmark evidence and agent skills. The [native archive](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.7.0/fixed-dock-0.7.0-macos-arm64.tar.gz) runs on Apple Silicon with macOS 14 or later. [Installation and package guide](docs/installation.md)

To build the source, install a C++20 compiler, CMake 3.20 or newer, and the Gemmi C++ headers. On macOS with Homebrew, install the latter with `brew install cmake gemmi`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_ARCHIVE=ON
cmake --build build --parallel
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements.txt
```

Dock the included SMILES library into a pocket defined by a benzamidine co-crystal. The new output directory contains `scores.tsv` with original ligand IDs and a pose file for each success.

```sh
build/.venv/bin/python -m fixed_dock \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --ligand examples/ligands.smi --pose-ranker benchmarks/weights/pose-pool.fdpose \
  --out-dir build/first-docking
```

The ranker selects placements of each individual ligand. Its output energy is the energy of the selected pose. To compare energy ordering alone, replace `--pose-ranker benchmarks/weights/pose-pool.fdpose` with `--thorough` and choose a different output directory. For a PDB receptor and SDF library, use `--receptor protein.pdb --ligand candidates.sdf` and supply the pocket with `--center X Y Z`. PDB or mmCIF receptors and ligand files may be gzip-compressed. Run `python -m fixed_dock --help` for conversion, box, and output options. For prepared CCD inputs, `build/fixed-dock --help` lists the native search and streaming options.

For a separate run with the 0.6 interaction weights, replace the pose-ranker option with `--thorough --score-weights benchmarks/weights/pb-pairwise.fdweights` and use a new output directory. See [the thorough and iterative presets](docs/workflows.md#spend-more-cpu-time-on-pose-accuracy). On 24 targets with protein-predicted sites, both fitted profiles recovered 8 physically valid top-nine hits versus 9 for Vina. [Results and limitations](benchmarks/results/deep-search/README.md)

## Choose a workflow

| Starting information | Example |
| --- | --- |
| A co-crystal with a known site | [Redock at the observed pocket](docs/workflows.md#redock-at-a-co-crystal-pocket) |
| Earlier structures with different bound molecules | [Align templates and rank by residue contacts](docs/preparation.md#prepare-a-reusable-pocket) |
| Alternative protonation states or incomplete side chains | [Test ligand states, PROPKA and OpenMM](docs/preparation.md#try-alternative-ligand-states) |
| Selected poses to inspect | [Compare distance contacts, PLIP and ProLIF](docs/preparation.md#read-residue-contacts) |
| Measured actives and inactives | [Train a ligand ensemble and rank a library](docs/workflows.md#rank-an-unlabeled-library-with-measured-controls) |
| Known binders only | [Rank a library and dock the shortlist](docs/workflows.md#rank-with-known-binders) |
| A receptor with no known ligands | [Use a supplied or protein-predicted site](docs/workflows.md#dock-without-known-ligands) |
| Several structures of the same pocket | [Compare states with a shared shortlist](docs/workflows.md#compare-receptor-states) |
| Co-crystals and assay controls | [Fit and qualify a receptor ensemble](docs/workflows.md#fit-and-qualify-a-pocket-campaign) |

## Documentation and agent skills

- [Command reference](docs/command-reference.md) covers file formats, docking, streaming, preparation, ranking, and evaluation.
- [Two-receptor demo](examples/pocket_demo.py) prepares two pockets, docks a small library and traces the consensus poses to their receptors.
- [Pose selection and training](benchmarks/pose_ranking/README.md) describes the bundled model, input digests, development splits and retraining commands.
- [Runnable inputs](examples/) include a SMILES library, a two-receptor CA II panel, and a small campaign manifest.
- [Benchmark protocols](benchmarks/README.md), [research results](benchmarks/results/README.md), and [dataset sources](benchmarks/datasets/README.md) document the comparisons and their artifacts.
- [Local experiment notes](benchmarks/local-workflows.md) record historical workflows and external dependencies.
- [Codex skill](.agents/skills/fixed-dock/SKILL.md) and [Claude Code skill](.claude/skills/fixed-dock/SKILL.md) route agent sessions to the appropriate workflow. From a checkout, invoke `$fixed-dock` in [Codex](https://developers.openai.com/api/reference/cli) or `/fixed-dock` in [Claude Code](https://code.claude.com/docs/en/skills).

The C++ engine is in [`src/`](src/), the format-aware Python frontend in [`fixed_dock/`](fixed_dock/), and its integration tests in [`tests/`](tests/). Follow the [verification steps](docs/installation.md#verify) to check a fresh checkout.
