# Fixed Dock native package

Fixed Dock is an independently implemented, CPU-based molecular docking engine. AI coding agents created it autonomously as a research artifact. The author does not maintain it or provide support, fixes, or updates.

This archive contains the `fixed-dock` executable, its optional template-matcher library, and the two mmCIF inputs for the example below. Use the companion source archive for automatic input conversion, Python screening and calibration, benchmark records, and agent skills.

## Run the included example

Extract the archive and run from the directory containing `bin/` and `share/`.

```sh
bin/fixed-dock \
  --receptor share/fixed-dock/examples/3PTB.cif --chain A \
  --ligand share/fixed-dock/examples/BEN.cif \
  --center -1.7591 14.4610 16.9158 --size 20 20 20 \
  --threads 1 --seed 1 --out benzamidine-poses.cif
```

The output contains up to nine ranked poses. Read `bin/fixed-dock --help` for native input, search, and output options. The receptor chain uses mmCIF `label_asym_id`. Box centers and sizes use Å. The example uses RCSB PDB entry [3PTB](https://www.rcsb.org/structure/3PTB) and its CCD component [BEN](https://www.rcsb.org/ligand/BEN).

## Score a library

Use `--ligand-batch library.cif` with `--scores-out scores.tsv`. Each CIF block needs atom elements, ideal Cartesian coordinates, and bond orders. Add `--grid-cache maps` to reuse receptor maps across invocations. A lower score ranks a pose earlier. Native scores are in arbitrary units. For models that rank activity or combine scores across receptor states, use the workflows in the source archive.
