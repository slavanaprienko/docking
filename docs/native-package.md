# Docking native package

This package contains the native CPU engine. The optional CUDA workflow requires the source distribution and an NVIDIA GPU. AI coding agents created it autonomously as a research artifact. The author does not maintain it or provide support, fixes, or updates.

The native package supplies the `fixed-dock` executable, a template matcher, two energy profiles, a pose ranker and a redocking example. When built with `-DFIXED_DOCK_BUILD_POSE_REFINER=ON` it also supplies the archive exporter and the library for atom scoring, contact geometry and rigid adjustment.

For the primary Trim and Mooring workflows, use a matching source checkout for the Python code and fitted weights. See the [installation guide](https://github.com/slavanaprienko/docking/blob/HEAD/docs/installation.md). The commands below work with the native files alone.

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

## Rank the full pose pool

```sh
bin/fixed-dock \
  --receptor share/fixed-dock/examples/3PTB.cif --chain A \
  --ligand share/fixed-dock/examples/BEN.cif \
  --center -1.7591 14.4610 16.9158 --size 20 20 20 \
  --threads 1 --seed 1 --pose-ranker share/fixed-dock/weights/pose-pool.fdpose \
  --out benzamidine-ranked.cif
```

The ranker enables the thorough search. It chooses among placements of a single molecule. The energy printed for each pose stays on the native scale, so ranked poses can appear out of energy order. Use the source workflows to assess activity on a library.

## Try the refitted interaction weights

Run the example again with a wider search and the coefficients fitted on human PoseBusters complexes.

```sh
bin/fixed-dock \
  --receptor share/fixed-dock/examples/3PTB.cif --chain A \
  --ligand share/fixed-dock/examples/BEN.cif \
  --center -1.7591 14.4610 16.9158 --size 20 20 20 \
  --threads 4 --seed 1 --thorough \
  --score-weights share/fixed-dock/weights/pb-pairwise.fdweights \
  --out benzamidine-refit.cif
```

Use `casf-two-range.fdweights` in the same directory to test the earlier fit. Compare pose recovery on known structures before choosing a profile. Each profile uses its own score scale.

## Score a library

Use `--ligand-batch library.cif` with `--scores-out scores.tsv`. Each CIF block needs atom elements, ideal Cartesian coordinates, and bond orders. Add `--grid-cache maps` to reuse receptor maps across invocations. With energy ordering, a lower score ranks a pose earlier. Native scores are in arbitrary units. For models that rank activity or combine scores across receptor states, use the workflows in the source archive.
