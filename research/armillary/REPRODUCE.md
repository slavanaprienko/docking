# Reproducing the ensemble study

Development uses only the **training** handoff of Headwaters 1.0.0 and training predictions from Jade and Truss. The new work runs in a separate directory. The programs refuse a different split. Do not give them any validation, release test or public benchmark files.

## Check the published results

Use Python 3.12 with the [CPU dependencies](../../docking/saros/requirements.txt) from the repository root. These commands check the development comparisons, reconstruct the validation decision from anonymous protein groups and compare the published tables with the underlying records. They need neither a docking run nor access to a private dataset.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.armillary.audit
python -m research.armillary.receipt
python -m research.armillary.publication --check
python -m research.armillary.release
python -m research.armillary.external.tables --check
```

To rebuild the two offline viewers, choose new output paths and run the commands below. The [training viewer](atlas.py) shows the design comparisons. The [CPU viewer](external/viewer.py) shows both Headwaters test tasks and seven historical panels. You can switch between case recovery and the mean across groups, then compare accuracy and elapsed time.

```sh
python -m research.armillary.atlas armillary.html
python -m research.armillary.external.viewer results.html
```

The [training table](evidence/study.csv) includes prediction summaries and diagnostic controls. The [benchmark table](external/panels.csv) contains one row per panel and method. Neither includes molecular structures or individual test predictions.

## Environment

The full replay requires the original private [Jade](../rapids/REPRODUCE.md) and [Truss](../keystone/REPRODUCE.md) development caches. The anonymous evidence in this directory supports a separate recount without either cache. Run the docking steps on Linux x86-64 with RDKit 2024.09.6, NumPy 1.26.4 and SciPy 1.13.1. Geometry and physical checks use the separate Headwaters scoring environment with RDKit 2024.09.1, PoseBusters 0.4.4 and the original configuration digest. The two environments have separate Python interpreters. Install the system zstd library. Cached binary records contain private training poses and scores.

Use one BLAS thread per worker. Build the research extensions with the model interpreter. Change the number of workers for local resources.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
python -m docking.tributary.build
for m in key skin trellis chime
do
    python -m docking.keystone.build "$m"
done
python -m research.armillary.build meridian
python -m research.armillary.build asterism
python -m research.armillary.build sextant
python -m research.armillary.build gimbal
python -m research.armillary.build parhelion
python -m research.armillary.build penumbra
python -m research.armillary.build oriel
python -m research.armillary.build sundog
python -m research.armillary.build libration
python -m research.armillary.build frostline
python -m unittest discover -s tests -p test_armillary.py
```

The Linux development searches have a platform-specific replay requirement. Two trial searches on Apple Silicon produced different raw pose counts. A changed search cannot reuse distance labels from these archives.

## Previous training records

Use Bash and absolute paths. `KIT` names the verified five-file training handoff. `JADE` holds the Jade training run with `jasper`. `TRAIN` holds the Truss development workspace with the purged double exclusions, fitted scores, faultline input measurements, pose records and physical verdicts. `PROVENANCE` holds the frozen Truss training evidence including `clocktruss.json`, `truss-fit.json` and `reach`. `MODEL` and `SCORE` are the Python executables in the two environments. Put the pinned Headwaters version of `docking_benchmarks` on the scorer's Python path. Choose a new private work directory `R` and set `WORKERS` for the machine.

```sh
set -eu
umask 077
mkdir "$R"
mkdir "$R/analysis"
model() { "$MODEL" -m "research.armillary.$1" "${@:2}"; }
score() { "$SCORE" -m "research.armillary.$1" "${@:2}"; }
model samples "$KIT" "$JADE" "$TRAIN" "$R/cache"
model outcomes "$KIT" "$JADE" "$TRAIN" "$R/cache" "$R/analysis/bounds.json"
model pilot "$KIT" "$TRAIN" "$R/cache" "$R/pilot.json"
model astrolabe "$KIT" "$R/cache" "$R/ranges"
model crossbeam "$KIT" "$R/cache" "$R/ranges" "$R/crossbeam.json"
model measure "$KIT" "$R/cache" "$R/fields" --workers "$WORKERS"
for name in compass sidereal
do
    model "$name" "$KIT" "$JADE" "$TRAIN" "$R/cache" "$R/fields" "$R/$name.json"
done
for name in pilot crossbeam compass sidereal
do
    model outcomes "$KIT" "$JADE" "$TRAIN" "$R/cache" "$R/analysis/$name.json" --choices "$R/$name.json"
done
```

## Rebuild all six searches and the second-stage comparisons

Each new raw archive must reproduce both the archived first pose and the original Reach search. `quadrant` verifies those identities before attaching training labels. `eclipse` seals indices before its geometry calculation. `azimuth` applies the original motion model, constructs the single and double exclusion lists, and checks Truss again.

```sh
model ephemeris "$KIT" "$JADE" "$TRAIN" "$PROVENANCE" "$R/cache" "$R/ephemeris"
model orrery "$KIT" "$R/ephemeris/control.json" "$R/orrery" --workers "$WORKERS"
score quadrant "$KIT" "$R/ephemeris" "$R/orrery" "$R/quadrant" --workers "$WORKERS"
model equinox "$KIT" "$R" "$R/equinox.json"
model eclipse "$KIT" "$R" "$R/eclipse-pred.json" --workers "$WORKERS"
model eclipse "$KIT" "$R" "$R/eclipse.json" --predictions "$R/eclipse-pred.json"
model azimuth "$KIT" "$R" "$R/equinox.json" "$R/azimuth" --workers "$WORKERS"
model reseal "$KIT" "$R/ephemeris" "$R/cache" "$R/ephemeris/archived.npz"
score reseal "$KIT" "$R/ephemeris" "$R/ephemeris/archived.npz" "$R/ephemeris/scoring.json"
score apogee "$KIT" "$R" "$R/apogee" --workers "$WORKERS"
model sundial "$KIT" "$R" "$R/early" --proxy
model bezel "$KIT" "$R" "$R/early" "$R/bezel.json"
model navigator "$KIT" "$R" "$R/early" "$R/navigator.json" --legacy "$TRAIN"
model sextant "$KIT" "$R" "$R/early" "$R/sextant" --workers "$WORKERS"
model longitude "$KIT" "$R" "$R/early" "$R/longitude.json"
model parallax "$KIT" "$R" "$R/early" "$R/parallax.json"
model gimbal "$KIT" "$R" "$R/early" "$R/gimbal.json" --legacy "$TRAIN"
```

The two RDKit versions produced different SDF bytes for 251 original predictions. `reseal` reserializes the archived coordinates in each environment and associates each check with its version. All 4,469 original decisions must reproduce. The first pass fits with symmetry-aware RMSD ≤ 2 Å and a clearance ratio ≥ 0.75. The held blocks contain no labels. Only the separate physical recount defines a reported success. The second pass repeats the matched experiments using the full fitting verdicts.

```sh
score nadir "$KIT" "$R" "$R/nadir" --workers "$WORKERS"
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/bezel.json" "$R/analysis/bezel.json" --include-bounds
for name in navigator longitude parallax gimbal
do
    model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/$name.json" "$R/analysis/$name.json"
done
```

Every pose outside the distance threshold already fails the combined endpoint. The physical evaluator also checks borderline distances through 2.001 Å. Only an identical Truss SDF may inherit its original verdict. The run fails on a changed geometry classification or missing check.

## Match candidates across search depths

The router has no access to any pose in its input-only trials. The selectors can inspect the candidates from each list. For the geometry of the proposed contacts, `polaris` recomputes each expert's energy on the same coordinates. Log both the time to generate the lists and the extra time spent fitting or using them. Never infer single-query latency from these batch jobs.

```sh
model chronicle "$KIT" "$R" "$JADE" "$TRAIN" "$R/chronicle.json"
model mariner "$KIT" "$R/mariner.json" --workers "$WORKERS"
model polaris "$KIT" "$R" "$R/polaris" --workers "$WORKERS"
model parhelion "$KIT" "$R" "$R/parhelion" --workers "$WORKERS"
model atomtargets "$KIT" "$R" "$R/atomtargets"
model ambit "$KIT" "$R" "$R/ambit" --index
score ambit "$KIT" "$R" "$R/ambit"
compare_lists() {
    local method="$1" name="$2"
    shift 2
    local flags=() grade=()
    if [[ "$method" == glintmap ]]
    then
        method=glint
        flags+=(--matching)
    fi
    if [[ "$name" == portolan ]]
    then
        grade+=(--include-bounds)
    fi
    model "$method" "$KIT" "$R" "$R/polaris" "$R/$name.json" "${flags[@]}" "$@"
    model observatory "$KIT" "$R" "$TRAIN" "$JADE" "$R/$name.json" "$R/analysis/$name.json" "${grade[@]}" "$@"
}
for method in portolan transit telltale glint glintmap
do
    compare_lists "$method" "$method"
done
```

Both Glint fits share the same 7,086,495 local environments and the same candidate ordering. The auxiliary targets use training atoms only. The second calculation follows the serialized matching rule in [Ambit](PARHELION.md). Only the fitting labels change. A second physical pass, `gloaming`, applies all 20 checks to eligible training proposals before a separate run with `--joint`. The check-side grades stay fixed for both fits.

```sh
score gloaming "$KIT" "$R" "$R/gloaming" --workers "$WORKERS"
for method in portolan transit telltale glint glintmap
do
    compare_lists "$method" "${method}joint" --joint
done
```

## Refit before the first cut

The memory-mapped core and extra terms occupy about 24 GB. The reciprocal surface measurements add about 7 GB. Keep these on the same local volume as the raw archives during the study. A full rebuild can read the original archives directly. A replay in a second location must reproduce the hash of every compressed search before it can reuse any of the existing distances. The final `firmament` step verifies all arrays.

```sh
model firmament "$KIT" "$R" "$R/firmament" --workers "$WORKERS"
model apsis "$KIT" "$R" "$R/apsis" --workers 4
model heliograph "$KIT" "$R" "$R/apsis" "$R/heliograph" --workers "$WORKERS"
model heliograph "$KIT" "$R" "$R/apsis" "$R/heliograph" --score "$R/heliograph.json"
model solstice "$R/heliograph" "$R/transfer.json"
model solstice "$R/heliograph" "$R/transfer.json" --place "$KIT" "$R" "$R/apsis" "$R/solstice" --workers "$WORKERS"
score daybreak "$KIT" "$R" "$R/solstice" "$R/daybreak" --workers "$WORKERS"
model daybreak "$KIT" "$R" "$R/solstice" "$R/daybreak" --analysis "$TRAIN" solstice

model penumbra "$KIT" "$R" "$R/penumbra" --workers "$WORKERS"
model lumen "$KIT" "$R" "$R/lumen-fit.json"
model lumen "$KIT" "$R" "$R/lumen-fit.json" --propose "$R/lumen" --workers "$WORKERS"
model lumen "$KIT" "$R" "$R/lumen-fit.json" --propose "$R/lumen" --score "$R/lumen.json"
```

The first score comparison is geometric. It uses unchanged coordinates from the raw search. The comparison after motion uses the pinned full evaluator on the actual selected poses. Scores pass from one step to the next through files with content digests. Never substitute a geometric hit count for a valid first pose.

## Diagnose the missed cases

These reports consume the physical verdicts of already frozen training alternatives. They cannot feed the fitting code. The first partitions misses by where an answer is still available. The second compares the Truss pose to the first valid alternative among the five it considered. One pairing preserves elements and one ignores them. Both use one position exactly once and leave the receptor frame fixed.

```sh
model transitions "$KIT" "$R" "$TRAIN" "$JADE" "$R/census.json"
model silhouette "$KIT" "$R" "$TRAIN" "$R/silhouette.json"
```

## Evaluate masked atomic environments and plane contacts

The two Oriel measurements have separate inputs. One subprocess produces training examples at measured atom positions, small displacements and the first sample from three unfitted searches. The other visits only the predicted poses. The 15 partitions consist of five single exclusions and ten double exclusions. Each learns three chemical models. No model is fitted to any query it supplies to the next stage.

```sh
model oriel "$KIT" "$R" "$R/oriel-learn" --fit --workers "$WORKERS"
model oriel "$KIT" "$R" "$R/oriel" --workers "$WORKERS"
model oculus "$KIT" "$R" "$R/oculus" --workers 3
model roseglass "$KIT" "$R" "$R/oculus" "$R/roseglass.json"
model sundog "$KIT" "$R" "$R/sundog" --workers "$WORKERS"
model arc "$KIT" "$R" "$R/arc.json"
for name in roseglass arc
do
    model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/$name.json" "$R/analysis/$name.json"
done
```

The angular ablations use the same orientation table and selector code. The control predictions must agree on every query. Oriel also measures the value of scoring with the atomic model alone, without a fitted selector. This comparison still counts the coefficients that produced the poses.

```sh
model coronet "$KIT" "$R" "$R/coronet.json"
model roseglass "$KIT" "$R" "$R/oculus" "$R/roseglassjoint.json" --joint
model arc "$KIT" "$R" "$R/arcjoint.json" --joint
for name in coronet roseglassjoint arcjoint
do
    model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/$name.json" "$R/analysis/$name.json"
done
```

`coronet` first reproduces every archived orientation from the individual models. The two `--joint` comparisons refit their selectors after replacing the fitting labels. The original study header stays attached to the same proposals. Each model stores the digest of the replacement labels as well.

## Test controlled rotations

Keep the augmented placements separate from all inference data. `janus` opens training references to construct supervision and `opposition` measures the symmetry-aware distances. `vesper` fits the empirical models with each eligible single and double exclusion. `vane` applies their coefficient tables to the independent lists. It uses the training measurements' digests to verify the fits. The feature columns used in the score come entirely from the candidate pose.

```sh
model janus "$KIT" "$R" "$R/janus" --workers "$WORKERS"
score opposition "$KIT" "$R/janus" "$R/opposition" --workers "$WORKERS"
model vesper "$KIT" "$R" "$R/vesper.json"
model vane "$KIT" "$R" "$R/vane.json"
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/vane.json" "$R/analysis/vane.json"
model vane "$KIT" "$R" "$R/vanejoint.json" --joint
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/vanejoint.json" "$R/analysis/vanejoint.json"
```

## Score aromatic groups before choosing orientations

The `horizon` command evaluates every pose in the same unrefined searches. `alidade` verifies a refit of the original potential and retains the coefficients of the expanded models. `sunline` freezes the spatial votes in a separate directory. Run the score step afterward.

```sh
model horizon "$KIT" "$R" --workers "$WORKERS"
model alidade "$KIT" "$R" "$R/alidade.json"
model sunline "$KIT" "$R" "$R/alidade.json" "$R/sunline" --workers "$WORKERS"
model sunline "$KIT" "$R" "$R/alidade.json" "$R/sunline" --score "$R/sunline.json"
```

## Learn and test a local correction

The `epicycle` step uses the scorer's atom matching for motion targets. Each accepted training displacement must reproduce the corresponding stored RMSD within 0.000001 Å. `pendulum` fits two sources of supervision and their combination under the same 15 exclusions. `clockwork` checks the original first pose byte for byte before applying a correction. The 14 geometries per case include unchanged Truss, a second Eddy step and 12 versions of the new update. Each evaluation still counts one first pose per query.

```sh
score epicycle "$KIT" "$R/epicycle" --workers "$WORKERS"
model pendulum "$KIT" "$R" "$R/pendulum.json" --workers "$WORKERS"
model clockwork "$KIT" "$R" "$R/pendulum.json" "$R/clockwork" --workers "$WORKERS"
score ruler "$KIT" "$R" "$R/clockwork" "$R/ruler" --workers "$WORKERS"
model hairspring "$KIT" "$R" "$R/clockwork" "$R/ruler" "$R/clockwork-stats.json" --out "$R/hairspring"
if [[ -f "$R/hairspring/manifest.json" ]]
then
    score daybreak "$KIT" "$R" "$R/hairspring" "$R/noon" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring" "$R/noon" --analysis "$TRAIN" hairspring
fi
```

The geometry screen and its [selection rule](LIBRATION.md) determine whether the extra physical check is warranted. No validation case enters the fit or the selection. The geometry-only archive uses the actual Truss first pose as its control. The earlier unrefined comparisons have a different control.

## Separate the shape of the search region from the protein

`caliper` records opposite-face and centroid measurements for the unmodified box and two perturbations. `seamark` changes only the additional columns when measuring sensitivity. The existing search placements stay fixed. `aperture` tests the same descriptors on the full raw pool.

```sh
model caliper "$KIT" "$R" "$R/caliper"
model seamark "$KIT" "$R" "$R/seamark.json"
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/seamark.json" "$R/analysis/seamark.json"
for stage in measure fit predict score
do
    model aperture "$KIT" "$R" "$stage" --workers "$WORKERS"
done
```

## Estimate the local packing of protein atoms

`frostline` normalizes the protein measurements and computes a second, permuted version within each atom class. The packing observations must agree exactly in the two versions. For a residue with index set `I`, the leave-out residual comes from solving `(Iₙ − Hᵢᵢ) rᵢ = eᵢ`, where `H` is the full ridge smoother and `e` its residual. The regression has 25 columns and uses a fixed penalty for all residue deletions within that receptor. A unit test refits individual subsets and compares the results. This does not require a training database at prediction time.

```sh
model frostline "$KIT" "$R" "$R/frostline" --workers "$WORKERS"
model hoarfrost "$KIT" "$R" "$R/hoarfrost.json"
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/hoarfrost.json" "$R/analysis/hoarfrost.json"
model hoarfrost "$KIT" "$R" "$R/hoarfrostjoint.json" --joint
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/hoarfrostjoint.json" "$R/analysis/hoarfrostjoint.json"
```

## Audit the fitting labels

```sh
model label_audit "$KIT" "$R" "$R/labels.json"
```

The check counts include every candidate used under a different exclusion. The number of evaluator calls can be lower when multiple placements produce the same bytes for one query. The fast filter combines geometry with a clearance cutoff. Report false positives and false negatives separately. The labels used to report performance already included every physical check.

## Test whether redocking biases the representation of the pocket

The task label is available to `estuary` only for accumulating separate normal equations on the training side. After fitting, the coefficient matrix used for either task contains only the common terms. The same shared score is applied to all cases. The control must reproduce every original placement in its top 48 and its first spatial vote.

```sh
model estuary "$KIT" "$R" "$R/estuary-fit.json" --workers "$WORKERS"
model estuary "$KIT" "$R" "$R/estuary-fit.json" --predict "$R/estuary" --workers "$WORKERS"
model estuary "$KIT" "$R" "$R/estuary-fit.json" --predict "$R/estuary" --score "$R/estuary.json"
model ebb "$KIT" "$R" "$R/ebb" --workers "$WORKERS"
score daybreak "$KIT" "$R" "$R/ebb" "$R/breakers" --workers "$WORKERS"
model daybreak "$KIT" "$R" "$R/ebb" "$R/breakers" --analysis "$TRAIN" ebb
```

The geometric comparison selects `expanded.weak`. The training fit for this model has 609 shared coefficients and 42 auxiliary coefficients, of which only the first 609 enter the deployed energy. The motion and selector use the original 390 coefficients. The full first-pose calculation uses 999 fitted values.

## Combine orientation and local motion

First test the fitted displacement as a score on the raw proposals. Then apply it to the actual first pose chosen by the ring model. `reprise` checks each reused pose against the earlier serialized output. Any changed pose needs its own evaluation.

```sh
model syzygy "$KIT" "$R" "$R/syzygy-fit.json" --workers "$WORKERS"
model syzygy "$KIT" "$R" "$R/syzygy-fit.json" --predict "$R/syzygy" --workers "$WORKERS"
model syzygy "$KIT" "$R" "$R/syzygy-fit.json" --predict "$R/syzygy" --score "$R/syzygy.json"
model escapement "$KIT" "$R" "$R/escapement" --workers "$WORKERS"
score reprise "$KIT" "$R" "$R/hairspring" "$R/noon" "$R/escapement" "$R/seeds"
score daybreak "$KIT" "$R" "$R/escapement" "$R/hourglass" --workers "$WORKERS" --seeds "$R/seeds"
model daybreak "$KIT" "$R" "$R/escapement" "$R/hourglass" --analysis "$TRAIN" escapement
```

Next expose the selector to local gradients and the response to small perturbations. `analemma` tests the change in selection alone. `balance` also moves the selected ligand. The same fitted potential supplies the descriptors and the final correction.

```sh
model gnomon "$KIT" "$R" "$R/gnomon" --workers "$WORKERS"
model analemma "$KIT" "$R" "$R/analemma.json"
model verify "$KIT" "$R" "$TRAIN" "$R/early" "$R/analemma.json" "$R/analysis/analemma.json"
model balance "$KIT" "$R" "$R/balance" --workers "$WORKERS"
score reprise "$KIT" "$R" "$R/escapement" "$R/hourglass" "$R/balance" "$R/balance-seed"
score daybreak "$KIT" "$R" "$R/balance" "$R/plummet" --workers "$WORKERS" --seeds "$R/balance-seed"
model daybreak "$KIT" "$R" "$R/balance" "$R/plummet" --analysis "$TRAIN" balance
```

The [late correction comparison](PERIHELION.md) has a geometric qualification step. `ecliptic` requires an improvement over `base.whole` on both the number of cross-docks and the average across protein groups. Only `base.rigid` qualified in this run.

```sh
model perihelion "$KIT" "$R" "$R/perihelion.json" --workers "$WORKERS"
model seasons "$KIT" "$R" "$R/seasons" --workers "$WORKERS"
score ruler "$KIT" "$R" "$R/seasons" "$R/ecliptic" --workers "$WORKERS"
model ecliptic "$KIT" "$R" "$R/seasons" "$R/ecliptic" "$R/seasons-stats.json" --out "$R/hairspring-late"
if test -d "$R/hairspring-late"
then
    score daybreak "$KIT" "$R" "$R/hairspring-late" "$R/fall" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring-late" "$R/fall" --analysis "$TRAIN" hairspring-late
fi
```


## Train on the final pose

Follow [Kepler](KEPLER.md) to correct all available orientations in slots one through nine. `zodiac` measures every distance and checks each distinct serialized pose within 2.001 Å. More distant proposals already fail the joint endpoint. The fitting loader reads only the double-exclusion labels, with held distances and verdicts hidden. `equator` verifies previously evaluated control decisions against the new coordinates and physical checks before reporting any result.

```sh
model zenith "$KIT" "$R" "$R/zenith" --workers "$WORKERS"
model refract "$KIT" "$R" "$R/refract" --workers "$WORKERS"
model constellation "$KIT" "$R" "$R/constellation" --workers "$WORKERS"
score zodiac "$KIT" "$R" "$R/zodiac" --workers "$WORKERS"
model dial "$KIT" "$R" "$R/dial.json"
model kepler "$KIT" "$R" "$R/kepler.json" --workers "$WORKERS"
model equator "$KIT" "$R" "$TRAIN" "$R/dial.json" "$R/analysis/dial.json" --diagnose
model equator "$KIT" "$R" "$TRAIN" "$R/kepler.json" "$R/analysis/kepler.json"
```

For two scoring workers, replace only the `score zodiac` line with the commands below. Share the same archive and partition file. The two `--part` jobs may run concurrently. The merge checks the partitions and calls the same complete evaluator, reusing exactly one saved result per case.

```sh
score solaria "$KIT" "$R" "$R/split-plans.json" --cut 1730
score solaria "$KIT" "$R" "$R/split-plans.json" --out "$R/western" --part 0 --workers "$WORKERS"
score solaria "$KIT" "$R" "$R/split-plans.json" --out "$R/eastern" --part 1 --workers "$WORKERS"
score solaria "$KIT" "$R" "$R/split-plans.json" --out "$R/zodiac" --seeds "$R/western" "$R/eastern"
```


## Audit the remaining errors and measure latency

`lunation` uses the outcomes only after Kepler's decisions are sealed. A miss with a better alternative, an invalid pose and a displaced pose are overlapping diagnostics. The three distance bands within the first group partition those misses exactly.

```sh
model lunation "$KIT" "$R" "$R/lunation.json"
model nocturnal "$R" "$R/timekit" --kit "$KIT"
model nocturnal "$R/timekit" "$R/time-smoke" --workers 7 --smoke
model nocturnal "$R/timekit" "$R/timings" --workers 7
```

The staging step verifies the fold models, chooses the original timing panels and writes files for the three permitted inputs. Each command reads one fold model. It gets no archive of candidate poses. The timer starts before process creation and stops after the process has written its SDF and exited. Stage creation, scoring and the output hash check are outside it. A mismatch stops the experiment.

The two samples are 160 cross-docks and one per protein group (92). They have two cases in common. Run each method once per distinct case and reuse the two overlapping times in the appropriate summaries. The smoke test is separate. Seven commands run concurrently with the numerical thread counts set to one. The bootstrap uses 10,000 resamples of the same cases for each pair of methods and compares the means. The setting is intended to represent concurrent CPU batch work. It does not measure single-process latency on an idle host.

## Fit corrected orientations as a set

The [Pleiades comparison](PLEIADES.md) treats a correct first pose as a choice from the set of physically valid alternatives. [Tellurion](TELLURION.md) lets the linear coefficients for a subset of the contacts change with the input. It must reproduce Kepler when the slopes are constant. Both read the restricted fitting stream created by `zodiac`. As a check on this separation, neither fit requires the `check.json` or `check-source.json` files in that directory.

```sh
for name in pleiades tellurion
do
    model "$name" "$KIT" "$R" "$R/$name.json" --workers "$WORKERS"
    model equator "$KIT" "$R" "$TRAIN" "$R/$name.json" "$R/analysis/$name.json"
done
```

## Move the placements before voting

[Cassini](CASSINI.md) reuses the motion weights both for the displacement and as part of a second score. It verifies the original top 48 under each energy before applying the new steps. The study uses the same output serializer as Truss. Balance must also agree within 10⁻⁹ Å on each coordinate.

```sh
model cassini "$KIT" "$R" "$R/cassini" --workers "$WORKERS"
score ruler "$KIT" "$R" "$R/cassini" "$R/cassini-dist" --workers "$WORKERS"
model ecliptic "$KIT" "$R" "$R/cassini" "$R/cassini-dist" "$R/cassini-stats.json" \
    --control balance --exclude --out "$R/hairspring-cassini"
if test -f "$R/hairspring-cassini/manifest.json"
then
    score daybreak "$KIT" "$R" "$R/hairspring-cassini" "$R/cassini-checks" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring-cassini" "$R/cassini-checks" --analysis "$TRAIN" hairspring-cassini
fi
```

To run disjoint batches while transferring the archived inputs, pass `--subset path.json` to `cassini` for each batch. Each JSON file is an array of distinct zero-based indices in training order. Use `model cassini "$KIT" "$R" "$R/cassini" --merge "$R/part-1" "$R/part-2"` with all the completed batch directories. Keep them on one filesystem. The merge verifies each checksum and exact coverage.

## Adapt the initial energy

[Latitude](TELLURION.md) fits the same Reach placement records as the 609-term control. Each multiplier for the query and empty pocket uses only the three input files. The dispersion variant also measures variation within one query's unfitted search results. The geometric screen advances up to two variants. `tropic` applies the original motion and selector plus the Balance combination to the advancing scores.

```sh
model latitude "$KIT" "$R" "$R/latitude-fit.json" --workers "$WORKERS"
model latitude "$KIT" "$R" "$R/latitude-fit.json" --predict "$R/latitude" --workers "$WORKERS"
model latitude "$KIT" "$R" "$R/latitude-fit.json" --predict "$R/latitude" --score "$R/latitude.json"
if "$MODEL" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["selected"])' "$R/latitude.json"
then
    model tropic "$KIT" "$R" "$R/tropic" --workers "$WORKERS"
    score daybreak "$KIT" "$R" "$R/tropic" "$R/tropic-checks" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/tropic" "$R/tropic-checks" --analysis "$TRAIN" tropic
fi
```


## Test agreement and coordinate changes

[Almagest](ALMAGEST.md) reproduces each selector from its fitted coefficients. The three selectors can share one set of first-stage searches. `aphelion` compares positions proposed by each score, keeping all other parts of the method fixed.

```sh
model almagest "$KIT" "$R" "$R/almagest.json"
model equator "$KIT" "$R" "$TRAIN" "$R/almagest.json" "$R/analysis/almagest.json"

compare_changes() {
    study="$1"
    shift
    model "$study" "$KIT" "$R" "$R/$study" --workers "$WORKERS"
    score ruler "$KIT" "$R" "$R/$study" "$R/$study-dist" --workers "$WORKERS"
    model conjunction "$KIT" "$R" "$R/$study" "$R/$study-dist" "$R/$study-stats.json" \
        --out "$R/hairspring-$study" --controls "$@"
    if test -f "$R/hairspring-$study/manifest.json"
    then
        score daybreak "$KIT" "$R" "$R/hairspring-$study" "$R/$study-checks" --workers "$WORKERS"
        model daybreak "$KIT" "$R" "$R/hairspring-$study" "$R/$study-checks" \
            --analysis "$TRAIN" "hairspring-$study"
    fi
}
compare_changes aphelion smooth agree majority
```

[Copernicus](COPERNICUS.md) uses the geometry of the training positions to fit a movement. `deferent` forms one quadratic for each eligible starting orientation. The 37,110 examples include the separate exclusions for fitting downstream models. `galileo` must reproduce all unmodified Aphelion controls before reporting a change.

```sh
model deferent "$KIT" "$R" "$R/deferent" --workers "$WORKERS"
model copernicus "$KIT" "$R" "$R/copernicus.json" --workers "$WORKERS"
compare_changes galileo smooth agree
```

`sandglass` saves the normal equations for the final motion fit. It independently reproduces the five excluded models. No development model uses the combined equations.

```sh
model sandglass "$KIT" "$R" "$R/sandglass" --workers "$WORKERS"
```

## Combine motion before ranking with a correction afterward

Halley compares changes to the support used by the final motion. For a shorter rerun, `reprise` can seed `halley-checks` from `aph-checks`. This only copies a case when every unrounded coordinate array matches and the evaluator and environment agree. The full commands below run the physical checks directly.

[Titan and Rhea](RHEA.md) first reproduce the Cassini decision, then compare the full and reduced selectors. The control reconstruction must match before measuring a change. Clepsydra stores the training equations for the second placement score. Its five individual fits must reproduce the purged models.

```sh
compare_changes halley smooth agree majority
model dissent "$KIT" "$R" "$TRAIN" "$R/dissent.json"
model clepsydra "$KIT" "$R" "$R/clepsydra" --workers "$WORKERS"
model enceladus "$KIT" "$R" "$R/enceladus.json"
model titan "$KIT" "$R" "$R/titan" --workers "$WORKERS"
compare_changes rhea flow
```

## Separate search depth from conformer diversity

[Gemini](GEMINI.md) changes either the seed alone or the seed and the initial conformers. Castor reads and checks the original searches. Pollux runs both additional blocks. Saros verifies the controls before Gemini combines the votes. Umbriel sends the matched group and case leaders and every numerically eligible candidate to the physical checks.

```sh
for name in castor pollux saros gemini
do
    model "$name" "$KIT" "$R" "$R/$name" --workers "$WORKERS"
done
model sextile "$KIT" "$R" "$R/sextile.json"
score ruler "$KIT" "$R" "$R/gemini" "$R/gemini-dist" --workers "$WORKERS"
model umbriel "$KIT" "$R" "$R/gemini" "$R/gemini-dist" "$R/gemini-stats.json" \
    --controls agree smooth majority flow flow9 residual planes physical --out "$R/hairspring-gemini"
model sampling "$KIT" "$R" "$R/sampling.json" --geometry
if test -f "$R/hairspring-gemini/manifest.json"
then
    score daybreak "$KIT" "$R" "$R/hairspring-gemini" "$R/gemini-checks" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring-gemini" "$R/gemini-checks" --analysis "$TRAIN" hairspring-gemini
fi
```

[Sextile](sextile.py) refits six orientation scores independently in all five folds and compares them to the deployed coefficients for that fold. This check uses the inner fitting observations only. In [the recorded run](evidence/sextile.json) the largest absolute difference in any coefficient was below 4 × 10⁻⁹.

The sampling audit counts the repeat once whenever the conformer generator could not supply an additional shape. It verifies that those exact repeats leave the choices unchanged. `o` denotes the original searches, `r` a repeat with new seeds, and `c` new conformers with the same seeds as the repeat. An `or-oc` comparison keeps the original searches and changes only the starting conformers of the second block. These paired comparisons describe geometry alone.

## Fit one score across both orientation lists

[Twilight](TWILIGHT.md) starts with the original six searches. `nightfall` reconstructs the second placement score with all 15 exclusions. `twilight` regenerates both lists and verifies every held Cassini orientation. The distance calculation only scores fitting lists. For an example assigned to B that is eligible for the model in A, its distance belongs to the A column and the placement uses the A and B exclusions together. The B column stays empty.

```sh
model nightfall "$KIT" "$R" "$R/nightfall.json" --workers "$WORKERS"
model twilight "$KIT" "$R" "$R/twilight" --workers "$WORKERS"
score afterglow "$KIT" "$R" "$R/afterglow" --workers "$WORKERS"
model rayleigh "$KIT" "$R" "$R/rayleigh" --workers "$WORKERS"
model bluehour "$KIT" "$R" "$R/bluehour" --workers "$WORKERS"
score ruler "$KIT" "$R" "$R/bluehour" "$R/bluehour-dist" --workers "$WORKERS"
model umbriel "$KIT" "$R" "$R/bluehour" "$R/bluehour-dist" "$R/bluehour-stats.json" \
    --controls first flow both --out "$R/hairspring-bluehour"
if test -f "$R/hairspring-bluehour/manifest.json"
then
    score daybreak "$KIT" "$R" "$R/hairspring-bluehour" "$R/bluehour-checks" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring-bluehour" "$R/bluehour-checks" --analysis "$TRAIN" hairspring-bluehour
fi
```

## Combine both placement scores and independent searches

[Moonbow](MOONBOW.md) uses the same four fitted choices across search subsets. `moonrise` seals the joint weights, fitting memberships and original pose hashes from the six searches. It needs the complete Twilight study. The subsequent two steps use that file and the earlier Castor and Pollux outputs. Neither reads the experimental ligand coordinates. Moonbow requires four unchanged control predictions on each of the 4,469 cases.

```sh
model moonrise "$KIT" "$R" "$R/moonrise.json"
model moonpool "$KIT" "$R" "$R/moonpool" --workers "$WORKERS"
model moonbow "$KIT" "$R" "$R/moonbow" --workers "$WORKERS"
score ruler "$KIT" "$R" "$R/moonbow" "$R/moonbow-dist" --workers "$WORKERS"
model umbriel "$KIT" "$R" "$R/moonbow" "$R/moonbow-dist" "$R/moonbow-stats.json" \
    --controls balance residual planes joint --out "$R/hairspring-moonbow"
if test -f "$R/hairspring-moonbow/manifest.json"
then
    score daybreak "$KIT" "$R" "$R/hairspring-moonbow" "$R/moonbow-checks" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring-moonbow" "$R/moonbow-checks" --analysis "$TRAIN" hairspring-moonbow
fi
```

## Test a second independent set of conformers

[Auriga](AURIGA.md) adds a second set of conformers to the existing search budget comparison. `capella` verifies that regenerating the first set gives the recorded counts. It schedules the longest queries first and can resume a partial job with `--resume`. `auriga` verifies five first-pose controls per case. The suffixes `od`, `ocd` and `orcd` indicate up to 12, 18 and 24 searches respectively. The letter `d` denotes the new conformer set.

```sh
model capella "$KIT" "$R" "$R/capella" --workers "$WORKERS"
model auriga "$KIT" "$R" "$R/auriga" --workers "$WORKERS"
score ruler "$KIT" "$R" "$R/auriga" "$R/auriga-dist" --workers "$WORKERS"
model umbriel "$KIT" "$R" "$R/auriga" "$R/auriga-dist" "$R/auriga-stats.json" \
    --controls agree smooth majority residual joint --out "$R/hairspring-auriga"
model odometer "$KIT" "$R" "$R/odometer.json"
if test -f "$R/hairspring-auriga/manifest.json"
then
    score daybreak "$KIT" "$R" "$R/hairspring-auriga" "$R/auriga-checks" --workers "$WORKERS"
    model daybreak "$KIT" "$R" "$R/hairspring-auriga" "$R/auriga-checks" --analysis "$TRAIN" hairspring-auriga
fi
```

The second set of starting conformers is `d`. The search counts in `odometer.json` collapse any repeated block before summing the number of placements available for each decision. For the geometry comparisons the control is the three-block pool `orc` for the same scoring rule. The calculation checks that adding an exact duplicate leaves the distances unchanged.

## Verify that the comparisons are complete

`pennant` checks the numerical criteria against the anonymous counts and then verifies each eligible row against the original physical comparison. It requires every study above, including all trials that advanced to physical checks. The output records an empty selection if no model qualifies. Run this on the model worker before opening validation.

```sh
model pennant "$KIT" "$R" "$R/selection.json" --add bluehour moonbow auriga
```

## Recount the tables without structures

The compressed files in `evidence` store only anonymous per-group counts, fold numbers and comparisons. Use a new directory for the recounted CSV files. These commands do not require the private datasets or binaries.

```sh
E=research/armillary/evidence
TEMP=$(mktemp -d)
python -m research.armillary.ledger "$TEMP/study.csv" "$E/groups.json.gz"
python -m research.armillary.ledger "$TEMP/geometry.csv" "$E/geometry.json.gz" --geometry
python -m research.armillary.ledger "$TEMP/motion.csv" "$E/motion.json.gz" --motion
for table in study geometry motion
do
    cmp "$TEMP/$table.csv" "$E/$table.csv"
done
```

The joint table uses Truss as control. Each row counts gains and losses on the same examples as that control. `prediction` denotes an implementable choice, `coverage` a choice made with knowledge of the outcome, `permutation` a shuffled comparison, and `sensitivity` a perturbation of the allowed input. In `geometry.csv` the control is the leading spatial vote before the first correction. In `motion.csv` it is the original Truss output, counted on geometry alone. The controls therefore have different success counts. The denominators stay fixed.

## Explore the results offline

The [study viewer](atlas.py) rebuilds the full comparison from the anonymous counts and checks the CSV byte for byte before writing an HTML file. It displays only rows labeled `prediction`. Use the task buttons to switch between cross-docking and redocking. Choose a row to see how much each protein group contributed, then use the arrow keys on the chart to inspect individual group counts. The group numbers have meaning only within each task. The initial order puts qualifying methods first. Select **Group average** to rank every method by the displayed task, including methods that missed the minimum hit count.

```sh
python -m research.armillary.atlas armillary.html
```

Open the resulting file in a browser. All the data are in the file. The viewer requires no server or external scripts.

## Check which model qualified

Run this check from the repository root with NumPy installed. It uses the anonymous counts in [evidence](evidence/) and needs no structures, experimental poses or trained model.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.armillary.audit
```

The audit rebuilds the three CSV files, checks the correspondence between distance counts and physical verdicts in each group, and verifies that every model that could still qualify after the distance screen received physical checks. It recalculates the order of the qualifying predictions from exact group fractions and compares it with the saved decision. This verifies the arithmetic and selection from the published aggregates. Checking individual coordinates requires the training inputs and the full procedure above.

## Check how much the results depend on the protein groups

`stability` reads the **completed selection**. It never fits or chooses a model. It measures the selected method's paired change relative to Truss under three changes to the sample.

1. Remove one protein group at a time. Repeat with one fold at a time and with all single-case groups removed. Keep the original predictions.
2. Draw 92 cross-docking groups with replacement, then compute the paired change for each method. For redocking draw 145 groups. Use the same draws across methods within a task.
3. For each draw take the largest absolute difference between a method's resampled change and its original change across **all** physically evaluated prediction rows. Report the 95th percentile of those maxima as a common margin on the group mean change. Repeat the analysis separately for each task.

This deliberately broad comparison shows how much further the estimates can move when many methods are considered. It holds the predictions fixed. It cannot account for new experiments inspired by earlier results, retraining on different data or approaches that were never evaluated physically. The independent check is to apply the frozen procedure on validation.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.armillary.stability
```

## From a qualified comparison to a standalone engine

The purpose of the replay is to catch differences between the research code and a standalone command. A cached placement or a contact table can make a scorer look faster than the complete command. It can also hide a difference in how the two programs select poses.

### Stage the five fold models

`telescope` reruns the study selection and requires the recorded winner. It exports only the coefficients needed by that recipe for each fold. For each case, it records the fold number and SHA-256 digests of the three input files and expected single-pose SDF. A separate Truss digest identifies the control. The standalone docking command receives only the three input paths and an output path.

```sh
model telescope "$KIT" "$R" "$R/selection.json" "$R/replay-input"
```

### Run fresh predictions

Use the same training environment on Linux x86-64. Build the inference modules alongside the training modules. The training worker also uses `python -m docking.keystone.build chime` for the shared fit. Saros does not need `chime` for prediction.

```sh
python -m docking.tributary.build
python -m docking.keystone.build key skin trellis
python -m docking.saros.build
model astrometry "$KIT" "$R/replay-input" "$R/replay-smoke" --workers 5 --smoke
model astrometry "$KIT" "$R/replay-input" "$R/replay" --workers "$WORKERS"
```

Each command runs in a new temporary directory. We use one numerical thread per invocation. The Python process in isolated mode starts with exactly three inputs and a new output path. Its model directory contains the inference modules and the matching fold coefficients. The parent compares the SDF bytes to the archived prediction. Any disagreement stops the replay.

The full run needs 4,469 Saros poses and 250 Truss poses. [Quartz](../quartz/clock.py) selects 160 cross-docks by a fixed hash of case ID and 92 by taking one from each protein group. Two cases occur in both samples. We randomize execution order deterministically. Wall time includes interpreter startup, loading the inputs and weights, conformer generation, search, scoring and output. Input extraction and checking output hashes are outside the timer. Each paired timing interval uses 10,000 draws of cases with replacement from the specified sample.

### Refit once and freeze

Only a complete replay permits the training fit. We refit the 999 shared coefficients from Headwaters. The Saros fitting code checks the result against the Truss model digest. The published weights never initialize a fit. [Sandglass](sandglass.py) accumulates the contact potential's normal equations on the training set. It reconstructs each of the five fold fits as a check. The full fit uses each training case once. The final orientation selectors use only predictions made outside each case's own training fold.

[Ballast](ballast.py) packages the input to the three shared fits from the training measurements. It needs the original nested `tandem` feature and label records in `TRAIN`. The staged directory contains the first search coordinates, the second search features and distances, and one excluded orientation list per training case. The second command runs after replay on the Linux worker. Give it that directory, the training handoff and replay records. The calculations use the original precision, chunk sizes and summation order.

```sh
model ballast stage "$KIT" "$R" "$TRAIN" "$R/ballast"
model ballast refit "$KIT" "$R/ballast" "$R/replay" "$R/base-fit" --workers "$WORKERS"
cmp "$R/base-fit/base.json" docking/keystone/truss.json
```

Return `base-fit` to the training directory before fitting the other terms.

```sh
model fit_saros "$KIT" "$R" "$R/replay-input" "$R/replay" "$R/refit" --control "$TRAIN"
```

`fit_saros` writes `model.json` and three receipts for training, inference source files and replay. The release stores the model in `docking/saros` and the receipts in `research/armillary/evidence`. Machine-specific differences in fitted floating-point values are possible. The archive checksum fixes the model that ran in evaluation.

### Rebuild the evaluated archive

These commands do not run a new evaluation. The first needs the release source and the standard library. The second needs Git history that contains the frozen commit.

```sh
python3 -BS -m research.tributary.snapshot saros saros.tar
commit=$(python3 -c 'import json; print(json.load(open("research/armillary/evidence/freeze.json"))["commit"])')
python3 -BS -m research.armillary.validation.freeze build/saros-rebuilt --revision "$commit"
cmp saros.tar build/saros-rebuilt/saros.tar
```

To try this archive on a single example, unpack it in a new directory, use the [pinned Linux inference packages](validation/infer-linux.lock) and run the three build commands above. The standalone command takes the same arguments as [the full package](../../docs/command-reference.md#saros).

### Check validation

The [frozen decision rule](RELEASE.md) compares Saros and Truss on the same cases, with every failure included. The Headwaters custodian separates the inputs from the scoring key. The [runner](validation/runner.py) checks the input digests on a fresh CPU worker. It runs twelve concurrent commands under an unprivileged account. The launcher denies network access and restricts the files a command can read. The timeout is 300 seconds per invocation. The custodian seals all returned outputs before scoring the first pose of each query. [Evaluation protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md)

```sh
python -m research.armillary.receipt
```

This check verifies the archive, coefficient counts and training provenance. It independently recomputes the validation results and paired intervals from anonymous group totals. Validation intervals use the custodian's Python random generator with seed 17 and 10,000 draws of protein groups. The training-fold tables use NumPy with the same seed and number of draws. The program checks the outcome of the rule whether the candidate passed or failed.

### Instructions for a Headwaters custodian

The public recount above needs no private inputs. These commands document the single submission on the private validation split. Reserve the scoring key for a separate host. The prediction host runs Ubuntu 24.04 x86-64 with Python 3.12, development headers, a C++17 compiler, `uv` and Linux Landlock. Place the pinned `reader.py`, `worker.py` and `validation.zip` in `/work/inputs`. Give the worker only these three files and `saros.tar`.

```sh
mkdir /work/frozen
tar xf saros.tar -C /work/frozen
cd /work/frozen
chmod 0555 /work/inputs
chmod 0444 /work/inputs/*
bash research/armillary/validation/setup.sh
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 -B \
    -m research.armillary.validation.runner
```

Return `/work/results/saros` to the custodian as `V`. Set `HEADWATERS` to the benchmark checkout at commit `0269e26500761a8e5057b8cf3cddfdf4036a3ce3`. Use `PACKET` for the validation ZIP path and `KEY` for its private scoring key archive. Seal the predictions before transferring them to the scoring host. Run the second command in the pinned Headwaters environment there. Return `scores` to the custodian. For the last command, set `TRUSS_VAL` to the archived [Truss validation](../keystone/REPRODUCE.md#validate-before-release) directory, and `JADE_VAL` to the earlier validation workspace with the Jade and control records.

```sh
bash "$HEADWATERS/headwaters.sh" seal "$PACKET" "$V/predictions" "$V/seal.json"
WORKERS=14 HW_PREFIX=/opt bash "$HEADWATERS/headwaters.sh" score \
    "$PACKET" "$KEY" "$V/predictions" "$V/seal.json" "$V/scores"
PYTHONPATH="$HEADWATERS" python3 -BS -m research.armillary.validation.report \
    "$V" "$TRUSS_VAL" "$JADE_VAL" research/armillary/evidence/freeze.json > validation-report.json
```

The report checks the prediction manifest, scoring configuration and matched controls. It retains anonymous group counts and the decision. Never retry a failed validation with a modified candidate.

## Verify the registered test

Validation passed before the custodian requested any test inputs. The [procedure](evidence/release/procedure.json) identifies the [Linux package lock](validation/infer-linux.lock). The [issue](evidence/release/issue.json) binds it to the command, worker settings, data suite and model archive. The build also contains the four-package manifest from the Truss sources. Saros uses the five-package Armillary manifest, which adds SciPy.

For the original submission the prediction host received only the frozen program, reader, worker and anonymous input packet. It ran the exact command `/work/frozen/isolated` on each case, with twelve concurrent workers, one numerical thread per invocation and a 300-second timeout. The worker ran as `nobody`. The custodian sealed the outputs and registered the seal before sending predictions to a separate scoring host. [Issuance and scoring procedure](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md#evaluate-a-frozen-release)

The [aggregate report](evidence/release/report.json) is public. The custodian can check that report against the existing submission without requesting a new issue or opening the answers. Set `RECORDS` to the submission directory containing `issued`, `procedure.json` and `final`, and `REGISTRY` to the permanent Headwaters release registry.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.release \
    "$RECORDS" "$REGISTRY" saros.tar checked-release.json
cmp checked-release.json research/armillary/evidence/release/report.json
```

The public check verifies the test protocol, event order, archive digest and internal consistency of the aggregates. The registry withholds per-case results. We cannot reconstruct a paired test interval from the two marginal intervals.

## Check the historical comparison

The [independent benchmark repository](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/reproduce.md) describes the source inputs and the corrected evaluation. Set `PRIMARY` to the directory containing the five prepared original panels and `COMPANIONS` to the one containing `astex-reverse` and `redocking`. Each panel directory needs its registered roster, fingerprints and `inputs`. `W` names a private working directory. The packer checks every entry against the historical exclusions in Headwaters. It excludes the expanded panels in full.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.external.pack \
    "$PRIMARY" "$COMPANIONS" "$W/staged"
PACKET_SHA=26647d9d5f941522ebdd0b148b58a57cdc66c5453b24e3119d77fea05ef6a6b1
echo "$PACKET_SHA  $W/staged/external.zip" | shasum -a 256 -c -
```

We used the same archived packet and [worker](../rapids/external/infer.py) as Truss and Jade. Each invocation received a receptor, one 3D query and a box. The custodian kept `order.json`, the case names and the experimental structures away from the worker.

On another fresh prediction host, unpack `saros.tar` into `/work/frozen` and run `bash research/armillary/validation/setup.sh` there. Place `external.zip` and `infer.py` in `/work/external` with read access for the unprivileged account. Set `PACKET_SHA` to the digest above.

```sh
cd /work/frozen
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 -B \
    /work/external/infer.py /work/external/external.zip /work/results/bench "$PACKET_SHA"
```

Return `bench` to `W`. Seal the outputs on the custodian host. Run the second command on a separate scoring host with copies of `staged`, `bench` and `seal.json`. `ANSWERS` contains the six panel answer directories and the original `posex_set.zip`. Return `scores` to the custodian. `TRUSS_PANELS` and `JADE_PANELS` refer to those engines' original packets, predictions, seals, logs and score tables.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.external.submission seal \
    "$W/staged" "$W/bench" "$W/seal.json"
WORKERS=14 SCORER_PYTHON=/opt/score/bin/python bash research/armillary/external/judge.sh \
    "$HEADWATERS" "$W" "$ANSWERS" "$W/scores"
PYTHONPATH="$HEADWATERS" python3 -B -m research.armillary.external.report \
    "$W" "$TRUSS_PANELS" "$JADE_PANELS" external-report.json
cmp external-report.json research/armillary/evidence/external.json
```

The comparison checks stored controls and bootstrap intervals against the independent evaluator. Bytewise comparison needs the original sealed submissions. New executions have different timing records and may vary by platform. To export only the public table of 56 panel and method combinations, run the following from the source root.

```sh
python -m research.armillary.external.tables --csv panels.csv
cmp panels.csv research/armillary/external/panels.csv
```
