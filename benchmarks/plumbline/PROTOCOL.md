# Reproduce the Plumbline experiments

For the current release start with [Leyden](galvani/README.md#reproduce-the-release). It adds a receptor-only calculation and a second scoring equation after the shortlist. That page shows how to reproduce the timed command, check the paired results and fit the additional coefficients.

The experiments answer two questions. Does a physical score pick better poses from a fixed set? How well does the complete docking command perform, including ligand preparation and search? Only the second experiment gives a per-method runtime.

Use Python 3.12, the [CPU dependencies](../requirements-cpu.txt) and a [release build](../../docs/installation.md) with `DOCKING_BUILD_POSE_REFINER=ON`. Work from the repository root. Set these variables in each prediction and training shell.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
W=benchmarks/plumbline/weights
R="$PWD/build/plumbline-repeat"
mkdir -p "$R"
```

## Independent structures for fitting

The [pair list](../box/training/roster.jsonl.gz) has 44,628 examples from 10,587 PDB entries. It assigns 32,663 examples to training and 11,965 to validation. The two partitions have disjoint protein accessions. The [overlap audit](../box/audit.py) excludes 2,437 benchmark PDB identifiers. Related proteins and ligands can still occur across datasets. Public benchmark results have informed development.

Prepare the [external corpus](../cpu/frontier/README.md) under `$R/corpus`, following the source datasets’ terms. Each pair specifies a query and a receptor. The [box generator](../box/generate.py) varies the center and dimensions during training. The engine receives only the six resulting numbers, the receptor and an independently prepared conformer. Training uses aligned crystal coordinates to label poses **after** the search. The validation runs report symmetry-aware RMSD alone.

```bash
P="$R/pools"
python -m benchmarks.plumbline.generate "$R/corpus" "$P" --workers 16 --limit 10000
python -m benchmarks.plumbline.encode "$R/corpus" "$P" --workers 8 --limit 10000
python -m benchmarks.plumbline.extend "$P" wake --workers 4 --limit 10000
python -m benchmarks.plumbline.extend "$P" caravel --corpus "$R/corpus" --workers 4 --limit 10000

python -m benchmarks.plumbline.fit "$P" "$R/pilot" --kinds lean core full --limit 2000 --ridge .085
python -m benchmarks.plumbline.fit "$P" "$R/small" --kinds skiff --limit 10000 --ridge .033
python -m benchmarks.plumbline.fit "$P" "$R/wake" --kinds full --add wake --limit 10000 --ridge .033
python -m benchmarks.plumbline.fit "$P" "$R/caravel" --kinds full --add wake caravel --limit 4800 --ridge .075
python -m benchmarks.plumbline.fit "$P" "$R/caravel10" --kinds full --add wake caravel --limit 10000 --ridge .033
python -m benchmarks.plumbline.fit "$P" "$R/tack" --kinds full --add wake caravel --limit 10000 \
  --ridge .018 --marginal .8 --steps 160 --prior "$R/caravel10/full.json"
python -m benchmarks.plumbline.forces "$R/corpus" "$P" "$R/leeway" --workers 8 --limit 4800
```

Here `--limit` selects the first rows of the registered list **before** partitioning. Each fitting command uses training rows only. The estimator learns one coefficient per named term, with regularization and sign constraints. It fits a distribution over poses within each complex. Each list retains up to 96 poses, including a random subset weighted to represent the remaining candidates. The [fitting records](weights/) give the number actually used, settings and a digest of the ordered training IDs. The force fit instead solves a linear least-squares problem for translations and rotations. No benchmark results enter either objective.

The validation commands include all poses, count missing predictions as misses and report the average by protein as well as the pooled count.

```bash
python -m benchmarks.plumbline.basins "$P" "$R/wake/full.json" "$R/basin.json" --limit 10000 --add wake
python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/wake/full.json" "$R/leeway/force.json" "$R/force.json" --limit 10000 --workers 4
python -m benchmarks.plumbline.windrose "$R/corpus" "$W/wake.json" "$W/force.json" "$R/search.json" --offset 10000 --count 1600 --workers 16
python -m benchmarks.plumbline.shoal "$R/corpus" "$W/caravel.json" "$W/force.json" \
  "$R/shoal.json" build/docking-pose-archive --offset 10000 --count 1600 --workers 16
python -m benchmarks.plumbline.shoal "$R/corpus" "$R/tack/full.json" "$W/force.json" \
  "$R/crosswind.json" build/docking-pose-archive --offset 10000 --count 1600 --workers 8 --undertow
```

Tack repeats the fit with a focus on plausible errors. It retains poses ranked highly by the previous equation in the training lists and gives more weight to the probability of at least one good pose. Only the final set of coefficients is needed for docking. The full-data comparison repeats the first four corpus commands with `--limit 44628`, then runs the following commands.

```bash
python -m benchmarks.plumbline.fit "$P" "$R/all" --kinds full --add wake caravel --limit 44628 \
  --ridge .018 --marginal .8 --steps 160 --prior "$R/tack/full.json" --workers 9 --threads 4
python -m benchmarks.plumbline.forces "$R/corpus" "$P" "$R/forces-all" --workers 8 --limit 44628
python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/all/full.json" \
  "$R/forces-all/force.json" "$R/bendall.json" --workers 8 --limit 44628
python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/tack/full.json" \
  "$W/force.json" "$R/abridge.json" --workers 8 --limit 44628
python -m benchmarks.plumbline.contrast "$R/abridge.json" mode/bend2 "$R/bendall.json" mode/bend2
```

The [training flags](evidence/membership.csv.gz) identify which rows were eligible for the score and the force field. Every index points to a training row in the registered list. To verify a fit, reconstruct the ordered list of pairs for its prefix and compare the SHA-256 digest and count with the training receipt. For example, the following command verifies both the 7,063-example Cove fit and the 3,280-example force fit.

```bash
python -m benchmarks.plumbline.membership benchmarks/plumbline/evidence/membership.csv.gz \
  "$W/cove.run.json" "$W/force.run.json"
```

After generating all 44,628 pools, use a fresh output filename and add `--source "$P"` to reconstruct the flags from the searches. The score needs at least two poses with a spread in RMSD of at least 0.25 Å and one candidate within 4 Å. The force fit needs a candidate within 3.3 Å.

## Separate measurements from fitted weights

The [calibration study](calibration.py) freezes all weights before opening the validation cases. Its 16-term equation uses the same signed features as the equal-weight control and is exported as `dory.json`. The 367-term fit uses nested training sets. The [Nacre study](decompose.py) repeats this type of comparison on the larger equation. Each refit sees the same training poses nominated with the same initial equation. At validation, the physical terms alone can score each candidate independently of the other poses and the box. The original search still uses the box to generate those candidates.

```bash
python -m benchmarks.plumbline.calibration "$P" "$R/curves" --workers 8 --threads 4
python -m benchmarks.plumbline.extend "$P" nacre --corpus "$R/corpus" --workers 8 --limit 44628
python -m benchmarks.plumbline.fit "$P" "$R/nacre-initial" --kinds full --add wake caravel nacre \
  --limit 10000 --ridge .033 --workers 5 --threads 5
python -m benchmarks.plumbline.fit "$P" "$R/nacre" --kinds full --add wake caravel nacre \
  --limit 10000 --ridge .018 --marginal .8 --steps 160 --workers 5 --threads 5 \
  --prior "$R/nacre-initial/full.json"
python -m benchmarks.plumbline.decompose "$P" "$R/nacre-initial/full.json" \
  "$R/nacre/full.json" "$R/refits" --threads 5 --workers 5
python -m benchmarks.plumbline.foresail "$P" "$R/tack/full.json" "$R/foresail.json" \
  --workers 8 --limit 10000 --end 44628
python -m benchmarks.plumbline.fit "$P" "$R/pearl" --kinds full --add wake caravel nacre \
  --limit 44628 --ridge .018 --marginal .8 --steps 160 --prior "$R/nacre/full.json" \
  --workers 12 --threads 6
```

Use the `halyard` command above to compare Nacre with Tack. The original 10,000-row fits use `$W/force.json`. Both full-data fits use the same `$R/forces-all/force.json`. Compare `mode/base` for voting alone and `mode/bend2` after two force adjustments.

## Compare surface measurements

Use the same search pools, conformers, force coefficients and 10,000-row prefix for the four choices of distance and surface measurements. The direct surface calculation uses the native library built with the source tree.

```bash
python -m benchmarks.plumbline.extend "$P" cove --corpus "$R/corpus" --workers 5 --limit 10000
python -m benchmarks.plumbline.fit "$P" "$R/direct" --kinds full --add wake caravel cove \
  --limit 10000 --ridge .033 --workers 6 --threads 5
python -m benchmarks.plumbline.fit "$P" "$R/cove-initial" --kinds full --add wake caravel nacre cove \
  --limit 10000 --ridge .033 --workers 6 --threads 5
python -m benchmarks.plumbline.fit "$P" "$R/cove" --kinds full --add wake caravel nacre cove \
  --limit 10000 --ridge .018 --marginal .8 --steps 160 --workers 6 --threads 5 \
  --prior "$R/cove-initial/full.json"
for score in caravel10 direct nacre-initial cove-initial tack nacre cove
do
  python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/$score/full.json" \
    "$W/force.json" "$R/$score-validation.json" --workers 7 --limit 10000
done
```

Scull and Lugsail use subsets of these same measurements. Each equation selects its own difficult training alternatives for a second fit.

```bash
python -m benchmarks.plumbline.fit "$P" "$R/compact" --kinds scull lugsail --add caravel nacre cove \
  --limit 10000 --ridge .033 --workers 6 --threads 5
for kind in scull lugsail
do
  python -m benchmarks.plumbline.fit "$P" "$R/$kind" --kinds "$kind" --add caravel nacre cove \
    --limit 10000 --ridge .018 --marginal .80 --steps 160 --workers 5 --threads 4 \
    --prior "$R/compact/$kind.json"
  python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/$kind/$kind.json" \
    "$W/force.json" "$R/bend-$kind.json" --limit 10000 --workers 7
done
```

To test possible water bridges, use solvent exposure and omit agreement between poses from both models. Each refit below uses its own previous score to choose alternatives in the training lists. The validation control in this comparison differs from the public Jetty model, which used a common Nacre prior in the feature study.

```bash
python -m benchmarks.plumbline.extend "$P" littoral --corpus "$R/corpus" --workers 3 --limit 10000
for kind in jetty littoral
do
  terms=(caravel nacre)
  if [ "$kind" = littoral ]; then terms+=(littoral); fi
  python -m benchmarks.plumbline.fit "$P" "$R/${kind}10" --kinds full --add "${terms[@]}" \
    --limit 10000 --ridge .033 --workers 4 --threads 4
  python -m benchmarks.plumbline.fit "$P" "$R/${kind}tack" --kinds full --add "${terms[@]}" \
    --limit 10000 --ridge .018 --marginal .8 --steps 160 --workers 4 --threads 4 \
    --prior "$R/${kind}10/full.json"
  for suffix in 10 tack
  do
    python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/$kind$suffix/full.json" \
      "$W/force.json" "$R/bend-$kind$suffix.json" --workers 5 --limit 10000
  done
done
```

### Which surface measurements should we keep?

Use the first 10,000 entries with both surface measurements already cached. Each addition to Quay uses its own fit to select challenging training poses. These commands produce the inputs to the `substitutions` table.

```bash
for term in strain fathom sounding meniscus
do
  python -m benchmarks.plumbline.extend "$P" "$term" --corpus "$R/corpus" --limit 10000 --workers 6
done
function fit_surface_score() {
  local name=$1
  shift
  local args=(--workers 5 --threads 5 --kinds full --limit 10000 --add caravel nacre cove "$@")
  python -m benchmarks.plumbline.fit "$P" "$R/$name-base" "${args[@]}" --ridge .033
  python -m benchmarks.plumbline.fit "$P" "$R/$name" "${args[@]}" --ridge .018 --marginal .8 \
    --steps 160 --prior "$R/$name-base/full.json"
  python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$R/$name/full.json" \
    "$W/force.json" "$R/bend-$name.json" --limit 10000 --workers 7
}
fit_surface_score quay
fit_surface_score lanyard strain
fit_surface_score beacon fathom
fit_surface_score lookout sounding
fit_surface_score meniscus10 meniscus
```

Sprit uses the Skiff score as a starting point. Davit and Coracle require newly fitted priors. Repeat the validation with and without the force updates to keep the 100-parameter budget explicit.

```bash
python -m benchmarks.plumbline.fit "$P" "$R/sprit" --kinds skiff --limit 10000 --workers 3 \
  --threads 2 --ridge .018 --marginal .8 --steps 160 --prior "$W/skiff.json"
python -m benchmarks.plumbline.fit "$P" "$R/coracle-base" --kinds coracle davit --add caravel nacre cove \
  --limit 10000 --ridge .033 --workers 4 --threads 3
for kind in coracle davit
do
  python -m benchmarks.plumbline.fit "$P" "$R/$kind" --kinds "$kind" --add caravel nacre cove \
    --limit 10000 --ridge .018 --marginal .8 --steps 160 --workers 4 --threads 3 \
    --prior "$R/coracle-base/$kind.json"
done
for item in "$W/skiff.json" "$R/sprit/skiff.json" "$R/coracle/coracle.json" "$R/davit/davit.json"
do
  python -m benchmarks.plumbline.halyard "$R/corpus" "$P" "$item" "$W/force.json" \
    "$R/bend-$(basename "$(dirname "$item")").json" --limit 10000 --workers 6
done
```

Sandbar refits Cove on the full training roster and uses the larger force fit. The weighting study holds the original training roster fixed. The three values of `--balance` are 0, 0.45 (Cove) and 1. Each example has weight $\max(1,n/20)^{-b}$ for $n$ examples from the same protein and exponent $b$.

```bash
python -m benchmarks.plumbline.extend "$P" cove --corpus "$R/corpus" --workers 8 --limit 44628 --offset 10000
python -m benchmarks.plumbline.fit "$P" "$R/sandbar" --workers 9 --threads 6 --add wake caravel nacre cove \
  --limit 44628 --kinds full --ridge .018 --marginal .80 --steps 160 --prior "$W/cove.json"
for b in 0 1
do
  python -m benchmarks.plumbline.fit "$P" "$R/weight-$b" --add wake caravel nacre cove \
    --limit 10000 --kinds full --ridge .018 --marginal .8 --steps 160 --workers 5 --threads 4 \
    --prior "$W/cove-initial.json" --balance "$b"
  python -m benchmarks.plumbline.diagnose "$P" "$R/weight-$b/full.json" "$R/diag-$b.json" \
    --add wake caravel nacre cove --workers 5 --limit 44628
done
```

## Train on competing poses from two searches

Backstay prepares a different set of training candidates. It runs the two half searches used by Tack and retains the top 128. It records contacts before and after the force update. The fit uses the corrected coordinates to label poses and the original coordinates to measure the similarity between poses.

```bash
cache="$R/nominations"
backstay=(python -m benchmarks.plumbline.backstay)
"${backstay[@]}" prepare "$cache" "$W/force.json" "$W/tack.json" "$R/corpus" --workers 16
fit_contacts() {
  local name="$1" fraction="$2" ridge="$3"
  shift 3
  "${backstay[@]}" fit "$cache" "$W/force.json" "$W/tack.json" "$R/$name" \
    --workers 5 --threads 5 --fraction "$fraction" --ridge "$ridge" "$@"
}
fit_contacts launch10 0 .075
fit_contacts backstay10 .5 .075
fit_contacts final10 1 .075
fit_contacts capstan10 .5 .075 --mechanics
fit_contacts pennant10 .5 .15 --pennant --marginal .9
fit_contacts jib10 .5 .15 --pennant --mechanics --marginal .9
mkdir -p "$R/tack10"
cp "$W/tack.json" "$R/tack10/full.json"
"${backstay[@]}" validate "$cache" "$W/force.json" "$R/corpus" "$R/testlaunch.json" \
  "$R"/{tack10,launch10,backstay10,final10,capstan10,pennant10,jib10}/full.json \
  --workers 16 --offset 10000 --count 1600
```

The validation command reruns search for every example. Pennant and Jib share the same fitting criterion. Both used the average of the original and updated contacts in training. Validation evaluated all three fractions for each fitted equation.

For [Rigging](evidence/rigging.csv.gz), use a fresh cache and add `--vang --retain-xyz` to the preparation command. Repeat the two fits for Pennant and Jib with this cache. Use the same directory for the following three fits. Here `fit_contacts` reads the value of `cache` in the current shell.

```bash
fit_contacts jibraw 0 .15 --pennant --mechanics --marginal .9
fit_contacts shackle 0 .15 --pennant --mechanics --marginal .9 --no-wake
fit_contacts downhaul 0 .15 --pennant --mechanics --marginal .9 --vang
"${backstay[@]}" validate "$cache" "$W/force.json" "$R/corpus" "$R/rigging.json" \
  "$R"/{tack10,pennant10,jib10,jibraw,shackle,downhaul}/full.json \
  --workers 16 --offset 10000 --count 1600
python -m benchmarks.plumbline.membership "$R/rigging.csv.gz" \
  "$R"/{pennant10,jib10,jibraw,shackle,downhaul}/full.run.json \
  --source "$cache" --mixed --limit 10000 --workers 5
python -m benchmarks.plumbline.membership benchmarks/plumbline/evidence/rigging-membership.csv.gz \
  "$W"/{pennant,jib}.run.json --mixed --limit 10000
python -m benchmarks.plumbline.validation rigging --source "$R" --file "$R/decisions.csv.gz"
```

### Compare rigid and internal rotations

Use a fresh cache with the Cove score. Preparing with `--vang` also saves the internal rotation measurements. The controls read the same cache and ignore those columns. Use a limit of 10,000 for the smaller experiment and 44,628 for the full roster. Choose a separate output directory for each fit. Both experiments use the same validation cases.

```bash
limit=10000
cache="$R/vang-cache"
models="$R/fit-$limit"
mkdir -p "$models/cove"
cp "$W/cove.json" "$models/cove/full.json"
python -m benchmarks.plumbline.backstay prepare "$cache" "$W/force.json" "$W/cove.json" \
  "$R/corpus" --workers 16 --limit "$limit" --vang
fit_mechanics() {
  local model="$1" fraction="$2"
  shift 2
  python -m benchmarks.plumbline.backstay fit "$cache" "$W/force.json" "$W/cove.json" \
    "$models/$model" --workers 7 --threads 7 --limit "$limit" --fraction "$fraction" \
    --ridge .15 --pennant --marginal .9 "$@"
}
fit_mechanics spar .5
fit_mechanics taffrail .5 --mechanics
fit_mechanics taffrailraw 0 --mechanics
fit_mechanics stays 0 --mechanics --no-wake
fit_mechanics vang 0 --mechanics --vang
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$models/results.json" "$models"/{cove,spar,taffrail,taffrailraw,stays,vang}/full.json \
  --workers 16 --offset 10000 --count 1600
python -m benchmarks.plumbline.membership "$models/membership.csv.gz" \
  "$models"/{spar,taffrail,taffrailraw,stays,vang}/full.run.json --limit "$limit" \
  --source "$cache" --mixed
```

### Fitting for precision at several tolerances

[Vernier](regatta.py) changes only the training objective. Each training complex has at least one hit and one miss at 2 Å. Half of the margin loss compares these groups. Another quarter compares hits and misses at 1.5 Å and the final quarter uses 1 Å. If no candidate reaches a tighter tolerance, its quarter goes back to the 2 Å comparison. The weights for each complex still sum to one. Both fits keep the same 10% contribution from the smooth error target.

Reuse the 10,000-entry Cove cache prepared with `--vang`. Give the two control files the directory names below so that the reader can check their labels. Both fits use original contacts with the same mechanical terms. The measured errors come from the positions after two force updates.

```bash
cache="$R/vang-cache"
models="$R/fit-10000"
mkdir -p "$models"/{covetack,taffrailstart}
cp "$W/cove.json" "$models/covetack/full.json"
cp "$models/taffrailraw/full.json" "$models/taffrailstart/full.json"
python -m benchmarks.plumbline.backstay fit "$cache" "$W/force.json" "$W/cove.json" \
  "$models/vernier" --workers 6 --threads 6 --limit 10000 --fraction 0 --ridge .15 \
  --vernier --marginal .90 --mechanics --steps 100
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$models/trials.json" "$models"/{covetack,taffrailstart,vernier}/full.json \
  --workers 6 --offset 10000 --count 1600
python -m benchmarks.plumbline.resolution vernier --source "$models/trials.json" \
  --file "$models/vernier.csv.gz" --cutoff 2 --against taffrailstart/start/mode
python -m benchmarks.plumbline.resolution vernier --file "$models/vernier.csv.gz" \
  --cutoff 1 --against taffrailstart/start/mode
```

### Competition for polar contacts

The [Clasp calculation](../../docking/plumbline/clasp.py) uses the positions of the 128 candidates chosen in the first search stage. Run the Tack nomination once with coordinate retention. Fit the same 859 coefficients with and without 48 additional terms for polar contacts. Compare initial-contact scoring with the same force updates, voting and averaging.

```bash
cache="$R/clasp-cache"
cp_model="$R/clasp-models"
mkdir -p "$cp_model/tack10"
cp "$W/tack.json" "$cp_model/tack10/full.json"
python -m benchmarks.plumbline.backstay prepare "$cache" "$W/force.json" "$W/tack.json" \
  "$R/corpus" --vang --retain-xyz --limit 10000 --workers 16
clasp_fit=(python -m benchmarks.plumbline.backstay fit "$cache" "$W/force.json" "$W/tack.json")
flags=(--mechanics --no-wake --fraction 0 --pennant --marginal .9 --ridge .15 --limit 10000 --workers 6 --threads 5)
"${clasp_fit[@]}" "$cp_model/shackle" "${flags[@]}"
"${clasp_fit[@]}" "$cp_model/clasp" "${flags[@]}" --clasp-corpus "$R/corpus"
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$R/clasp.json" "$cp_model"/{tack10,shackle,clasp}/full.json --offset 10000 --count 1600 --workers 6
```

The Latch control fits the same number of weights on the same poses and changes how much credit each endpoint can claim. A second control sets the 48 fitted Clasp weights to zero while holding the other 859 fixed. This preserves the initial shortlist because the 48 polar measurements enter only in the second round.

```bash
"${clasp_fit[@]}" "$cp_model/latch" "${flags[@]}" --clasp-corpus "$R/corpus" --latch
mkdir -p "$cp_model/muted"
python - "$cp_model" <<'PY'
from pathlib import Path
import sys
from docking.plumbline import clasp
from docking.plumbline.model import Score

root = Path(sys.argv[1])
score = Score.load(root / "clasp/full.json")
muted = score.weights | dict.fromkeys(clasp.NAMES, 0.0)
Score(score.family, score.use_box, muted).save(root / "muted/full.json")
PY
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$cp_model/trials.json" "$cp_model"/{tack10,shackle,clasp,latch,muted}/full.json \
  --offset 10000 --count 1600 --workers 7
python -m benchmarks.plumbline.validation latch --source "$cp_model" --file "$cp_model/hits.csv.gz"
```

Grapnel repeats the same experiment with the two surface measurements in Cove. Its control is Stays. The preliminary search and the 6,017 eligible training cases must match the Stays pilot. The extra archive retains coordinates so the polar contact calculation can use the original receptor atoms.

```bash
cache="$R/grapnel-cache"
models="$R/grapnel-study"
mkdir -p "$models"/{covetack,stays10}
cp "$W/cove.json" "$models/covetack/full.json"
cp "$R/fit-10000/stays/full.json" "$models/stays10/full.json"
python -m benchmarks.plumbline.backstay prepare "$cache" "$W/force.json" "$W/cove.json" \
  "$R/corpus" --vang --retain-xyz --limit 10000 --workers 9
python -m benchmarks.plumbline.backstay fit "$cache" "$W/force.json" "$W/cove.json" \
  "$models/grapnel" --limit 10000 --fraction 0 --ridge .15 --pennant --marginal .90 \
  --mechanics --no-wake --clasp-corpus "$R/corpus" --steps 100 --workers 7 --threads 6
python -m benchmarks.plumbline.membership "$models/membership.csv.gz" \
  "$models"/{stays10,grapnel}/full.run.json --mixed --limit 10000 --source "$cache" --workers 5
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$models/trials.json" "$models"/{covetack,stays10,grapnel}/full.json --offset 10000 --count 1600 --workers 9
python -m benchmarks.plumbline.validation grapnel --source "$models" --file "$models/hits.csv.gz"
```

### Internal strain and polar contacts

The [Cinch comparison](cinch.py) reuses the nominations and coordinates in the Grapnel cache. The training program checks the search settings and the 847 contact columns shared by Cove and Lanyard. It measures the 34 internal terms on the original poses. Sling and Cinch both start from Lanyard and add 15 mechanical terms. Cinch also adds 12 polar terms. Each new weight starts at zero. Both fits must recover the exact training membership of Stays.

In validation, each model ranks the whole search again and selects its own 128 candidates. We use the score on the original contacts, the mechanical terms after two force steps and the same local averaging rule. The main comparison uses `start/mode`. The other contact and voting settings let us check sensitivity to that choice.

```bash
cache="$R/grapnel-cache"
models="$R/cinch-study"
mkdir -p "$models/lanyard"
cp "$W/lanyard.json" "$models/lanyard/full.json"
for name in sling cinch
do
  opts=()
  if [ "$name" = cinch ]; then opts+=(--polar); fi
  python -m benchmarks.plumbline.cinch "$cache" "$R/corpus" "$W/force.json" \
    "$W/cove.json" "$W/lanyard.json" "$models/$name" --workers 7 --threads 5 "${opts[@]}"
done
python -m benchmarks.plumbline.membership "$R/grapnel-study/membership.csv.gz" \
  "$models"/{sling,cinch}/full.run.json --mixed --limit 10000
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$models/trials.json" "$models"/{lanyard,sling,cinch}/full.json \
  --offset 10000 --count 1600 --workers 7
python -m benchmarks.plumbline.validation cinch --source "$models" --file "$models/hits.csv.gz"
```

### Flexible search

Marlinspike and Gimbal start from the same two search grids as the Cove control. Gimbal rotates one side of a bond in a high-scoring pose. Marlinspike takes that branch from a different candidate pose of the same query and aligns the bond axes. The native optimizer fits the resulting trial to a conformer of the query, then minimizes its energy without an alignment restraint. Neither operation requires a bound ligand.

The control adds an independent search on a 0.45 Å grid. Each additional search allows up to 576 starts. A rigid molecule may offer no torsion moves, in which case the two-grid result stands. The combined arm uses all three extra pools and has a larger budget. The script records the number of starts and returned poses separately. Every arm uses the same score, force field and output settings. Only after all predictions does the evaluator use experimental coordinates to compute RMSD. The outputs here measure geometry before output guards or physical checks.

```bash
python -m benchmarks.plumbline.marlinspike "$R/mizzen" "$R/corpus" "$W/cove.json" \
  "$W/force.json" "$R/flexible-search.json" --offset 10000 --count 1600 --workers 16 --outrigger
python -m benchmarks.plumbline.resolution marlinspike --source "$R/flexible-search.json" \
  --file "$R/flexible.bins.csv.gz"
python -m benchmarks.plumbline.resolution outrigger --source "$R/flexible-search.json" \
  --file "$R/vote.bins.csv.gz" --against vote/mode
```

The optional [voting experiment](outrigger.py) uses exactly the same 128 finalists from the three-grid control. It checks that the original vote recovers the same first pose to within 10⁻⁸ Å before evaluating any alternative. Outrigger gives credit for agreement on part of a molecule. It computes an overlap for each atom and keeps a single symmetry mapping for the whole molecule. Crosswind rewards agreement between the first two searches and the third. Starboard combines the two rules. The other comparisons move the vote to the updated coordinates, use a spherical tolerance for displacement, or reduce the influence of outlying atoms during the final averaging step.

### Can flexible proposals crowd the shortlist?

[Weir](../../docking/plumbline/weir.py) scores every pose before deciding which 128 can vote. The control takes the highest scores. Weir visits poses in the same order and defers poses within 0.6 Å of a previous choice. If fewer than 128 distinct poses remain, it fills the empty slots in score order. Each distance uses the same graph symmetries as the vote. Neither procedure aligns one pose to another.

Compass Rose keeps each vote's first choice. Each subsequent pose maximizes the additional vote mass covered by the set of poses chosen so far. A voter contributes only its largest Gaussian overlap with any selected pose. The comparison reuses the 1.4 Å overlap width, the 0.6 Å duplicate scale and the original 1 Å minimum separation between outputs. The control uses the original atom order for separation. Compass Rose also checks equivalent atom orderings.

The three-grid and flexible searches use the same starts as Marlinspike. Each score chooses its own parents for the flexible proposals. Compare the two nomination rules on a fixed pool and the two output rules on a fixed set of voters. Use the raw candidate coordinates for the full pool and 128-pose measurements. The outputs include force correction and averaging. They precede the final physical checks.

```bash
for score in lanyard cove
do
  python -m benchmarks.plumbline.weir "$R/weir" "$R/corpus" \
    "$W/$score.json" "$W/force.json" "$R/weir-$score.json" --count 1600 --workers 16
  python -m benchmarks.plumbline.resolution "weir-$score" --source "$R/weir-$score.json" \
    --file "$R/weir-$score.bins.csv.gz"
done
```

### Independent searches of the same box

[Archipelago](../../docking/plumbline/archipelago.py) asks how much accuracy another search buys when we keep every fitted coefficient fixed. Each of three rounds uses Nacre, its original three grid spacings and fresh conformer and search seeds. The control uses seed 17. The script records each individual result and checks that integrating one round reproduces the control. All comparisons here use force updates and local averaging without cofactor or output guards. The first comparison is the mixture of three rounds versus the first round on 1,600 validation cases.

Within each round the best 128 candidates share one unit of voting mass. The mixture averages their support for each location and orientation across rounds. The recurrence variant takes the square root of each support, averages and then squares. It favors a mode found repeatedly. The adaptive variant stops at half the voting mass in the winning neighborhood or when two consecutive independent winners agree to within 1.4 Å. Validation always finishes all three rounds so the adaptive comparison measures how many rounds it would take. This calculation does not measure end-to-end speed.

```bash
python -m benchmarks.plumbline.archipelago "$R/mizzen" "$R/corpus" "$W/nacre.json" \
  "$W/force.json" "$R/repeat.json" --offset 10000 --count 1600 --workers 16
python -m benchmarks.plumbline.resolution archipelago --source "$R/repeat.json" \
  --file "$R/repeat.bins.csv.gz" --work "$R/archipelago.work.csv.gz" --against original
```

### Surface response and force calibration

Use the 10,000-entry cache from the preceding section to test changes in the contact areas. All three versions use the same 15 measurements of mechanical constraint as Stays. The 48 new coefficients describe the response of the solvent and contact surfaces to a force step (`surge`) or variation among neighboring poses before (`seiche`) and after (`ripple`) the step.

```bash
for method in surge seiche ripple
do
  fit_mechanics "$method" 0 --mechanics --no-wake --response "$method"
done
python -m benchmarks.plumbline.backstay validate "$cache" "$W/force.json" "$R/corpus" \
  "$models/changes.json" "$models"/{cove,stays,surge,seiche,ripple}/full.json \
  --workers 16 --offset 10000 --count 1600
```

The force experiment starts with a separate training cache. Retain the coordinates of the poses selected by Tack. Fit on those poses, then test on the validation examples using Cove to select the single candidate whose coordinates each field adjusts. No scoring weights change during that comparison.

```bash
cache="$R/astrolabe-cache"
python -m benchmarks.plumbline.backstay prepare "$cache" "$W/force.json" "$W/tack.json" \
  "$R/corpus" --workers 16 --limit 10000 --vang --retain-xyz
python -m benchmarks.plumbline.astrolabe fit "$cache" "$R/corpus" "$W/tack.json" \
  "$W/force.json" "$R/fields" --workers 14 --limit 10000
python -m benchmarks.plumbline.astrolabe validate "$cache" "$R/corpus" "$W/cove.json" \
  "$W/force.json" "$R/fields" "$R/precision.json" --workers 16 --offset 10000 --count 1600
python -m benchmarks.plumbline.resolution precision --cutoff 1 --against leeway/2/average \
  --source "$R/precision.json" --file "$R/precision.csv.gz"
python -m benchmarks.plumbline.membership "$R/fields/membership.txt" \
  "$R/fields"/{pendulum,binnacle,sextant,astrolabe}.run.json --field --limit 10000
python -m benchmarks.plumbline.membership benchmarks/plumbline/evidence/astrolabe-membership.txt \
  "$W/astrolabe-force.run.json" --field --limit 10000
```

## Ligand overlap

Run [Chartroom](chartroom.py) in two stages with RDKit 2023.09.5. First, on the training machine, compute a graph inventory from both endpoints of each pair. Count all 8,499 training and 3,226 validation ligand files, including pairs that failed or were never used for fitting.

```bash
python -m benchmarks.plumbline.chartroom inventory "$R/corpus" "$R/graphs.csv.gz"
```

Copy just the inventory to the analysis machine. The audit checks the ordered IDs against the roster and all 2,772 prepared queries against the input manifests. It uses no experimental coordinates. The report reads results only after each query has a group.

```bash
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.chartroom audit "$R/inputs" "$R/graphs.csv.gz" "$R/reuse.csv.gz"
cmp <(gzip -cd "$R/reuse.csv.gz") <(gzip -cd "$E/chartroom.csv.gz")
python -m benchmarks.plumbline.chartroom report "$E"/{headland,wherry}.csv.gz \
  --methods lagoon/first 'GNINA default' schooner/first launch/first 'AutoDock Vina' \
  --contrast lagoon/first 'GNINA default' --out "$R/training.json"
python -m benchmarks.plumbline.chartroom report "$E/headland.csv.gz" \
  --including-validation --contrast lagoon/first 'GNINA default' --out "$R/corpus.json"
```

The inventory contains 6,628 distinct training graphs and 8,789 across both partitions. The benchmark queries have 977 distinct graphs. We compare the largest connected heavy-atom component using element and connectivity. Bond order, stereochemistry, charge and isotope labels do not affect a match. We remove terminal branches repeatedly to obtain the rings and the chains connecting them. A generic core ignores element types as well.

Each graph gets the first matching category in this order. `same_graph` matches the full graph, `same_core` matches the element-specific core, `generic_core` matches only its topology and `new_core` has no topology match. Acyclic molecules have no core and get a separate category unless their full graph matches. Two summaries combine categories. `different_graph` includes every case without a full match and `different_typed_core` combines `generic_core` with `new_core`. To measure sensitivity to repeated queries, we average hit rates within each graph and then average these rates equally.

The optional contrast uses 20,000 paired resamples of whole receptor groups within each benchmark. The two reported 95% intervals refer to individual comparisons on the chosen subsets. They do not account for the choice of model or subset.

## Reference ligands in the receptor file

Receptor files can retain part or all of the reference ligand used to define the box. The [audit](clearance.py) checks the 2,229 available reference structures after prediction. Run it on the analysis machine only. It verifies the reference manifest and all input files. A match is a reference heavy atom within 0.4 Å of an occupied nonwater heavy atom in the supplied receptor, in the original coordinate frame. A single match suffices to flag a case. It need not be the same molecule. This check never opens the experimental pose of the query.

```bash
python -m benchmarks.plumbline.clearance audit "$R/inputs" "$MARKERS" > "$R/site-overlap.json"
cmp "$R/site-overlap.json" benchmarks/plumbline/evidence/site-overlap.json
python -m benchmarks.plumbline.clearance sensitivity
```

The 12 [flagged receptors](evidence/site-overlap.json) include six standard amino acid residues and six hetero groups. Only two hetero groups match the [cofactor list](../../docking/plumbline/bollard.py). In both cases the receptor contains the same FAD that defined the box. Earlier runs counted it as excluded volume. The current cofactor policy skips a multi-atom cofactor if its heavy-atom centroid or bounding-box midpoint matches the search center to 0.001 Å in each coordinate. It uses just the supplied receptor and numerical box. It preserves individual metal ions. Earlier receipts and their timings remain unchanged.

We [replayed every affected configuration](evidence/clearance/report.json) on those two cases. Removing FAD reduced the number of cofactor atoms from 55 to two in each receptor. All 26 predictions were misses before and after exclusion. The [replay scores](evidence/clearance/scores.csv.gz) preserve individual decisions. The sensitivity analysis above also omits the other ten flagged cases.

## Benchmark inputs and inference

Use the [benchmark suite at the recorded revision](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docs/suite.md) to prepare all panels. Keep the answers on a separate machine. Copy only `work/inputs/` to `$R/inputs/` on the prediction worker. Each problem supplies `protein.pdb`, `query.sdf` and `box.json`. The 2,772 cases include the original and expanded cross-docking panels and the PoseBusters redocking control.

For the shared-search pilot, the four outputs have one common candidate set. Use a fresh directory for every run. Keep a copy of the exact energy and force files under `$R/energy` for verification.

```bash
mkdir -p "$R/energy"
cp "$W"/*.json "$R/energy/"
python -m benchmarks.plumbline.panel "$R/inputs" "$R/first" \
  "$W/lean.json" "$W/core.json" "$W/full.json" --native --workers 16 --modes 9
```

For end-to-end timings on Linux, each worker pins every fresh invocation to one logical CPU. Lower `--workers` if fewer CPUs are available. Each timer starts before Python launches and ends after the program writes the ranked SDF. The records include wall time, CPU time and the first pose’s digest.

```bash
python -m benchmarks.plumbline.clock "$R/inputs" "$R/core" "$W/core.json" --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/full" "$W/full.json" --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/skiff" "$W/skiff.json" --basin equal --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/rigid" "$W/wake.json" --basin mode --force "$W/force.json" --steps 2 --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/flexible" "$W/wake.json" --basin mode --force "$W/force.json" --steps 2 --flexible --workers 16
```

To reproduce the two-search comparison, run these commands on the same prepared inputs. Both `mixed` and `caravel` pool the ordinary search and the additional conformer search before ranking. The `rings` run uses only the latter. Every run uses the same 68 force coefficients.

```bash
adjust=(--basin mode --force "$W/force.json" --steps 2 --flexible --workers 16)
python -m benchmarks.plumbline.clock "$R/inputs" "$R/caravel" "$W/caravel.json" --sampling mixed "${adjust[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/mixed" "$W/wake.json" --sampling mixed "${adjust[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/rings" "$W/wake.json" --sampling rings "${adjust[@]}"
```

For the grid and shortlist comparison, `--spacing` changes only the second grid in a mixed search. The first stays at 0.375 Å. A half budget applies to each search. The shortlist first evaluates the pair potentials on all poses, then calculates the remaining measurements only for the selected candidates.

```bash
grids=(--sampling mixed --budget half --spacing 0.60 --drift)
python -m benchmarks.plumbline.clock "$R/inputs" "$R/hybrid" "$W/caravel.json" "${adjust[@]}" "${grids[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/shoal" "$W/caravel.json" "${adjust[@]}" --spacing 0.60 --shortlist 384 --drift
python -m benchmarks.plumbline.clock "$R/inputs" "$R/twin" "$W/caravel.json" "${adjust[@]}" \
  --sampling mixed --budget half --drift --shortlist 128
python -m benchmarks.plumbline.clock "$R/inputs" "$R/reach" "$W/caravel.json" --sampling mixed --basin medoid \
  --force "$W/force.json" --steps 2 --flexible --drift --workers 16
```

The next groups vary the score, the third search and the treatment of strain. `--current unbiased` adds a third placement search at 0.45 Å with seed 71, reusing the extra conformers. `shifted` also feeds the learned pair forces into the grid. The optional `--cofactors` flag penalizes overlap with selected structural cofactors and metals present in the supplied receptor. The optional `--strain-guard` step uses restrained ligand-only UFF minimization on severely strained outputs. The clock includes these steps whenever enabled.

```bash
python -m benchmarks.plumbline.clock "$R/inputs" "$R/shroud" "$W/caravel.json" \
  "${adjust[@]}" --sampling mixed --strain-guard
python -m benchmarks.plumbline.clock "$R/inputs" "$R/tack-run" "$W/tack.json" "${adjust[@]}" "${grids[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/safeguard" "$W/tack.json" "${adjust[@]}" "${grids[@]}" --strain-guard
python -m benchmarks.plumbline.clock "$R/inputs" "$R/steered" "$W/tack.json" "${adjust[@]}" "${grids[@]}" --current shifted
python -m benchmarks.plumbline.clock "$R/inputs" "$R/mantle" "$W/nacre.json" "${adjust[@]}" "${grids[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/nacre-run" "$W/nacre.json" "${adjust[@]}" "${grids[@]}" --current unbiased
python -m benchmarks.plumbline.clock "$R/inputs" "$R/reef" "$W/nacre.json" "${adjust[@]}" "${grids[@]}" --current unbiased --cofactors
python -m benchmarks.plumbline.clock "$R/inputs" "$R/lagoon" "$W/nacre.json" "${adjust[@]}" "${grids[@]}" --current unbiased --cofactors --strain-guard
```

The smallest scores and the extra protections use the following configurations. The same `adjust` and `grids` arrays apply throughout.

```bash
python -m benchmarks.plumbline.clock "$R/inputs" "$R/jetty" "$W/jetty.json" "${adjust[@]}" "${grids[@]}" --current unbiased
python -m benchmarks.plumbline.clock "$R/inputs" "$R/dory" "$W/dory.json" --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/sail" "$W/dory.json" "${adjust[@]}" --sampling rings --drift --strain-guard --cofactors
python -m benchmarks.plumbline.clock "$R/inputs" "$R/launch" "$W/skiff.json" --sampling rings --basin equal --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/schooner" "$W/wake.json" "${adjust[@]}" --sampling rings --drift --strain-guard --cofactors
python -m benchmarks.plumbline.clock "$R/inputs" "$R/harbor" "$W/caravel.json" --sampling mixed --basin medoid \
  --force "$W/force.json" --steps 2 --flexible --drift --workers 16 --cofactors --strain-guard
for model in pennant jib
do
  python -m benchmarks.plumbline.clock "$R/inputs" "$R/$model-run" "$W/$model.json" "${adjust[@]}" "${grids[@]}" --fraction 0
done
triple=("${adjust[@]}" "${grids[@]}" --current unbiased)
python -m benchmarks.plumbline.clock "$R/inputs" "$R/triple" "$W/tack.json" "${triple[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/cove-run" "$W/cove.json" "${triple[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/sound" "$W/cove.json" "${triple[@]}" --cofactors --strain-guard
python -m benchmarks.plumbline.clock "$R/inputs" "$R/jibwind" "$W/jib.json" "${triple[@]}" --fraction 0
python -m benchmarks.plumbline.clock "$R/inputs" "$R/jibwall" "$W/jib.json" "${triple[@]}" --fraction 0 --cofactors --strain-guard
python -m benchmarks.plumbline.clock "$R/inputs" "$R/lugsail-run" "$W/lugsail.json" "${triple[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/lugwall" "$W/lugsail.json" "${triple[@]}" --cofactors --strain-guard
python -m benchmarks.plumbline.clock "$R/inputs" "$R/sprit-run" "$W/sprit.json" --sampling rings --basin mode --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/davit-run" "$W/davit.json" --sampling rings --basin mode --cofactors --strain-guard --workers 16
python -m benchmarks.plumbline.clock "$R/inputs" "$R/barque" "$W/meniscus.json" "${adjust[@]}" "${grids[@]}" --cofactors --strain-guard
for model in meniscus lanyard
do
  python -m benchmarks.plumbline.clock "$R/inputs" "$R/$model-run" "$W/$model.json" "${triple[@]}" --cofactors --strain-guard
done
python -m benchmarks.plumbline.clock "$R/inputs" "$R/sandbar-run" "$W/sandbar.json" "${grids[@]}" --current unbiased \
  --force "$W/voyage-force.json" --steps 2 --flexible --basin mode --workers 16 --cofactors --strain-guard
guarded=(--cofactors --strain-guard)
for method in shackle clasp
do
  python -m benchmarks.plumbline.clock "$R/inputs" "$R/$method" "$W/$method.json" \
    "${triple[@]}" --fraction 0 "${guarded[@]}"
done
for pair in azimuth:nacre meridian:lugsail octant:lanyard
do
  python -m benchmarks.plumbline.clock "$R/inputs" "$R/${pair%:*}" "$W/${pair#*:}.json" \
    "${grids[@]}" --current unbiased --force "$W/astrolabe-force.json" --steps 2 \
    --flexible --basin mode --workers 16 "${guarded[@]}"
done
python -m benchmarks.plumbline.clock "$R/inputs" "$R/cutter" "$W/lugsail.json" "${grids[@]}" "${adjust[@]}" "${guarded[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/yawl" "$W/lugsail.json" --sampling rings --drift "${adjust[@]}" "${guarded[@]}"
python -m benchmarks.plumbline.clock "$R/inputs" "$R/braid" "$W/lanyard.json" "${grids[@]}" "${adjust[@]}" "${guarded[@]}"
for method in convoy fleet flotilla regulus
do
  score=lanyard
  field=force
  policy=three
  if [ "$method" = fleet ]; then policy=adaptive; fi
  if [ "$method" = flotilla ]; then score=lugsail; fi
  if [ "$method" = regulus ]; then field=astrolabe-force; fi
  python -m benchmarks.plumbline.clock "$R/inputs" "$R/$method" "$W/$score.json" \
    "${grids[@]}" --current unbiased --force "$W/$field.json" --steps 2 \
    --flexible --basin mode --workers 16 "${guarded[@]}" --repeats "$policy"
done
```

### Flexible searches and shortlist coverage

Run the following three commands on the same box inputs. The first tests the shortlist alone. The second adds flexible proposals and defers near-duplicate voters. The third repeats the second search three times with different starting conformers. All use the same 881 scoring coefficients and 68 coefficients for coordinate updates. Build the native pose archive with support for `--proposals` before these runs.

```bash
for method in rose weir trident
do
  extra=(--coverage "$method")
  if [ "$method" = trident ]; then extra=(--coverage weir --repeats three); fi
  python -m benchmarks.plumbline.clock "$R/inputs" "$R/$method" "$W/lanyard.json" \
    "${triple[@]}" --cofactors --strain-guard "${extra[@]}"
done
```

Use a fresh directory for each output. Freeze predictions before making reference coordinates available. Evaluate the three directories together for rank one, then [evaluate the saved alternatives](#how-often-does-the-shortlist-contain-a-good-pose). Equal first-pose hit counts alone do not establish that the first poses were preserved. Compare the molecular digests case by case.

### Timing a control on the same CPU

[Tandem](tandem.py) runs GNINA default and one to three selected profiles in succession on the same pinned Linux CPU for each case. It hashes the launcher from the independent benchmark and the official GNINA 1.3.3 executable. Copy only the launcher, CPU runtime files, inputs and coefficients to the prediction host. Keep the evaluation data and all previous predictions off the host. Use the real binary in `tools/gnina`. The independent benchmark's bootstrap script also creates a shell wrapper, which has a different hash.

The case order is a deterministic shuffle of the registration. Within each case we rotate through the methods so that each appears in each position the same number of times. A worker starts a fresh command per method with one thread and a 300-second timeout. All 2,772 cases receive a timing including failures. The control uses the default CNN ensemble with `--no_gpu`. The official executable still requires the shared libraries listed in the benchmark's `bootstrap.sh`.

```bash
python -m benchmarks.plumbline.tandem "$R/inputs" "$R/paired" "$W" \
  "$R/launch.py" "$R/tools" lanyard lugwall sprit --workers 16 --libraries "$R"/cuda/nvidia/*/lib
```

For the paired run use its output directory as the root of the prediction seal. Include `gnina` and the selected profile names in `studies`. After separate scoring, put the coefficients in `paired/energy` and use `python -m benchmarks.plumbline.paired "$R/paired-evidence" --export "$R/paired"`. The verifier checks each command's start time, CPU number, duration, status and first-pose digest. It also checks that GNINA's output order was preserved.

We divide GNINA’s total elapsed time by the other method’s total on exactly the same cases, including timeouts. We report the same ratio for process CPU time. The 95% intervals use 10,000 paired bootstrap samples of receptor groups within each benchmark, holding the original benchmark weights fixed. They describe differences between cases on this host. They do not capture variation between machines. The additional count on cases with two evaluable predictions shows how much of the accuracy difference survives the removal of failures.

Run `python -m benchmarks.plumbline.paired "$R/paired-evidence" --compare-original` to compare each method with its own earlier measurements. For GNINA, the independent benchmark hashed the full output SDF. For the other programs the original record identifies the first molecular block with title and property fields removed. The paired evidence retains both digests. Count changes of outcome over every case, including failures. Count identical predictions only where both runs supplied a pose. A changed file can still encode the same binding mode.

### How often does the shortlist contain a good pose?

Run the same `benchmarks.box.judge` command on the sealed outputs with `--ranks 9` and a separate output path. This evaluates every pose the command actually returned, up to nine. Check the digest of every molecular block and compare the first-pose decisions with the earlier evaluation.

```bash
python -m benchmarks.plumbline.shortlist "$R/nine.csv.gz" \
  --predictions "$R/paired" --original "$R/paired/scores.csv.gz"
cp "$R/nine.csv.gz" "$R/paired-evidence/"
(cd "$R/paired-evidence" && shasum -a 256 study.json nine.csv.gz > nine.sha256)
```

A top-nine hit needs the geometry threshold and all 20 physical checks on the **same** pose. The denominator includes cases with fewer than nine poses and failed commands. The gap between top nine and top one counts how many cases a perfect choice from the saved shortlist could rescue. It says nothing about candidates the search discarded.

For [Crossbeam](crossbeam.py), export the three flexible and coverage runs under the prefix `crossbeam` using the same ledger command as for the other timed methods. Store the independent evaluation of the saved alternatives as `crossbeam.nine.csv.gz` beside that ledger. From the evidence directory, run `shasum -a 256 crossbeam.json crossbeam.nine.csv.gz > crossbeam.nine.sha256`. Store the paired comparison in the `tandem` subdirectory. From the repository root, run `python -m benchmarks.plumbline.crossbeam benchmarks/plumbline/evidence`. It checks that the input manifests match and reports gains, losses and receptor-group intervals at ranks 1, 3, 5 and 9 for both 1 Å and 2 Å. These intervals describe each comparison individually.

### Waterline comparison on a fixed pool

[Waterline](waterline.py) runs the three searches used by Lagoon once per case and saves one prediction for each comparison. The [alternative weights](evidence/waterline/equations.json) come from the earlier calibration and feature comparisons on external data. To extract them again, run `python -m benchmarks.plumbline.waterline freeze "$R/curves/fits.json" "$R/refits/fits.json" "$R/equations.json"` on the training machine. The hashes in that archive identify the exact fit records including their timings. Compare the weights and training membership when repeating the fits.

```bash
mkdir -p "$R/energy"
cp "$W"/{dory,nacre,cove,lugsail,force,astrolabe-force}.json "$R/energy/"
cp benchmarks/plumbline/evidence/waterline/equations.json "$R/energy/"
python -m benchmarks.plumbline.waterline run "$R/inputs" "$R/energy" "$R/waterline" \
  --workers 16 --archive "$R/seabed-raw"
```

Seal the `waterline` directory and run the same rank-one evaluator as above. After scoring, run `python -m benchmarks.plumbline.waterline verify --predictions "$R" --evidence "$R/verified"` on the analysis machine. It verifies the seal saved before scoring as `prediction.sha` in the parent directory, checks the hashes of the pose files and exports an index for every selected candidate. It also checks that two scores choosing the same original candidate give the same verdict and that the force and guard steps preserve the chosen index.

Five outputs use the full score, cofactor penalty, local average, clash repair and strain check. `local_only` skips the force update. `leeway_one` and `lagoon` apply one and two Leeway steps. `astrolabe_one` and `azimuth` apply one and two Astrolabe steps. All five must start from the same candidate in every case. Each uses at most one set of 68 motion coefficients.

The minimum-energy row uses the lowest native energy among all three searches. The equal-weight control uses fixed signs and measurements scaled by their variation in training pools. It uses no outcome labels to set the weights. The other raw equations use fitted coefficients. No raw row moves any atoms. The output comparisons keep the same voting, movement and physical checks across equations. Even when the ranking equation uses only physical contacts, the numerical box guides the search and contributes two terms to the displacement field.

### How much of the raw search pool is usable?

The optional `--archive` flag saves the original poses before voting or displacement. Each sealed case receipt contains the digest of its archive. [Seabed](seabed.py) examines 1,846 cases where all predictions share the reference frame. PoseX-CD requires a separate protein alignment for each pose. Its 926 cases are omitted from this diagnostic and included in the main results.

Run the first command in the scoring environment once predictions are sealed. Run the second on the analysis machine after the Waterline verification above.

```bash
PYTHONPATH="$B:$PWD" "$SCORE" -m benchmarks.plumbline.seabed run "$B" "$R/inputs" \
  "$R/waterline" "$R/seabed-raw" "$R/seabed.csv.gz" --workers 7
cp "$R/seabed.csv.gz" "$R/verified/"
python -m benchmarks.plumbline.seabed report "$R/verified" --predictions "$R"
(cd "$R/verified" && shasum -a 256 study.json seabed.csv.gz > seabed.sha256)
```

We record the rank of the first pose within 2 Å under three orderings. They use search energy, Lugwall’s 410-term contact score, and the same score with the cofactor penalty. Each ordering contains the entire pool. The distance between the two heavy-atom centroids bounds RMSD from below for any atom permutation. We skip a pose only if this distance exceeds 2.001 Å for every reference, allowing for coordinate rounding. The remaining poses use the pinned PoseBusters symmetry calculation. The energy and contact winners must reproduce the geometry decisions of the normal verifier.

For the cofactor-adjusted order we also ask which of the first 128 candidates is the earliest to meet both criteria. We send geometrically eligible predictions to the full physical verifier in order until the first success. The reported rank is zero if there is no success. The table keeps the checked ranks and their 20 flags. These are **unmodified candidates**. Voting, coordinate updates and clash repair can recover poses that none of the original candidates supplied.

### Report results by ligand flexibility

Use RDKit's strict count of rotatable bonds on the prepared query SDF. The reporting script checks the SHA-256 of each panel manifest and every query. No pose coordinates from a prediction or experimental answer enter the grouping. These are exploratory subgroups. The docking commands use one fixed profile for every case.

```bash
E=benchmarks/plumbline/evidence
python -m benchmarks.plumbline.flexibility --inputs "$R/inputs" --file "$R/rotors.csv.gz"
cmp <(gzip -dc "$R/rotors.csv.gz") <(gzip -dc "$E/rotors.csv.gz")
python -m benchmarks.plumbline.compare "$E/guard.csv.gz" "$E/wherry.csv.gz" \
  --against 'GNINA default' --subset 'rotors/8+'
```

### Verify the Trim baseline

The 0.17 checker verifies the code and trained models that produced the published Trim results. Run it against that version, then join its recorded first poses to the new ones by case ID. The following commands use a new directory under the run folder and leave the current source tree intact.

```bash
release=038128fddb52b49a122aa8d88fe8995bc79ab20f
test "$(git rev-parse 'v0.17.0^{commit}')" = "$release"
git diff --exit-code "$release" -- benchmarks/trim/evidence
mkdir "$R/trim-release"
git archive "$release" | tar -xf - -C "$R/trim-release"
(cd "$R/trim-release" && python -m benchmarks.trim --check)
python -m benchmarks.plumbline.compare benchmarks/trim/evidence/verified.csv.gz \
  benchmarks/plumbline/evidence/headland.csv.gz --against w1-box/first
```

`w1-box/first` is Trim Deep with the numerical box alone. The timing rows in this comparison come from different processors. The new [paired timing study](#timing-a-control-on-the-same-cpu) runs GNINA with the selected Plumbline profiles on a shared machine.

## Scoring

Record the prediction hashes before making the answer files available. Adapt the directory list to the arms in the run. Use the benchmark repository as `B` and its pinned evaluation interpreter as `SCORE`. The scorer checks rank one only. A hit requires aligned, symmetry-aware heavy-atom RMSD ≤ 2 Å **and** all 20 physical checks on that pose. A missing or unreadable output counts as a miss. No external relaxation follows inference.

```bash
studies=(first core full skiff rigid flexible caravel mixed rings)
(cd "$R" && find "${studies[@]}" -type f -print0 | \
  LC_ALL=C sort -z | xargs -0 sha256sum > first.sha && sha256sum first.sha > seal.sha)
# On the scoring machine, verify the transferred files and use the same input tree.
(cd "$R" && sha256sum -c seal.sha && sha256sum --quiet -c first.sha)
PYTHONPATH="$B:$PWD" "$SCORE" -m benchmarks.box.judge "$B" "$R/inputs" "$R/scores.csv.gz" \
  "${studies[@]/#/$R/}" \
  --workers 16 --ranks 1 --split-case wierbowski-added/w1975 --split-case posebusters/8F4J_PHO
python -m benchmarks.plumbline.audit "$R" "${studies[@]}" --out "$R/checks.json"
python -m benchmarks.plumbline.compare "$R/scores.csv.gz" --out "$R/report.json"
python -m benchmarks.plumbline.timing "$R/flexible" "$R/scores.csv.gz" --out "$R/latency.json"
```

The evaluator can split distinct poses from one case across workers. The example does this for two slow cases. PoseBusters fails to build the conformer ensemble for `w1975` and cannot reuse a cached energy estimate. The energy check fails and the case stays in the denominator. Earlier runs used the ordinary queue for this case or split it across workers. Scheduling takes place after the docking timer stops. All runs use the same physical checks, RMSD cutoff and case list.

The [comparison](compare.py) pairs the predictions with the same cases in the [CPU control ledger](../trim/evidence/controls.csv.gz). It resamples receptor groups within each benchmark 10,000 times. The confidence intervals describe the variability of paired results across groups. They do not correct for trying multiple methods during development. The timing comparison uses the 2,766 cases with timing records for every CPU control. All 2,772 cases remain in the accuracy denominator.

The [stability check](stability.py) repeats the paired comparison with 200,000 draws and reports the effect of dropping each benchmark. For simultaneous intervals it estimates each profile’s standard error from its bootstrap replicates. On each draw it takes the largest absolute departure from the observed gain in units of the corresponding standard error. The 95th percentile of those maxima sets a common multiplier for the intervals. The calculation uses the same resampled groups for every profile and keeps each benchmark’s weight fixed. It covers the listed profiles against one frozen control. It cannot account for unrecorded development choices or guarantee performance on unseen data.

The optional `--all-controls` analysis uses the same draws for every method. The `pooled` interval accounts for selecting a profile and any of the five controls in the combined result. The wider `broad` interval also covers all five individual benchmarks, so it accounts for choosing which one to highlight. Neither interval covers other cutoffs or subgroups.

```bash
python -m benchmarks.plumbline.stability --studies clock compass fairway guard headland wherry
python -m benchmarks.plumbline.stability --all-controls --out "$R/intervals.json"
python -m benchmarks.plumbline.protection "$R/nacre-run" "$R/reef"
python -m benchmarks.plumbline.protection "$R/reef" "$R/lagoon"
```
