# Halley · preserve a precise pose while making a larger correction

The full Aphelion correction improved the agreement decision by 27 physically valid cross-docks at 2 Å but lost 11 at 1 Å. A perfect choice among Aphelion's three final poses would achieve 67.28% across protein groups. Even a single mistake on a small group could lose the entire margin over the 67.25% criterion. Choosing another expert as a whole is unlikely to be enough.

## A movement that can stop

Use the same three starting orientations and probabilities as [Aphelion](ALMAGEST.md). Keep the weight arrays fixed. Consider an objective formed by averaging smooth estimates of capturing the votes within 2 Å. For a rival at squared distance `r²`, take the logistic function of `(4 − r²) / 1.1`. This gives the strongest pull to neighbors near the boundary. Compare that objective with one adding a quarter of the 1 Å function with width 0.5. The narrower term rewards remaining near the high-confidence center. These are surrogates for the chance of including a correct pose, with no assumed calibration to actual success.

Use the ligand's allowed rotations and translations to improve this objective. Match symmetry-equivalent positions in the receptor frame at each step. Cap the maximum distance any atom can move. Apply the usual clearance and internal adjustment to every trial step. Keep only improvements of the same objective and stop on rejection. Use one or three steps. Compare both with starting from the original Aphelion result. Also test one fixed move with a wider cap as a control. Preserve a separate 1 Å count for every comparison.

Require identical Aphelion coordinates on every starting example. Apply the same advancement rule as for [the prior coordinate experiment](COPERNICUS.md) before spending on complete physical checks. Never use a reference pose to choose the starting position, choose a step length or accept a displacement. All examples come from the five purged training folds. The [release criteria](RELEASE.md) remain fixed.
