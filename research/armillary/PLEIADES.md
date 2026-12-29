# Pleiades · when several orientations can pass

Kepler improved on the number of Truss recoveries in every fold but remained below the [development gate](PLAN.md). A weighted vote among the first five corrected orientations recovered 2,182 of 3,521 cross-docks. A perfect choice among those five could recover 2,760. Adding the other four would raise that ceiling by only 57. The first objective is to close the gap within the same five.

A fitting example can have two or more valid alternatives. The pairwise loss compares each valid alternative with a collection of failures. It has no direct incentive to beat the strongest wrong alternative in that list. We can instead maximize the probability mass assigned to the **set** of successful alternatives. We will test this against the following controls on the identical corrected lists.

* Distribute the target uniformly over all successful poses.
* Replace the binary label by a smooth distance target. Suppress poses failing the physical checks when that outcome is known. Keep an explicit comparison with a target confined to verified hits.
* Weight each query equally, by the square root of the benchmark weight or by the benchmark weight itself. The latter gives small protein groups more influence during fitting. Do not use group or task identifiers at prediction.

Start with the 329 pre-correction contact and stability measurements. Compare adding the average contributions of the 48 supporting placements. Train on the five and nine orientation lists. Use exactly the same linear score, with one intercept for moving away from the first mode. A second comparison adds specialist agreement. Combine the new and old predictions only during inference. Models that need the original 84-weight selector must count it. Exclude every held-out label during fitting, including when scaling features. Retain all comparisons, including weak ones. Report both changes relative to Truss and sensitivity to single-case groups.

The second question is how far the most successful choices can move from the measured position. Recount the remaining errors on the same frozen training cases, including errors close to 2 Å and cases where the entire shortlist is too far away. Count the number of good alternatives within the first five. These labels may support diagnostics after freezing predictions. They cannot identify any input to a new docking run.

