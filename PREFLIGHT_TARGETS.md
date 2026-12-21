# Exploratory training targets

Use the same frozen pair vectors, pooling and folds as the primary probe. Hold the tie rule fixed. Report every arm. These are CPU screens only.

1. Test fitting individual votes to the corresponding expert reference instead of the panel-mean target. Use a single linear readout per language and dimension with MSE. Normalize the design and ridge as in the MSE control, weight each reference by 1 / panel size and average its predicted scores before clipping. Compare with the same readout fitting repeated panel labels to individual references. The latter isolates the change in supervision from the cost of penalizing dispersion between references.
2. Replace the auxiliary difference target with either the official majority preference times 0.25 or the difference between per-rater normalized advantages times 0.25. Retain panel MSE. A quarter of the range is a fixed scale for relative differences. No tuning. Train on training cases only. Compare to the primary probe and preserve the Phase 1 recipe.
