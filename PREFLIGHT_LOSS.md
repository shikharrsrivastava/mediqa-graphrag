# Follow-up after seeing the frozen readout fail on pair accuracy

Explore one score-aware loss. Use the same features, same per-axis linear readout, training-only normalization and two strict partitions. No threshold fitting or additional predictor. Compare the same ridge model before and after optimization.

* Train on the mean of three terms. Use panel MSE, mean smooth three-way log loss on expert majority votes and one minus the correlation of softly standardized within-case scores with mean expert advantages. Equal weights are a diagnostic choice based on the three official terms. These are surrogates, not the scorer. Constrain weights with the original ridge penalty divided by training candidate count.
* Use the original half-panel-step tie boundary for decoding. Parameterize the three pair logits as negative difference, a constant tie margin, and positive difference, divided by half the margin. Use that margin as the smoothing scale for within-case standard deviation. Optimize with 40 iterations of CPU L-BFGS. Run both pair loss alone with MSE and all three terms. Evaluate raw linear predictions clipped to [0,1] then decoded. Keep the baseline and GPU configuration frozen.
* Exploratory only. Both folds reuse previously inspected cases. Report all outcomes and test the three-term readout against the primary probe and baseline.
