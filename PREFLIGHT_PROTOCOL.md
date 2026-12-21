# CPU design checks before fine-tuning

Freeze these comparisons before inspecting the new scores. Keep the original Phase 1 recipe and development predictions intact. No leaderboard selection.

* Repeat the 91 connected text-group CV for 2027 and 73. Grade full pooled out-of-fold predictions separately in EN and ZH. Use the official program for the principal comparisons and a checked replica for diagnostics.
* Primary probe uses the frozen multilingual MiniLM XNLI encoder, one candidate-reference pair at a time. Average masked mean representations across the supplied references. Fit a linear panel-grade readout per language and axis with the same squared pair-difference term as Phase 1. Center within each training axis and normalize by training RMS feature-vector norm. Fixed ridge penalty 1 on summed losses. Apply the pre-existing panel-resolution tie rule.
* Controls remove reference text, use CLS pooling, share one slope across axes with distinct intercepts, remove the pair term or omit tie merging. Check scale sensitivity on continuous outputs. No threshold search. These probes cannot establish the performance of a fine-tuned metric-prefixed XLM-R.
* Inspect majority preferences versus mean differences, length truncation, ties and the component scores. Use 5,000 paired resamples of the 91 groups for the primary comparison against the preserved grader, reference removal and decoder effects. Diagnostic intervals are conditional on these fits. Neither partition is new test data.
* A production change still requires at least .005 gain, repeat validation and positive paired evidence. Keep the original grader if uncertain. Never choose a GPU checkpoint from a partial fold.
