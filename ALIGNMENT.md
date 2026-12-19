# Source-balanced alignment
Before scoring, fix equal weights on the prior focused features and a bidirectional alignment. Match one sentence per expert and average reverse coverage by source to avoid weighting verbose sources by length. Use explicit opposing symptom states as a warning. These are heuristic features, never clinical verdicts. Keep the previous two splits, nested panel, six-feature grader and .005 primary gain, positive repeat and positive lower paired 95% bound versus the submitted run. Compare the focused retriever too. No test or submission.

Local official-script results on the same 105 development cases, ordered EN / ZH.

- Primary 0.44649 / 0.50725
- Repeat 0.43541 / 0.49990
- Primary paired gain intervals vs submitted baseline from 500 case resamples were [−0.00260, +0.00242] / [−0.00357, +0.00988].

Neither passed. To reproduce after CPU_RESULTS.md run python alignment.py, then use claim_eval.py with --cache private/alignment.jsonl, matching --seed and --inner for each run and new --out paths. Compare against the submitted bilingual run as in CPU_RESULTS.md.
