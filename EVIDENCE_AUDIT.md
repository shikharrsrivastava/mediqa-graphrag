# What determines the MEDIQA score?

This is a text grading task. The submitted model does not generate a patient answer. Its inputs are an existing answer, independent references and the supplied grouping fields. The photo, original user query, problem complexity, rubric and rating are absent from feature construction. No new imaging study can be inferred from these results. There are no image embeddings to audit. Linking permitted original images would need a verified encounter mapping, aligned questions and a paired text-only control. First check that an image-dependent error actually occurs.

## Audit of the frozen run

The validation ZIP matched the local bilingual predictions byte for byte. Re-running the pinned competition program on 19,005 rows reproduced 0.446582 EN and 0.504261 ZH. Both use 105 encounters, 525 answers per language, and 4 EN or 5 ZH independent references per answer. All system-template values are the missing-value marker. The code checks six-field key coverage. The evaluator ignores rater-specific variations for all three ranking components, taking the first system score per candidate and metric. Extra rows cannot substitute for predicting a better consensus.

| Component | English | Chinese | What limits it |
|---|---:|---:|---|
| Direct | .22815 | .30897 | One score is correlated against multiple individual assessments. EN disagreement .1825 and ZH relevance .2124 are particularly weak. |
| Pair accuracy | .69173 | .69886 | Majority preferences include ties. Correct ordering without exact ties can lose points. |
| Relative | .41987 | .50496 | Estimate relative performance against other answers after standardizing each expert within the encounter. |

The official score averages these components. Correlation components average Kendall, Pearson and Spearman within each metric, then average metrics. Pair accuracy pools comparisons. No alternate blended leaderboard objective is used. See [agreement bounds](PANEL.md) for why disagreement limits the first term.

The original grader combines character TF-IDF, token overlap, E5-small sentence means and nearest matches in both directions. Some ensemble members include graph summaries. Kernel ridge and Extra Trees estimate both average ratings and within-case advantages. An inner-fold ridge stack uses other axes and aligned bilingual predictions. Whole-answer multilingual MiniLM supplies support and contradiction corrections, applied to tied groups in English and before clustering at half strength in Chinese. Predictions have one grade per candidate and axis, repeated across raters. See [judge details](JUDGES.md). A previous audit found MiniLM truncated 520 of 2,100 English and 44 of 2,625 Chinese pairs. Missing details and contradiction can be confounded.

The later clinical branch uses Qwen3-4B to extract clauses, falls back to rule splitting, combines E5, lexical and contextual features, optionally walks a graph, selects one passage per source and summarizes judgments with extra emphasis on the best two. It does not represent every reference equally in that final vote. Recovering 3,174 usable extractions compared with 306 did not improve the primary graph scores. Its English and Chinese effects against flat retrieval were −.00051 and +.00044. [Full matched comparisons](CLINICAL_RESULTS.md). We removed this extra route from new comparisons. The submitted controls retain their original internal features.

## Priorities and cost

| Order | Controlled intervention | Expected benefit before testing | Effort and hardware |
|---|---|---|---|
| 1 | Match contextual tokens in both directions at two E5 layers, compare to lexical and sentence controls | Recover important words lost in a single averaged vector | Moderate, frozen inference on CPU |
| 2 | Contrast in-case matches with hard negatives, add source and peer agreement | Separate generic advice from specific evidence, improve direct correlation | Low to moderate, CPU and cached similarities |
| 3 | Check bilingual fusion, rater calibration and score scaling | Retain correct ties while improving the ordering of scores across cases | Low, CPU |
| 4 | Replace the grade estimate with a metric-conditioned cross-encoder | Potentially larger semantic gain if evidence coverage already suffices | Higher, benchmark a small model before renting GPU |

[MEDIQA-EVAL 2026 overview](https://aclanthology.org/2026.clinicalnlp-1.1/), [ensemble study](https://aclanthology.org/2026.clinicalnlp-1.2/) and [MedAware](https://aclanthology.org/2026.clinicalnlp-1.21/) motivate supervised grading and calibration. Their task and scores differ from this year's three-component metric. They do not establish that adding a visual encoder will help here.

For a future cross-encoder, a 300M parameter model has about 0.6 GB of BF16 weights. Allow 8–16 GB VRAM for small training batches with gradient accumulation, subject to sequence length. At a hypothetical 10–40 pairs/s, one 4,725-pair pass takes 2–8 minutes. Five-fold training, three epochs and 80% training per fold give 56,700 training examples before additional metrics or tuning. At 2–10 examples/s this would take 1.6–7.9 GPU hours. These are planning scenarios for a shared encoder with multiple outputs, not measured throughput. Benchmark first. A larger vision model has no demonstrated incremental value in these runs.

## What retrieval actually changes

There are no adjudicated passage labels in the kit. Two separate tasks are measured.

* **Reference association diagnostic.** Each of 525 answers in each language queries all same-language references. A relevant result is one of the references for that encounter. Each encounter has four distinct English and five distinct Chinese sources. The pool is deliberately harder than the task. The real grader already receives the correct panel. These are association metrics, not fractions of clinically correct facts. There is no use of ratings here. A seeded permutation breaks search ties.
* **Competition experiment.** Each query keeps all of its own references. The competing score functions contrast those matches against the ten hardest unrelated training references and the training background. For training rows, their own case is also excluded from background. Held-out cases never provide distractors for learning. A regularized linear model learns candidate quality from six features per language and corresponding within-case differences. Its estimate adjusts each existing tie group together. This isolates the effect of search scores on direct and relative correlations while preserving the existing tie decisions. The diagnostic ranking itself is never a feature.

The four similarities are cosine over hashed character 2–4 grams, cosine of mean E5 sentence vectors, bidirectional mean of sentence maxima, and the sentence score plus 0.5 times character cosine. One direction measures coverage of the expert answer. The other checks how much of the candidate matches some expert evidence. A close semantic match can be a contradiction. All methods use identical folds and regression settings.

The independent graph-free comparison uses train-standardized kernel ridge for mean and within-case scores. It adds the matched other-language features with 35% weight. The lexical control uses overlap and style, the dense control uses sentence similarities and E5 vectors, and the late-interaction model uses individual token matches in layers 8 and 12 of the frozen encoder. It handles windows up to 480 content tokens and matches in both directions. Multi combines all three and MiniLM probabilities. Joint adds peer comparison and a reference consensus weighting. The author control compares categorical sources. Its failure mode is distribution shift, particularly new sources and the sixth answer at test. No author is treated as a gold label. This branch uses the same learner across arms. Comparisons against the original ensemble change both representation and learner.

The optional Chinese offset is the average within-case rating deviation for each panel member over training cases only, shrunk toward zero with ten pseudo-cases. Average the offsets for the supplied panel and multiply by 0.35. There is one offset per case and metric for every answer. The English panel membership is constant. The Chinese panel has five of seven raters per case. An unknown rater contributes zero. Check ID stability before considering this for deployment. This is a calibration effect, not a retrieval gain. A uniform shift leaves exact relative scores invariant in real arithmetic. The scorer can show tiny rank differences from floating-point normalization.

## Local reproduction

Use the pinned environment and private caches in [JUDGES.md](JUDGES.md). Produce both seeds' bilingual predictions in runs/aug2027/bilingual and runs/aug73/bilingual, each with scores.json. Use the matching original system template and nli.jsonl created by evidence.py. All filenames below are local. The first path in the comparison scripts points to the project containing private/, runs/ and the verified official_scorer.py. Use a fresh cache directory.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
d=private/research
mkdir -p "$d"
python proxy_retrieval.py private/system.jsonl models/e5 private/vectors.sqlite --cache "$d" > "$d/proxy.json"
python margin_eval.py . "$d" "$d/margin"
python refine_scores.py . "$d/margin" "$d/refine"
python transfer_fusion.py . "$d/fusion_exact"
python combined_eval.py . "$d" "$d/combined"
python confirm_transfer.py . "$d/combined" "$d/confirmed" combined --reuse --draws 0
python confirm_transfer.py . "$d/margin" "$d/verified2" sentence --reuse --draws 0
python token_match.py private/system.jsonl models/e5 "$d/token.jsonl"
python evidence_matrix.py private/system.jsonl models/e5 private/vectors.sqlite private/nli.jsonl "$d/token.jsonl" "$d/matrix.jsonl"
python run_transfer.py . "$d" "$d/first"
python strict_baseline.py private models/e5 "$d"
python combined_eval.py . "$d" "$d/family" --strict
python refine_scores.py . "$d/margin" "$d/refine_other" --first "$d/first"
python transfer_fusion.py . "$d/fusion_other" --inp "$d/first"
python expert_alignment.py . "$d" "$d/expert"
python run_transfer.py . "$d" "$d/firststrict" --strict
python margin_eval.py . "$d" "$d/marginstrict" --strict
python refine_scores.py . "$d/marginstrict" "$d/tokenstrict" --first "$d/firststrict" --strict
python margin_eval.py . "$d" "$d/context" --controls
python margin_eval.py . "$d" "$d/contextstrict" --controls --strict
python run_transfer.py . "$d" "$d/ablate" --ablate
python run_transfer.py . "$d" "$d/ablatestrict" --ablate --strict
python rank_transfer.py . "$d"
python reconcile.py . "$d"
python diagnosis.py . "$d" > "$d/diagnosis.json"
python confirm_transfer.py . "$d/first" "$d/verified_first" joint --reuse --draws 0
python confirm_transfer.py . "$d/family" "$d/verified_family" combined --draws 0
python confirm_transfer.py . "$d/refine_other" "$d/verified_token" pool_late --reuse --draws 0
python confirm_transfer.py . "$d/tokenstrict" "$d/verified_stricttoken" pool_late --draws 0
python confirm_transfer.py . "$d/reconcile" "$d/checked_replace" replace --draws 0 --reuse
python confirm_transfer.py . "$d/reconcilestrict" "$d/checked_replace_strict" replace --draws 0
c++ -std=c++11 -O3 -fPIC -shared cluster_stats.cpp -o "$d/cluster.so"
python cluster_stats.py . "$d" "$d/cluster.so" "$d/paired.json" \
  combined:combined family:combined refine_other:pool_late tokenstrict:pool_late \
  context:sentence:supplied contextstrict:sentence:supplied
python cluster_stats.py . "$d" "$d/cluster.so" "$d/reconcile-paired.json" \
  reconcile:replace reconcilestrict:replace reconcile:pool reconcilestrict:pool \
  reconcile:blend reconcilestrict:blend
python transfer_log.py "$d" "$d/scores.csv"
python -m unittest discover -s tests
```

Every experiment on real records is local. Never publish per-example outputs, the private directory, cached vectors, predictions or model weights. See [Data use](DATA_USE.md). The runner evaluates development data only. It cannot submit to Codabench.
