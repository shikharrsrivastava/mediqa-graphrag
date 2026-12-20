# Can better retrieval improve the MEDIQA grade?

**Keep the submitted bilingual grader.** The most consistent challenger adds sentence matching for English and a correction for the severity of the Chinese expert panel. It gained 0.00179 EN and 0.00182 ZH on average under stricter grouping. Both intervals span zero. No challenger earned promotion under the [original protocol](TRANSFER_PROTOCOL.md). The combination was [chosen after looking at original development scores](RECHECK.md) and fixed before inspecting the stricter results.

These are out-of-fold development scores from the official local program. Only the original baseline went to Codabench (0.4466 EN and 0.5043 ZH). No hidden labels, external grading service or additional submission were used. The two languages have separate rankings.

## Official three-component means

Every entry compares the same cases and folds to a matching baseline. The baseline in strict rows was retrained, including the inner stacking folds. Comparing a strict challenger to the original submitted row would mix model and split effects.

| Split | Seed | EN baseline | EN combination | EN token | ZH baseline | ZH combination | ZH token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Encounter | 2027 | .446582 | .449504 | .449227 | .504261 | .505834 | .503352 |
| Encounter | 73 | .437988 | .439586 | .440011 | .497663 | .499591 | .497032 |
| Text group | 2027 | .429265 | .431292 | .429807 | .488066 | .489708 | .486818 |
| Text group | 73 | .434499 | .436056 | .433684 | .481579 | .483582 | .480596 |

The token arm adds a contextual E5 token scorer to the existing grades. It pools new estimates within each existing tie. The combination uses a ridge correction based on matching sentences from the supplied references against a training-only background, including the ten closest unrelated references. Chinese uses the baseline plus 0.35 times the mean training-fold severity of the assigned panel, with ten pseudo-cases of shrinkage per rater. This depends on consistent expert identifiers. It outputs the same value across raters. The new adjustments left pair accuracy unchanged.

| Seed 2027, original | Direct | Pair accuracy | Relative | Composite |
|---|---:|---:|---:|---:|
| EN baseline | .22815 | .69173 | .41987 | .44658 |
| EN combination | .23265 | .69173 | .42414 | .44950 |
| ZH baseline | .30897 | .69886 | .50496 | .50426 |
| ZH combination | .31358 | .69886 | .50507 | .50583 |

## Paired evidence

105 encounters contain 91 connected groups, largest six. We connect encounters transitively when any same-language candidate or reference is identical after Unicode normalization, case folding, and removing punctuation, spacing and underscores. These are operational text groups. Paraphrases and unknown patient overlap may remain. Every fold keeps all metrics, raters and languages for a case together. The strict folds also keep each connected group together. The change of fold assignments means we cannot attribute the whole score drop to duplicates.

For each of 5,000 draws, sample 91 groups with replacement. Retain every encounter and vote within sampled groups and its multiplicity. Use identical draws for all models, languages and seeds. Recompute all three components, including tied ranks, before taking differences. Average the two seed differences **inside each draw**. The two seeds reuse the same people and answers. The mean is a stability summary, not the score of a new ensemble. Code checks weighted statistics against explicit repetition and full-sample scores.

| Arm | Split | Language | Mean observed gain | Bootstrap mean | Paired 95% percentile CI | Two-sided p |
|---|---|---|---:|---:|---:|---:|
| Combination | Encounter | EN | +.002260 | +.002261 | [−.000241, +.004726] | .0772 |
| Combination | Encounter | ZH | +.001750 | +.001711 | [−.000323, +.003536] | .0756 |
| Combination | Text group | EN | +.001792 | +.001793 | [−.000793, +.004403] | .1718 |
| Combination | Text group | ZH | +.001822 | +.001765 | [−.000195, +.003451] | .0514 |
| Token | Encounter | EN | +.002334 | +.002338 | [−.000819, +.005720] | .1562 |
| Token | Encounter | ZH | −.000771 | −.000764 | [−.002501, +.000915] | .3865 |
| Token | Text group | EN | −.000137 | −.000127 | [−.003312, +.003068] | .9308 |
| Token | Text group | ZH | −.001116 | −.001129 | [−.002732, +.000489] | .1708 |

For the original **EN 2027** finding, the updated result is +.002922, bootstrap mean +.002936, CI [+.000047, +.005861], p = .0502. The repeat is +.001598, CI [−.001020, +.004164], p = .2224. The percentile interval uses the tails of the observed bootstrap distribution. The p-value uses the fraction of absolute null-centered deviations at least as large as the observed effect, with a plus-one correction. These are different procedures and may differ near .05. The small positive endpoint does not justify promotion.

These are unadjusted exploratory tests conditional on fixed held-out predictions. They omit retraining and model-selection uncertainty. None of the four seed-averaged combination tests survives Holm adjustment (smallest adjusted p = .206). Earlier 500-draw individual-encounter estimates are archived only. The gate requires a primary improvement of at least .005, a positive repeat and a positive interval lower bound. A fresh evaluation set is needed for confirmation.

## Why direct agreement is weak

| Diagnostic, average over metrics | EN | ZH |
|---|---:|---:|
| Identical scores from every rater | 17.6% | 27.5% |
| Each rater vs mean of the remaining raters | .1992 | .3283 |
| Baseline vs individual ratings, official direct | .2281 | .3090 |
| Same predictions vs mean expert rating | .3721 | .4764 |
| Upper bound for direct on this panel | .5923 | .6183 |
| Case means, Pearson | .3520 | .5029 |
| Deviations within each case, Pearson | .4525 | .5882 |
| Pair decisions scored as ties, macro average | 72.1% | 72.6% |

The peer and panel-mean comparisons use labels solely for diagnosis. Direct uses an average of three correlations. A single grade cannot satisfy conflicting individual opinions. Averaging the target reveals more signal, yet the model still misses much of the consensus. The [projection bounds](PANEL.md) apply to this development panel and may be unattainable. The large gap below those bounds is a reason to keep improving the grader. On strict 2027, correlations with the panel mean fall to .3463 and .4592. Between-case difficulty is harder to predict than relative quality within a case.

Calibration alone is insufficient. Doubling the baseline case offset gave .44226 EN and .49994 ZH. Halving gave .44603 and .50210. The English sentence correction applied only to the case mean reached .44706, compared with .44859 when applied only to differences within the case. Chinese panel identity helps modestly. English has constant panel membership. Matching each expert to their own reference gave .44788 and .50528. Deliberately rotating expert targets gave .44780 and .50537. That small difference provides little support for individualized reasoning.

## What retrieval buys

Each candidate already has the required references. In-case matching estimates coverage, relevance and possible conflict. Historical search here measures whether a match is unusually specific compared with other training cases. It contributes no additional medical ground truth. No external corpus was used.

| Similarity | EN proxy R@5 / MRR | ZH proxy R@5 / MRR | EN / ZH composite with added evidence, 2027 | Search seconds EN / ZH |
|---|---|---|---|---|
| Character overlap | .145 / .328 | .128 / .334 | .44944 / .50404 | 5.92 / 1.33 |
| Mean E5 | .166 / .370 | .145 / .352 | .44728 / .50341 | .11 / .27 |
| E5 sentence maxima | .208 / .435 | .176 / .388 | .44950 / .50309 | 4.49 / 3.33 |
| Sentence plus character | .218 / .458 | .173 / .384 | .44874 / .50415 | 10.41 / 4.67 |

The proxy asks if each candidate retrieves its own encounter's references from the development collection. Those matches are already supplied in the task. No independent passage relevance labels exist. Hybrid won the English proxy and lost to sentence matching on grading. Search timings exclude encoding. The screen matches the official program on checked arms. See the [audit](EVIDENCE_AUDIT.md) for definitions.

**Do historical cases help?** Keep the same grader, bilingual features and learner. Remove the training-background and hard-negative columns. This keeps the mean, standard deviation and maximum similarity to supplied answers. Adding historical comparisons back improved English by .00075 on original folds and .00065 on strict folds, averaged over seeds. Chinese changed by −.00006 and +.00018. Strict paired intervals were [−.00105, +.00234] EN and [−.00046, +.00089] ZH. Neither result supports a separate historical index. This experiment tests training references as distractors. Retrieval of curated external clinical guidelines remains untested.

The [earlier repaired graph](CLINICAL_RESULTS.md) changed EN by −.00051 and ZH by +.00044 against the matched flat model in the primary run. Recovering thousands of structured spans did not produce a comparable grading gain. **Remove the separate GraphRAG pass from the proposed core.** Retain legacy summary features in the frozen comparator. This study cannot establish the value of each internal summary in isolation.

## Representation and ranking ablations

Two-seed mean composites from the development screen. Each removal uses the same bilingual kernel, folds, regression settings and tie decoder. Removing a block also redistributes the other kernel weights. The independent models differ from the frozen ensemble in both learner and inputs.

| Method | EN original | ZH original | EN strict | ZH strict |
|---|---:|---:|---:|---:|
| Submitted recipe | .44229 | .50096 | .43188 | .48482 |
| Combination | .44455 | .50271 | .43367 | .48664 |
| Dense E5 and sentence matching | .41929 | .47007 | .41765 | .46243 |
| Hybrid with lexical, sentence, E5 vectors, tokens and NLI | .41284 | .48746 | .40895 | .47961 |
| Hybrid minus MiniLM entailment | .41792 | .48028 | .40985 | .47614 |
| Hybrid minus tokens | .41653 | .48607 | .40840 | .48028 |
| Hybrid minus lexical block | .41639 | .48890 | .40935 | .47992 |
| Hybrid minus sentence matching | .41427 | .48898 | .40641 | .48711 |
| Hybrid minus tokens and entailment | .41318 | .47643 | .41449 | .47278 |
| Hybrid plus reference and peer consensus | .40646 | .48159 | .40619 | .48020 |
| Baseline with pairwise adjustment | .44290 | .50095 | .43156 | .48510 |
| Baseline with ordinal adjustment | .44333 | .50038 | .43139 | .48410 |
| Baseline with both adjustments | .44379 | .50084 | .43140 | .48451 |
| Independent pairwise and ordinal grader | .39875 | .45331 | .39956 | .45465 |

**Semantics help, but finer matching is inconsistent.** Dense E5 beat the sparse model on original 2027 (.42207 vs .39737 EN, .47099 vs .44601 ZH). Full-window E5 token matching alone scored .39898 and .44649. The token comparison uses layers 8 and 12, windows of up to 480 content tokens and coverage in both directions. This weakens the hypothesis that sentence pooling alone explains the gap. Entailment helped the Chinese hybrid more consistently than English. Removing explicit sentence match features from that hybrid improved Chinese under strict grouping. That arm still includes E5 vectors.

**Learning preferences is insufficient by itself.** One logistic model estimates whether a pair is tied. A symmetric second model estimates direction conditional on a preference. Two ordinal heads estimate the chance of a score of at least .5 and of 1. The independent decoder gained .02807 EN and .01924 ZH in pair accuracy on the primary partition, yet direct and relative agreement dropped enough to lower both composites. The version retaining baseline tie groups had small mixed effects. A preliminary three-class optimizer reached its iteration limit before completing a seed. It produced no result and was replaced by the two-stage model.

**Clinical interpretation remains unresolved.** The existing multilingual MiniLM cross-encoder is a general entailment model. Earlier measurements found 520 of 2,100 English pairs and 44 of 2,625 Chinese pairs truncated. The NLI ablation tests the value of its output, not the medical correctness of reasoning. No new clinical encoder was trained. The current files contain no linked images or original questions. No measured performance gap can be attributed to their absence.

## Can a second grader resolve weak decisions?

After seeing the ablations, we [fixed three rules](RECONCILE.md) using the dense model for English and the hybrid without explicit sentence matching for Chinese. The primary grader was the English sentence and Chinese calibration combination. These comparisons are post hoc.

| Second grader rule | EN 2027 / 73 | ZH 2027 / 73 | Strict EN 2027 / 73 | Strict ZH 2027 / 73 |
|---|---|---|---|---|
| Pool within ties | .45028 / .43922 | .50511 / .49931 | .43139 / .43580 | .48902 / .48349 |
| Resolve all-tied groups only | .44950 / .43959 | .50560 / .50011 | .43336 / .43606 | .48876 / .48303 |
| Average and cluster | .44573 / .42923 | .49968 / .49858 | .43058 / .43350 | .49172 / .48320 |

All-tied groups were changed only if the second model's score range exceeded .10. It gave the largest average strict English lift in this screen, +.002825 vs baseline (95% CI [−.000296, +.006415], p = .0950). The extra English gain over the combination came from one strict partition. The strict Chinese gain vs baseline was +.001072 [−.001315, +.003032], p = .3233. The high Chinese score of .49172 for averaging and clustering came with a loss on original 2027. None merits promotion.

## Next architecture, in order

1. **Train a metric-conditioned multilingual cross-encoder on the supplied references.** Start with a compact XLM-R model. Encode metric, candidate and one reference jointly. Use overlapping windows and aggregate evidence per expert, then across experts. Train ordinal probabilities against individual rating distributions, with a secondary loss for within-case differences. Freeze most layers first. Fit any new weights inside each training fold. Compare against a frozen encoder and the same decoder. This targets the largest unresolved error, predicting consensus across cases. A small GPU pilot is justified for supervised adaptation. The one-off CPU ranking experiments give no evidence that larger inference alone would solve it.
2. **Test domain transfer.** Compare a biomedical encoder such as PubMedBERT on English and a Chinese clinical encoder with documented training data and permission for this use. Hold windows, learner and folds fixed. Measure the difference on factual accuracy and completeness and require improvement in the composite. Audit errors on negation, incorrect treatment, missing follow-up and unsupported specificity before adding clinical evidence. A gain cannot be estimated reliably in advance.
3. **Calibrate the final score and tie decoder jointly.** Use inner-fold predictions to choose a shared tie policy against all three official components. Include a fallback for unseen raters. Evaluate on untouched outer folds with a fixed search budget. A fresh validation cohort would give a more reliable answer than repeated model selection on these 91 groups.
4. **Defer images and external knowledge.** First verify access to the source questions and images and establish how many missed judgments depend on them. If justified, add a matched image ablation. Keep an external knowledge source only if it fixes audited factual errors and passes the same score gate.

## Evidence and runtime

* [Score ledger](docs/transfer-scores.csv) includes both seeds, both languages and methods that failed. Each row is one language, model and partition. Repeated controls are retained. The column score_check identifies official program checks and local screening results. A −100 screen sentinel denotes an undefined correlation from a constant output. Exclude those runs. The earlier shared run failed exact baseline parity and is superseded by fusion_exact. The main score table, the original joint challenger, and the additional all-tied comparison were verified with the competition program.
* [5,000-draw results by component and partition](docs/transfer-bootstrap.json) and [second grader intervals](docs/transfer-reconcile.json) include paired differences and raw p-values. [Previous 500-draw run](docs/transfer-legacy-500.json) is retained for provenance.
* [Direct diagnostics](docs/transfer-diagnosis.json), [reference retrieval proxy](docs/transfer-retrieval.json) and [audit and reproduction instructions](EVIDENCE_AUDIT.md) contain the supporting measurements.
* CPU timing was 1,098 s to encode and match tokens for 1,968 distinct texts and 1,050 answers. Evidence assembly added about 58 s including loading. Strict baseline retraining took 941 and 542 s. With caches ready, the bilingual correction took 3.14 and 5.24 s on original folds. Ranking and ordinal models took 27–46 s per partition. Timings vary with concurrent work. A shared fit or scorer time in the ledger is repeated across rows and must not be summed.
