# MEDIQA • CPU model selection before GPU training

**Keep the existing bilingual grader.** None of the 16 CPU alternatives beat its composite in either language on either strict partition. The most informative new result is that using the supplied references matters, especially in English. The largest avoidable loss came from treating small differences between scores as decisive preferences.

**Next decision.** Run the previously specified single metric-conditioned XLM-R-base experiment once, starting with a resumable timing pilot. A frozen general-purpose entailment encoder is insufficient. Whether end-to-end training can teach it better clinical distinctions is still open. No evidence here predicts .60. Reaching .60 on strict 2027 requires another .17073 EN and .11193 ZH over the preserved model.

## Evidence

Each number is a pooled out-of-fold development composite from the unmodified official program, checked against the diagnostic implementation. No test labels or leaderboard calls. The original Codabench result .4466 EN / .5043 ZH used a different partition. Compare the strict rows below with one another.

| Grader or controlled change | EN 2027 | ZH 2027 | EN 73 | ZH 73 |
|---|---:|---:|---:|---:|
| **Preserved grader** | **.42927** | **.48807** | **.43450** | **.48158** |
| Frozen cross-encoder, primary | .34092 | .40188 | .35627 | .39676 |
| Remove reference text | .24919 | .37996 | .26668 | .37316 |
| CLS instead of masked mean | .30274 | .36993 | .33353 | .36693 |
| Shared slope with distinct intercepts | .28205 | .31722 | .28551 | .30719 |
| Panel MSE alone | .33673 | .40152 | .35303 | .39189 |
| No tie merging | .27393 | .34665 | .28003 | .33847 |
| Halve distances for tie decisions | .38624 | .42869 | .38507 | .42030 |
| Double distances for tie decisions | .32012 | .37734 | .32086 | .37067 |
| Per-reference individual labels | .34338 | .40009 | .36057 | .39755 |
| Per-reference repeated panel labels | .37249 | .41085 | .38691 | .40588 |
| Majority margin target | .35276 | .41566 | .36620 | .39930 |
| Normalized advantage target | .34369 | .40555 | .36204 | .40005 |
| Existing dimension-specific tie gaps | .40135 | .43754 | .41228 | .43039 |
| Fixed quarter-point gap | .35679 | .42948 | .37474 | .41366 |
| Panel MSE plus ternary pair loss | .29422 | .36219 | .28477 | .36296 |
| Add relative correlation loss | .32518 | .36925 | .30188 | .35694 |

**Why the tie decision matters.** Gold expert votes are tied on 1,509 of 1,995 EN pairs and 3,813 of 5,250 ZH pairs. Of those ties, 953 EN and 2,560 ZH pairs have different panel means. The frozen primary predicts just 614 and 1,240 ties. Its signed squared pair penalty only increases the weight of within-case residual variance by 1.75 for three candidates and 1.625 for five. It cannot distinguish a majority tie from a decisive preference with the same mean difference.

| Locked 2027 | Direct | Pair | Relative | Composite |
|---|---:|---:|---:|---:|
| EN preserved | .21411 | .67218 | .40151 | .42927 |
| EN frozen primary | .20676 | .40702 | .40898 | .34092 |
| EN same scores, old gap rule | .17074 | .68020 | .35312 | .40135 |
| ZH preserved | .29760 | .68686 | .47975 | .48807 |
| ZH frozen primary | .29188 | .41257 | .50118 | .40188 |
| ZH same scores, old gap rule | .24621 | .63886 | .42755 | .43754 |

The old rule uses closest-cluster merging and existing dimension-specific spans. It recovers much of pair accuracy while sacrificing both correlations. Training directly on ties also failed. The three-term loss pushed EN pair accuracy to .69173 but reduced direct agreement to .07959. A model that outputs ties everywhere would have superficially strong pair accuracy and undefined relative correlation. Never select on pair accuracy alone.

## Uncertainty and limits

Strict five-fold CV kept both languages and all annotations of 105 encounters together in 91 connected groups defined by identical normalized candidate or reference text. The first manifest is hash-locked. Seed 73 repartitions the same groups. These are repeated observations on the same development data. Undetected paraphrases may remain.

For each of 5,000 paired bootstrap draws we resampled 91 whole groups, recomputed the components, then averaged the two partition deltas within each draw. Intervals are percentile 95% and p-values are two-sided, null-centered and unadjusted. They condition on the fitted predictions. Repeated experiments on one development set make these exploratory.

| Difference | EN delta [interval], p | ZH delta [interval], p |
|---|---|---|
| Primary minus preserved | −.08329 [−.11514, −.05009], .0002 | −.08550 [−.11250, −.05724], .0002 |
| Include references minus omit | +.09066 [.04712, .13454], .0002 | +.02276 [.00252, .04270], .0272 |
| Primary minus continuous | +.07161 [.05957, .08421], .0002 | +.05676 [.04988, .06403], .0002 |
| Pair term minus MSE alone | +.00371 [−.00298, .01121], .3019 | +.00262 [−.00097, .00613], .1504 |
| Old gaps minus primary | +.05822 [.03981, .07697], .0002 | +.03465 [.01480, .05590], .0012 |
| Old gaps minus preserved | −.02506 [−.05555, .00729], .1220 | −.05086 [−.08036, −.02046], .0022 |

The three-term ZH loss had undefined relative correlation in 2,272 joint draws. We withhold that interval and p-value. The [aggregate record](docs/preflight.json) retains all component scores, per-dimension screens, tie counts, bootstrap means and failure counts. The gap-rule and loss experiments followed inspection of the initial results.

## Design implications

* **Keep the supplied expert references and explicit metric conditioning.** Removing reference text hurts. The experiment cannot distinguish clinical reasoning from surface cues or changes in truncation. No external retrieval is required for this signal. Pooling by masked mean consistently beats CLS here. Slopes shared across all metrics without a metric input performed poorly. That control cannot establish how a fine-tuned model with a metric prefix will perform.
* **Keep a single continuous panel-grade head.** Fitting each expert's individual rating underperformed repeating the panel target for each reference. No reliable gain from increasing emphasis on pair training. Keep the predeclared Phase 1 loss for comparability. Save continuous predictions before merging ties, so diagnostic rescoring never requires retraining.
* **Keep the 512-token budget for the first run.** With the XLM-R tokenizer, 428 of 5,880 EN pairs and zero of 13,125 ZH pairs exceed the limit. Each affected EN grade still has three untruncated references. Existing EN baseline MAE was .220 for affected grades and .230 elsewhere. This is descriptive, not an ablation of XLM-R context length. The kit cannot test image dependence.
* **Spend in stages.** One fold uses 28,960 training pairs out of 152,040 for two epochs over all five folds. Full CV also scores 19,005 held pairs. Measure the first fold and budget roughly five times its compute for the complete run, with additional allowance for setup and variable lengths. No CUDA measurement or rental yet. Keep the GPU only while running and save the private run folder on approved persistent storage before terminating it.

## Reproduction and promotion

CPU probes use [multilingual MiniLMv2 XNLI](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/tree/0a71e92a985b6e1ad1828cf67ce9c459639c1dca) frozen at six layers. Encode 4,725 unique pairs once without a metric prefix. Fit a separate linear readout per language and dimension on training-fold data only. The primary readout uses normalized features, ridge 1 and the same squared-difference term and tie rule as Phase 1. See [primary protocol](PREFLIGHT_PROTOCOL.md), [target tests](PREFLIGHT_TARGETS.md), [loss follow-up](PREFLIGHT_LOSS.md) and [GPU design](PHASE1.md).

To reproduce the CPU suite from the repository root, install requirements.txt, a C++17 compiler and supply the approved kit and exact private strict2027.jsonl and strict73.jsonl under the indicated directory. These artifacts are deliberately excluded from Git. The GPU run requires only the kit and the pinned public checkpoint.

```bash
bash phase1/preflight.sh private/startingkit.zip private/research preflight
python -m unittest discover -s tests
python -m phase1.run --dry-run --device cpu
python -m phase1.run --device cuda --pilot --out private/phase1/cv-2027
python -m phase1.run --device cuda --resume --out private/phase1/cv-2027
```

The pilot stops after fold one with runtime and peak allocation. Resume checks the configuration, code hashes and ordered held keys, skips verified folds and reruns any unfinished fold. Only complete CV is scored. A full CPU rehearsal replayed frozen predictions through fold storage, decoding and official scoring for all 4,095 grades. Rounding before decoding caused small discrepancies in relative ranks. Retaining raw precision through merging and rounding once to a binary grid of 2⁻³⁰ reproduced both composites. The two-batch CPU smoke used a random tiny network. The pilot control-flow test used stand-ins for CUDA. Neither measures fine-tuned XLM-R quality.

Keep the original model until a challenger gains at least .005 on the locked partition, repeats positively and has a positive paired lower bound in the language being considered. The GPU runner currently locks 2027. A qualifying run would require a separately locked repeat. No model selection on fold one or the hidden test set.
