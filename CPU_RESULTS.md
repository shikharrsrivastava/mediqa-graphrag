# CPU GraphRAG experiments

## Retrieval changes

For every candidate sentence, score each available expert sentence using multilingual E5, a small bilingual clinical dictionary and a query-specific graph. Compare personalized PageRank with the centrality from uniform restart, so generic sentences lose the advantage of being well connected. Reward matches on topic, body site, administration route and clinical change. Discount mismatches about family, conditional advice and previous events. These are imperfect lexical rules. Keep both negated and positive evidence.

The preselection logit equals 15.6 times cosine plus 0.55 times the natural log of the ratio of consensus-weighted PageRank to uniform-restart centrality, plus the context feature. Each expert contributes their highest-ranked passage. Add 1.35 times MiniLM's non-neutral probability. Take two distinct sources and softmax their final logits scaled by 0.65 for evidence aggregation. This avoids letting one verbose source take all five shortlist slots. Numeric matching remains brittle, and changing dose, unit or subject can fool the model.

## Passage checks

Each row counts retrieved passages from two selected per query, among five choices. Each set has 12 bilingual scenarios with 48 relevant passages. The first set informed the rules. The second was written by the same developer after the retriever was frozen. Both sets use fabricated text and handwritten relevance judgments. Translations are related. They measure retrieval behavior only. Each fabricated source has one passage, so the checks do not measure the effect of within-source selection.

| Method | Original /48 | Additional /48 | Both passages found on additional queries /24 |
|---|---:|---:|---:|
| E5 only | 14 | 18 | 1 |
| Original weighted graph | 22 | 19 | 2 |
| Previous graph + MiniLM | 22 | 21 | 1 |
| New model without context rules | 20 | 21 | 0 |
| New model without graph | 37 | 27 | 7 |
| New full retriever | 34 | 28 | 7 |

The context features account for most of the observed improvement. Across both sets the context variant without the graph retrieved 64 of 96 passages versus 62 with the graph. These results do not establish a graph advantage. In the demo, use English case 17 to see why anatomy matters and case 18 for a timing failure. Chinese case 22 shows a gain from graph traversal, although one passage still goes missing.

## Removing one expert at a time

On real development references, rebuild after removing every source in turn. Compare the first passage before MiniLM only when its source remains. Stability increased from 4,321/4,767 to 4,706/4,767 in English and from 5,400/5,832 to 5,770/5,832 in Chinese. The selected source can differ across methods. High retention can also reflect reliance on lexical matches. This test cannot tell if the selected passage is right.

## Grading experiments

The primary arm uses the earlier correction recipe. The alternative pooled model uses standardized per-answer and within-case differences across metrics, with a regularized correction before deciding ties. The dense control also selects one passage per expert, but uses E5 without graph or added context rules in that selection, plus the same MiniLM step. Both controls retain the original scoring ensemble's existing graph features. The separate exploratory multiscale model combines the new evidence with full-answer inference and bidirectional sentence coverage.

The exploratory tie-preserving alternative moves whole baseline tie groups toward the graph model with pooled adjustments, while preserving candidate order. I added this diagnostic after observing that freer corrections reduced pairwise accuracy. The multiscale and tie-preserving variants are exploratory only.

The official scorer evaluates 19,005 rows from the same 105 cases. Only the baseline in the primary column went to Codabench. The repeat column changes the five case folds and retains both languages together. Inner predictions use three folds. Each primary experiment required at least +0.005, positive change on repeat and a positive lower 95% paired bootstrap bound. Confidence intervals describe 500 case resamples with predictions fixed. Earlier use of the development data still permits selection bias.

The combined dense and graph run scored 17,566 unique pairs for 1,050 answers on CPU in about 269 seconds for inference and aggregation. Cached embeddings, setup and subsequent scoring are separate. This was a shared Linux CPU, not a Mac timing.

| Method | EN primary | ZH primary | EN repeat | ZH repeat |
|---|---:|---:|---:|---:|
| Submitted baseline | 0.44658 | 0.50426 | 0.43799 | 0.49766 |
| Previous graph + MiniLM | 0.44663 | 0.50946 | 0.43637 | 0.49927 |
| New graph | 0.44586 | 0.50613 | 0.43472 | 0.50036 |
| Dense control | 0.44704 | 0.50553 | 0.43433 | 0.50540 |
| New graph with pooled adjustment | 0.43850 | 0.49679 | 0.42730 | 0.49166 |
| Dense with pooled adjustment | 0.42975 | 0.50027 | 0.42248 | 0.49535 |
| Multiscale exploratory | 0.41708 | 0.48700 | 0.39612 | 0.48832 |
| Preserve baseline ties exploratory | 0.43882 | 0.50292 | 0.42761 | 0.49695 |

Primary paired 95% intervals versus submitted baseline for focus

- EN gain -0.00072, interval [-0.00347, +0.00225]

- ZH gain +0.00187, interval [-0.00685, +0.01046]

Primary paired 95% intervals versus submitted baseline for pool-focus

- EN gain -0.00808, interval [-0.02581, +0.00952]

- ZH gain -0.00747, interval [-0.02097, +0.00795]

After removing 21 cases with shared normalized text the primary change was still small. English went from .446575 to .446002 and Chinese from .512303 to .515352. No challenger passed the original gate. Keep the submitted baseline for now.

## Why the score did not follow retrieval

On a fabricated query about pain in the right ankle, the updated system retrieved both the correct confirming passage and the correct refutation. MiniLM assigned the sentence "Pain is absent in the right ankle" about .506 support and .320 contradiction. The evidence was relevant, but the classifier preferred the wrong interpretation. The example shows a failure mode, not its frequency. The next useful measurement is a blinded relevance and contradiction audit of real cases by an authorized reviewer.

The primary Chinese relative correlation rose from .5050 to .5137 but pairwise accuracy fell from .6989 to .6897. Preserving ties recovered baseline pair accuracy, while losing relative correlation. Do not infer that a GPU alone will close this gap.
## Reproduction

Set up as in README.md and RESEARCH.md, including the private panel and nested prediction caches per CLAIMS.md. The multiscale run also needs the prior claims and whole-answer NLI caches. Only use authorized infrastructure. Private query input is a JSON object containing a claim string and a references array with one text per source. Printed evidence and generated caches must remain private. The demo always uses fabricated examples.

```sh
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover
python focused_demo.py --out private/replay.html
python focused_stability.py
python focused_batch.py
for seed in 2027 73
do
  python focused_eval.py --seed "$seed" --inner "runs/cache$seed" --out "runs/cpu$seed"
  python multiscale.py --seed "$seed" --inner "runs/cache$seed" --out "runs/multi$seed"
done
for arm in focus pool-focus
do
  python compare.py private/ratings.jsonl runs/aug2027/bilingual "runs/cpu2027/$arm" --scorer official_scorer.py --draws 500 --summary "runs/cpu2027/$arm/paired.json" --sensitivity-template private/system.jsonl
done
```

For a local retrieval trace use `python focused_query.py private/example.json`. Use the following fabricated example.

```json
{"claim":"The right ankle is painful.","references":["The right wrist is painful.","The right ankle hurts.","Pain is absent in the right ankle."]}
```
