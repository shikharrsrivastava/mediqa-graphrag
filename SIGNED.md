# Signed evidence experiment
Freeze before evaluation. Split at contrastive boundaries. Match symptom assertions with site, time and subject checks. Retain opposing assertions as evidence, correct the direction of explicit matched denials, and propagate relevance on a graph that discounts incompatible contexts. Compare the same algorithm without propagation. Use one passage per source before selecting two. Reuse the six features and unchanged claim_eval grader, two five-fold partitions, inner stacking and official scorer. Compare against submitted scores and recent focused scores. Retain the .005 primary gain, positive repeat, and paired 95% lower bound above zero versus submission. Synthetic probes already informed design. No leaderboard tuning.

## Try it on the M2

Unzip the graph-v2 archive in Downloads. Keep the mac-m2 folder where it is so the script can reuse its Python environment and models.

```sh
cd ~/Downloads/mediqa-graphrag-graph-v2
bash mac-graph.sh
```

This runs multilingual E5 and MiniLM on Metal using only fabricated examples. Look for graph-report-compare.json. Open docs/Evidence-review.html locally to inspect the saved CPU experiment. The viewer contains fixed examples and no patient records. If the earlier setup is missing, run `bash mac-pilot.sh` inside the new folder first.

Optional experiment for macOS 15+ with more than 10 GiB free — `bash mac-graph.sh mlx`. This installs an isolated MLX environment and downloads a pinned Qwen3 4B 4-bit checkpoint. It runs the 80 fabricated comparisons locally and writes graph-report-mlx.json. This path still needs an Apple Silicon run. The launcher checks available memory and thermal state during inference. Stop with Control-C if needed. Keep the Air on a hard surface.

## How it works

1. For each encounter and language, collect separate expert references and exclude normalized copies of the candidate. Split sentences into clauses at semicolons and contrast markers.
2. Embed each clause with multilingual E5. Build a local in-memory graph of sources, passages and medical concepts. Retain links between opposing claims so they can be found together, but exclude those links from agreement counts. Remove direct similarity edges across recognized context mismatches.
3. Seed a personalized PageRank walk with semantic similarity, lexical overlap and rules for anatomy, side, subject, timing and polarity. Restart with probability 0.4 for 12 iterations. Compare each node's score with a uniform-seed walk to reduce the influence of generic passages.
4. Keep the best passage per source. MiniLM estimates support, neutrality and contradiction. If a rule identifies an opposing assertion and the model favors support, swap the support and contradiction probabilities. For mismatched context, retain a quarter of each and move the rest to neutral. These hand-written rules can miss paraphrases or misread negation.
5. Rank by retrieval score and non-neutral evidence. Keep up to two sources. Pool mean and weakest support, mean and strongest contradiction, and mean and minimum reference coverage. The existing grader uses those six features. The flat control disables this walk and consensus weighting while retaining the same rules, models and downstream panel, including any graph features already in that panel.

Run `python signed_query.py` with the models installed to see both sides of a fabricated ankle claim. Use `--input path.json` for a local object with claim and references. Keep input, traces and caches private. The trace highlights conflicts for review. It is not a medical recommendation.

## Retrieval diagnostics

Two target passages per query, one supporting and one opposing. Scores count target passages in the first two results. The 48 original queries informed development. The 16 later queries represent eight bilingual scenarios and are too few to establish generalization.

| Retriever | Original hits | Original queries with both | Later hits | Later queries with both |
|---|---:|---:|---:|---:|
| Earlier focused |62/96|18/48|25/32|9/16|
| Flat control |74/96|29/48|26/32|10/16|
| Signed graph |76/96|30/48|25/32|9/16|

On the 80 later query-passage pairs, MiniLM classified 28 correctly before context rules and 56 after. Local Qwen2.5 3B Instruct Q4_K_M scored 29 and 57. Always answering neutral scores 48. Raw Qwen detected all 16 denials but only one of 48 neutral examples. Its signed retrieval also scored 25/32. Neither Qwen model was used to score competition data in this experiment.

[Aggregate diagnostics](docs/diagnostic.json) · [Offline viewer](docs/Evidence-review.html)

## Reproduction

Follow CPU_RESULTS.md and CLAIMS.md for the protected files, panel and nested training caches. Set up the two inner paths to match the corresponding seeds. Use a clean output directory. The extraction uses only template fields. Keep caches separate for different model revisions.

```sh
python -m unittest discover
python signed_check.py --models models
python signed_batch.py
python signed_audit.py
for arm in signed flat; do
  python claim_eval.py --seed 2027 --inner runs/inner --cache private/$arm.jsonl --out runs/${arm}2027
  python claim_eval.py --seed 73 --inner runs/inner73 --cache private/$arm.jsonl --out runs/${arm}73
done
python compare.py private/ratings.jsonl runs/aug2027/bilingual runs/signed2027 --scorer official_scorer.py --draws 500 --summary runs/signed2027/paired.json --sensitivity-template private/system.jsonl
```

With the local GGUF and llama-cpp-python environment from the quantized experiments, run `python probe_qwen.py path/to/model.gguf --out private/q3scores.jsonl` followed by `python signed_check.py --judge private/q3scores.jsonl`. Rebuild the viewer with `python signed_demo.py --models models --qwen25 private/q3scores.jsonl --output docs/Evidence-review.html`.

## Development evidence audit

The two variants scored 14,489 distinct clause–reference pairs from 1,050 candidate answers. Adding graph propagation and consensus changed the first result for 135/1,653 English clauses and 114/1,481 Chinese clauses. The unordered pair changed for 178 and 160 clauses respectively. At least one pair changed in 151/525 English and 137/525 Chinese answers. Even when the selected passages agree, weights and coverage can differ.

Only 7 English and 0 Chinese clauses had a selected passage flagged as explicit opposition by the rule. A context mismatch remained in at least one selected passage for 56 English and 22 Chinese clauses. These are rule frequencies. True opposition prevalence and passage relevance require separate annotations. A useful next check is a blinded bilingual review of disagreement cases plus randomly chosen agreement cases, including treatment advice, conditional instructions and changes over time.

## Competition metric

Local official scorer, 19,005 development rows, grouping all rows for each encounter across languages and raters. Each partition uses five held-out folds with inner training for the panel. Both partitions reuse the same 105 encounters. Repeated design decisions on this set mean these figures are exploratory.

| Model | English primary | Chinese primary | English repeat | Chinese repeat |
|---|---:|---:|---:|---:|
| Submitted baseline |0.44658|0.50426|0.43799|0.49766|
| Earlier focused |0.44586|0.50613|0.43472|0.50036|
| Flat control |0.44715|0.50085|0.43476|0.50275|
| Signed graph |0.44693|0.50309|0.43517|0.49908|

Keep the submitted baseline. Against flat retrieval, the graph's advantage reverses between partitions in each language. Against the submission, Chinese primary pair accuracy fell from 0.69886 to 0.68914 while relative correlation rose from 0.50496 to 0.50813. English primary pair accuracy stayed at 0.69173. Neither language reached the planned 0.005 composite gain.

Across 500 paired resamples of encounters with predictions held fixed, the primary 95% percentile intervals for change versus submission were [−0.00235, +0.00312] in English and [−0.00990, +0.00837] in Chinese. Neither excludes zero. Removing encounters with shared normalized text left 84 cases. Scores moved from 0.44658 to 0.44749 in English and 0.51230 to 0.51111 in Chinese on that subset.
