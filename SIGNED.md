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
