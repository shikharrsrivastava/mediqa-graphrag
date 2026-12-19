# Expert evidence graphs for MEDIQA-MULTIREFEVAL 2027

## Decision

Keep the submitted baseline in both languages. The weighted graph gained .00102 EN and .00318 ZH on the first split. Its paired 95% intervals were [−.00157, +.00390] and [−.00523, +.01170]. Both crossed zero. The repeat split lost .00259 EN and .00182 ZH. Neither language passed the frozen .005 minimum gain, positive lower bound and repeat improvement rule.

| Method | EN 2027 | ZH 2027 | EN 73 | ZH 73 |
|---|---:|---:|---:|---:|
| Submitted baseline | .44658 | .50426 | .43799 | .49766 |
| Dense | .44673 | .50513 | .43555 | .49815 |
| Graph | .44710 | .50605 | .43566 | .49561 |
| Weighted graph | .44760 | .50744 | .43540 | .49584 |

The previous submitted run and this study use the same 105 bilingual development cases and official scorer. These are pooled out-of-fold composites. Only the whole-answer baseline has a Codabench score. [The frozen protocol](GRAPH_PROTOCOL.md) was committed as bd979a3 before scoring. Both partitions reuse the same cases. Confidence intervals are conditional on these predictions and cannot correct the effects of prior development work.

## What the prototype actually does

1. For each encounter and language, construct a reference-only graph. A source node points to each unique sentence it authored. Each sentence can mention concepts in a small bilingual dictionary covering symptoms, conditions and care terms. Separate edges represent similar assertions and possible symptom conflicts. Rater IDs provide provenance only. The graph builder never reads expert grades or rubrics.
2. Use multilingual E5 cosine similarity to seed retrieval. A graph query also considers overlap between detected concepts. Run 12 personalized PageRank updates with 40% restart probability. Traversal uses both directions of each edge. A possible conflict links related evidence but does not increase agreement weight.
3. Estimate support by counting distinct sources with similar sentences, including the original source. Link sentences across sources when cosine is at least .91 or when it is at least .84 and they share a concept. A detected polarity conflict vetoes that link. This is a similarity heuristic, not expert voting or a verified medical ontology. Coarse polarity rules can miss contradictions or misread conditional statements.
4. Retrieve up to two sentences from different experts per candidate sentence. Compare dense retrieval, graph traversal without a support multiplier, and graph traversal with a multiplier of one plus the supporting source fraction. Weighting affects ranking, evidence pooling and coverage. The unweighted graph also uses the concept-aware query seed, so its comparison to dense retrieval includes that change.
5. For the scored CPU system, MiniLM classifies support and contradiction in each selected pair. Coverage uses the best candidate cosine per reference sentence. Reuse the existing ridge residual correction, learned only from outer training cases with three-fold inner predictions. No free-text generations enter any competition scores.
6. The separate GraphRAG demonstration feeds the retrieved statements with source numbers to local Qwen2.5 Instruct. It generates a verdict and a cited reason. In a fabricated English example the candidate asserted fever while both retrieved sources denied it. The 0.5B model incorrectly said supported. The 3B model said contradicted. Both identified the supported Chinese swelling example. The smaller model hit the response limit during explanations. Two examples are a pipeline check only. No generated statements should be used for care.

## Sensitivity to graph construction and missing references

| Measurement | English | Chinese |
|---|---:|---:|
| Graphs | 105 | 105 |
| Expert sentence nodes | 2,493 | 1,583 |
| Nodes with dictionary concepts | 1,662 | 1,273 |
| Cross-source similarity edges | 3,050 | 5,402 |
| Possible conflict edges | 15 | 13 |
| Candidate sentence queries | 1,589 | 1,458 |
| Weighted retrieval changed evidence set vs dense | 987 | 1,028 |
| Weighting alone changed evidence set vs graph | 242 | 56 |

In Chinese, 1,512 of 1,583 reference sentence nodes have a similarity link. The high connectivity could reflect generic wording or embedding bias. Avoid interpreting a dense neighborhood as clinical agreement. Candidate and reference text is segmented into sentences with a 300-character cap. Nearest evidence is not necessarily sufficient for a multi-claim sentence.

Remove one expert, rebuild the graph and repeat for every expert. When the original first source remains available, the top passage stays the same at the following rates. These are text matches, not accuracy or downstream score changes.

| Retrieval | EN, 4,767 comparisons | ZH, 5,832 comparisons |
|---|---:|---:|
| Dense | 100% | 100% |
| Graph | 94.0% | 93.1% |
| Weighted graph | 90.6% | 92.6% |

The flat ranking does not depend on other sources once the best one survives. Graph retrieval does. Use those unstable cases for a future blinded evidence audit. The current scores alone do not establish whether the retrieved passages were better.

## Compute and next experiment

The shared Linux CPU spent 1.49 s reading cached multilingual vectors, 1.41 s constructing graphs and retrieving across all three variants, 5.20 s loading the model and 146.08 s scoring 8,669 distinct sentence pairs. These timings exclude the panel refit and scoring script. Other tasks shared the two vCPUs. No GPU or Mac timing is claimed.

For the next pilot, freeze one judge and one prompt. Compare dense versus graph contexts with identical passage counts, token limits and model weights. Measure retrieval quality separately from generation errors. Start with synthetic checks, then time 100 examples only if the environment is approved for the competition data. Record memory, throughput and contradictory citations. The proposed four hours is a cap for the pilot, not an estimate for full training. Keep the 3B Qwen research-license restriction in mind. See COMPUTE.md for model links.

## Reproduction

Use the clean setup and private inputs in README.md. Run replay_claims.py per CLAIMS.md to create the base, inner and bilingual runs if needed. For existing caches, substitute the appropriate inner directory. Each seed must match all its cached predictions. Use fresh outputs.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover
python graph_extract.py
python graph_robustness.py
for seed in 2027 73
do
  python graph_eval.py --seed "$seed" --inner "runs/cache$seed"
done
python compare.py private/ratings.jsonl runs/aug2027/bilingual runs/graph2027/consensus --scorer official_scorer.py --draws 500 --summary runs/graph2027/paired.json --sensitivity-template private/system.jsonl
python decision.py --graph runs/graph2027/paired.json
```

For the fabricated generation demo, follow JUDGES.md and COMPUTE.md for the optional llama.cpp binding and weights. Run `python graph_generate.py models/judge.gguf` and `python graph_generate.py models/qwen3b.gguf`. Model outputs can vary by backend. No remote inference is required. Keep private runs, embeddings, traces and caches out of Git. The archive includes code and aggregate results only.
