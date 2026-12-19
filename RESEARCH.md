# Graph retrieval and grading · 17 December 2026

Start with the offline demo. Case 6 works in both languages. Case 1 in English shows how a distractor with a matching symptom can outrank a negation. These are precomputed outputs from fabricated scenarios. All clinical inputs and model caches stay private. See DATA_USE.md.

## What ran

Multilingual E5 retrieves passages from the supplied references within each encounter and language. The graph connects sentences to sources and concepts, propagates relevance with personalized PageRank and weights agreement across sources. See GRAPH.md for construction details. The new step reranks the best five graph passages by 60% MiniLM support plus contradiction probability, 25% normalized graph score and 15% cosine similarity. Keep up to two different source indices. A contradiction can be strong evidence. Scores are ranking heuristics, not probabilities of clinical correctness. The grading model uses aggregate evidence features. The generative demonstration is separate and contributed no leaderboard scores.

On 12 handwritten scenarios in two languages with five choices and two relevant passages per query, dense search retrieved 14/48, graph 22/48 and reranked graph 22/48. They recovered both relevant passages for 1, 4 and 5 of the 24 queries respectively. Translations are dependent. The author assigned relevance. There are no verified real-passage relevance labels in this comparison.

## Local official scorer

Both five-fold partitions group by encounter across languages. Three inner folds build training predictions for the stack. Only the first baseline was submitted. All other evaluations reuse the same 105 encounters, so selection bias remains possible.

| Model | EN 2027 | ZH 2027 | EN 73 | ZH 73 |
|---|---:|---:|---:|---:|
| Baseline | .44658 | .50426 | .43799 | .49766 |
| Weighted graph | .4476 | .5074 | .4354 | .4958 |
| Pairwise panel control | .43809 | .50066 | .43606 | .49448 |
| Graph pairwise ranker | .43533 | .50568 | .43408 | .49712 |
| Graph + MiniLM reranking | .44663 | .50946 | .43637 | .49927 |

First-split paired 95% percentile intervals for reranking versus baseline over 500 encounter resamples were EN [−.00260, +.00281] and ZH [−.00360, +.01529]. These condition on fixed predictions. Neither passed SEARCH_PROTOCOL.md. Chinese relative advantage rose .01034, direct agreement rose .00603 and pairwise accuracy fell .00076. Reranking cost 283.8 CPU wall seconds for 15,210 distinct directed pairs after 6.1 seconds of cached setup. This covers 3,047 candidate sentences from 1,050 answers. The earlier 146-second run used a smaller shortlist.

## Reproduce

Follow README.md, CLAIMS.md and GRAPH.md for the pinned models, private templates, scorer, graph and nested predictions. Run in a fresh directory with Python 3.12. The first two commands only require the local encoder and NLI model plus dependencies. For custom search supply a private JSON object with a claim string and references array of separate source strings to evidence_search.py --input. The printed normalized passages are confidential.

```sh
python evidence_search.py
python demo_search.py --out private/demo.html
python search_batch.py
for seed in 2027 73
do
  python graph_rank.py --seed "$seed" --inner "runs/cache$seed"
  python claim_eval.py --seed "$seed" --inner "runs/cache$seed" --cache private/search.jsonl --out "runs/search$seed"
done
python compare.py private/ratings.jsonl runs/aug2027/bilingual runs/search2027 --scorer official_scorer.py --draws 500 --summary runs/search2027/paired.json --sensitivity-template private/system.jsonl
python decision.py --search runs/search2027/paired.json
python -m unittest discover
```

## Next controlled experiment

Use a private research host with an approved, fingerprinted 4-bit 7B–8B ChatML GGUF and CUDA-enabled llama-cpp-python. Check offload in nvidia-smi. Only the CPU dry run was tested. Use a trusted publisher digest for SHA256. Start with fabricated examples.

```sh
python gpu_pilot.py models/judge.gguf --sha256 "$SHA256" --gpu --out private/dry.jsonl
python gpu_pilot.py models/judge.gguf --sha256 "$SHA256" --gpu --input private/approved.json --limit 100 --out private/pilot.jsonl
```

The optional approved file is an array of claim and references objects. Balance languages and include negation, time, missing evidence and source disagreement. The pilot alternates method order, fixes the prompt and caps output at 52 tokens in a 2,048-token context. Log time, peak VRAM, invalid citations and unsupported verdicts. Blind reviewers to method and ask them to mark relevance and contradictions in the union of results. Then compare the same judge with dense and graph inputs on held-out encounters. Fit any calibration only in training folds. Promote each language separately only with a gain of at least .005, positive repeat and lower bound above zero. No GPU result or .80 score is assumed.
