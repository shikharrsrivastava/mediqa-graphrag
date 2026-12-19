# Reference retrieval and graph experiment

Local development scores from the pinned official evaluator, 105 encounters and 19,005 rows. Every fold holds out 21 complete bilingual cases. All text features use the candidate and permitted references. No closed model, external medical corpus, image or source-identity input was used. Each reference document gets equal initial weight, regardless of its sentence count.

| Method | EN seed 2027 | ZH seed 2027 | EN seed 73 | ZH seed 73 |
|---|---:|---:|---:|---:|
| Previous calibrated character model | .37312 | .46005 | .37130 | .45656 |
| New lexical control | .37380 | .47293 | — | — |
| Sentence retrieval on all axes | .41820 | .47910 | — | — |
| Graph features on all axes | .41013 | .47623 | — | — |
| Per-axis blend without graph features | .42560 | .48608 | .40715 | .47849 |
| **Selected per-axis blend** | **.42789** | **.49205** | **.41386** | **.48052** |

The graph on its own reduced scores compared with flat sentence retrieval. In the selected mix, adding graph features helped by .00229 EN and .00597 ZH on seed 2027. Effects this small warrant independent verification. Most of the improvement came from other changes.

| Seed 2027 | Direct | Pairwise | Relative |
|---|---:|---:|---:|
| English | .20480 | .67368 | .40518 |
| Chinese | .28540 | .72210 | .46867 |

Compared with the previous model, English improved most on relative ranking. Chinese gained in pairwise accuracy but direct agreement fell from .29798 to .28540. On 500 paired case bootstrap draws, the conditional 95% intervals for improvement in composite were [.0300, .0789] EN and [.0144, .0495] ZH. These intervals do not include model selection uncertainty. We screened five mixtures and six score gaps per axis on seed 2027. Both seeds use the same cases. Treat these as exploratory development estimates, not unseen-test performance.

## Method

Kernel ridge combines character TF-IDF, lexical overlap, mean multilingual E5 embeddings and candidate-to-reference differences. The retrieval variant takes nearest sentence matches in both directions. The graph variant connects reference sentences from distinct reference texts when cosine similarity exceeds 0.8, weights edges by squared excess above 0.8 and propagates support for 15 iterations with restart probability 0.3. These are sentence proxies for claims. There is no generation or clinical entailment model. Each kernel averages predictions from regularization strengths 1 and 5. See blend.py for the exact decision per axis and score gap. The mixed axes average lexical and graph predictions. Identical scores implement ties.

## Reproduce

Follow README setup and private input placement first. Use fresh directories, allow space for prediction files and keep all runs private.

```sh
sh run.sh encoder
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python retrieval.py --out runs/retrieval
python blend.py runs/retrieval runs/retrieval/selected --gold private/ratings.jsonl
python blend.py runs/retrieval runs/retrieval/no_graph --control no_graph --gold private/ratings.jsonl
python retrieval.py --seed 73 --out runs/retrieval73
python blend.py runs/retrieval73 runs/retrieval73/selected --gold private/ratings.jsonl
python package_run.py valid private/system.jsonl runs/retrieval/selected/prediction.jsonl runs/retrieval/selected/prediction.jsonl private/validation-retrieval.zip
```

Use --control lex, retrieve or graph for the other controls. For a future test refit add --test private/test-system.jsonl to retrieval.py and use a fresh folder. Pass --template private/test-system.jsonl to blend.py and omit --gold. Use the test phase and template in package_run.py. Confirm the current competition terms and remaining run allowance before submitting.
