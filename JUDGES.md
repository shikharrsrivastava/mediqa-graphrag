# CPU judging experiments

All scores below use the organizer's unchanged scoring script on 105 development encounters. Each split keeps both languages, all answers and all raters for a case together. The splits share the same data. Previous model selection used these labels, so small differences should be treated as exploratory. The model comparisons here are local and use no leaderboard runs.

## Results

| Model | EN 2027 | ZH 2027 | EN 73 | ZH 73 |
|---|---:|---:|---:|---:|
| Previous selected | 0.44642 | 0.50382 | 0.43599 | 0.49491 |
| Tie strength 4 | 0.43922 | 0.49181 | 0.43191 | 0.47798 |
| Tie strength 8 | 0.39746 | 0.47876 | 0.38693 | 0.47056 |
| Half correction | 0.43842 | 0.50426 | 0.42966 | 0.49766 |
| Full correction | 0.42029 | 0.50289 | 0.42375 | 0.49794 |
| Fixed ordering | 0.44658 | 0.50319 | 0.43799 | 0.49399 |
| Bilingual candidate | 0.44658 | 0.50426 | 0.43799 | 0.49766 |

The bilingual candidate keeps English ranking fixed and applies the half correction for Chinese. In 500 paired encounter bootstrap draws, the primary 95% percentile intervals for the score change were −.00258 to +.00272 in English and −.00810 to +.00908 in Chinese. Both include zero. These intervals condition on the predictions and omit the uncertainty of fitting and selection. Keep the previous stack as the benchmark. The extra computation has yet to demonstrate a reliable benefit.

## What changed

**Learned ties.** A regularized logistic regression estimates whether the expert majority will call a pair a tie. Inputs describe the difference in the ensemble's predictions, its uncertainty and cross-axis differences. Five outer folds use three inner folds each to generate training predictions. A decoder evaluates every contiguous partition of the sorted candidates, rewarding agreement with both the old clustering and the classifier. This produces transitive ties. Strength 4 raised primary English pair accuracy from .69173 to .70326 and Chinese from .70057 to .74686. The losses in direct and relative scoring outweighed those gains. Strength 8 performed worse. The extreme strength 100 stress test collapsed some axes to a constant relative advantage and yielded invalid scores. It is excluded from the replay summary and should never be submitted.

**Reference support.** [Multilingual MiniLM](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli) treats each supplied expert answer as the premise and the entire candidate as the hypothesis. A separate ridge model for each language and axis learns from the mean, maximum and standard deviation of entailment and contradiction probabilities, after accounting for the existing ensemble. Its residual corrections are added before tie clustering at half or full strength. A third version adjusts entire tie groups together, bounding the shift to preserve ordering. No rubric, complexity, patient query, image or outside medical text is used.

The model ranked the supported statement above the conflicting one in all eight fabricated symptom checks. This is general-purpose inference, with no validation as a medical fact checker. Its input limit truncated 520 of 2,100 English and 44 of 2,625 Chinese pairs. A whole-answer comparison also confounds a missing detail with a contradiction. The probes are very small sanity checks.

**Local quantized judge.** [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) in Q4_K_M format ran on CPU via llama.cpp. We score the next-token probabilities of three labels and use the difference between support and contradiction. It ranked seven of eight synthetic contrasts correctly and missed the English fever negation. The development pilot randomly sampled 12 encounters with seed 2027. It paired two candidates for each language against one shared non-self reference. The target is the ordering of mean factual accuracy ratings, excluding equal means. This diagnostic differs from the competition's majority-vote pair score.

Qwen chose the higher mean in 4 of 8 unequal English pairs and 9 of 12 Chinese pairs. The selected stack chose correctly on 3 English and 4 Chinese pairs, abstaining with ties on 5 and 7 respectively. It made one outright error across both languages. Qwen made seven. The stack intentionally produces ties for the competition, while the pilot rewards a forced choice. The small sample and different objective prevent drawing a leaderboard conclusion. Keep Qwen experimental.

## Reproduction on the M2

Start with the setup, verified scorer, encoder and private files described in README.md. Run the panel and stack steps from OPTIMIZATION.md first. Keep each seed's caches separate. The full project uses Python 3.12. The optional judges add about 0.94 GB in model files combined. Use the internal SSD for active runs. Keep patient data, caches and predictions private. Model downloads use public files with SHA-256 verification. Inspect the respective model licenses before deployment.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python fetch_judges.py --qwen
python evidence.py models/nli private/nli.jsonl
for seed in 2027 73
do
  for method in ties augment
  do
    python judge_experiments.py "$method" --seed "$seed" --inner "runs/cache$seed" --out "runs/$method$seed"
  done
done
python -m unittest discover
```

To reproduce the optional Qwen diagnostic, install the pinned binding. A source build may require Apple's command-line tools. The binding is pinned because the judge reads the current token logits directly from the llama.cpp context.

```sh
python -m pip install llama-cpp-python==0.3.38
python quantized.py models/judge.gguf
python pilot.py models/judge.gguf --cases 12
python pilot_compare.py
```

Use fresh output paths. If a run stops midway, move the incomplete private file aside before restarting. The experimental caches contain answer-derived information. Never commit them. The code archive contains no competition records or model weights.

## Assemble the experimental bilingual candidate

Choose fixed ordering for English and half correction for Chinese. These choices were made after viewing both splits. The following commands reproduce the first split after running the experiments above.

```sh
d=runs/augment2027
mkdir "$d/bilingual"
python select_runs.py private/system.jsonl "$d/fixed/prediction.jsonl" "$d/half/prediction.jsonl" "$d/bilingual/prediction.jsonl"
python official_scorer.py private/ratings.jsonl "$d/bilingual/prediction.jsonl" "$d/bilingual/scores.json" > "$d/bilingual/scorer.log"
python compare.py private/ratings.jsonl runs/opt2027/selected "$d/bilingual" --scorer official_scorer.py --draws 500
python package_run.py valid private/system.jsonl "$d/bilingual/prediction.jsonl" "$d/bilingual/prediction.jsonl" private/validation-evidence.zip
```

For future test data, follow OPTIMIZATION.md to prepare runs/testpanel first. Then run the commands below after confirming the test schema. The test template was unavailable for this experiment. The code was checked on synthetic data with six candidates.

```sh
python evidence.py models/nli private/test-nli.jsonl --template private/test-system.jsonl
python augment.py --test private/test-system.jsonl --test-panel runs/testpanel --test-cache private/test-nli.jsonl --out runs/test-augment
python select_runs.py private/test-system.jsonl runs/test-augment/fixed/prediction.jsonl runs/test-augment/half/prediction.jsonl runs/test-augment/prediction.jsonl
```
