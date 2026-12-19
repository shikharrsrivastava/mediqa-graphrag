# Bilingual panel model · 16 December 2026

The compact model learns two tasks. The first predicts the average expert rating. The second estimates how far above or below its peers each answer sits. Every expert is standardized separately inside an encounter before averaging their relative scores. The ensemble uses lexical and semantic kernel ridge regressors and Extra Trees. Some predictors add the corresponding alternate-language answer features, joined by encounter and candidate author where available. This assumes those keys refer to corresponding answers. No learned author or rater identity feature is used.

The new model retains nearest reference sentence matches and includes graph-weighted features in the nonlinear and tree predictors. Its semantic representation uses frozen multilingual E5. It retrieves within a candidate's supplied reference set and does not use outside medical data, images or a generation service. Grade calibration is separate for each dimension. See panel_run.py for the exact recipe.

## What the official scorer measured

The development set has 105 encounters. Each outer fold holds out 21 encounters, with all references, languages, answers and judgments for a case kept together. The full 19,005 predictions are pooled before scoring. Three checks answer different questions.

| Run | English | Chinese |
|---|---:|---:|
| Previous retrieval ensemble, seed 2027 | .42789 | .49205 |
| Selected panel model, seed 2027 | .44186 | .50078 |
| Previous retrieval ensemble, seed 73 | .41386 | .48052 |
| Same panel recipe, seed 73 | .43372 | .49112 |
| Shared ensemble, seed 2027 | .43125 | .48097 |
| Shared ensemble, seed 73 | .42769 | .47946 |
| **Nested validation, seed 2027** | **.42124** | **.48055** |

In nested validation each outer fold used three inner folds of the remaining 84 cases to select its own model and tie gaps. The result is the most conservative estimate of this tuning procedure. Earlier design choices were still informed by this dataset. The previous retrieval model was tuned on the full development set, so a direct comparison against nested results would be unfair.

The selected model improved by .01397 EN and .00872 ZH on the primary split. A 500-draw paired encounter bootstrap on these fixed predictions gives 95% intervals of [-.01064, .04217] and [-.00335, .02131]. Both include zero. Seed 73 reuses the same labels and cases. Neither result establishes a reliable advantage on new cases. The primary recipe was selected using the same development predictions from 15 options and seven tie gaps per metric.

| Primary split | Direct | Pair accuracy | Relative |
|---|---:|---:|---:|
| English | .21227 | .69173 | .42157 |
| Chinese | .29571 | .72038 | .48624 |

## Why 0.9 is out of reach on this panel

In the public ranking calculation each candidate gets one scalar per axis, compared against every individual rater. For Pearson, the maximum correlation with any candidate-level vector is bounded by the standard deviation of candidate means divided by the overall rating standard deviation. This follows from orthogonal projection onto vectors constant within each candidate. For Spearman, apply the same bound to the midranks of human ratings.

Kendall tau-b is the cosine of the vectors of pairwise comparison signs. Within a candidate all predicted signs are zero. For each pair of candidates, the predicted sign is identical across rater combinations. Replace human signs within those blocks with their mean, zeroing within-candidate signs, and divide the projected norm by the original norm to bound that cosine. The implementation assumes equal panel sizes per axis as verified for the development file. These relaxations need not be attainable simultaneously.

Averaging the three bounds by axis gives direct-score upper bounds .59234 EN and .61833 ZH. Even assigning perfect scores to the other two components gives composite upper bounds .86411 EN and .87278 ZH. A composite of .8 would require pair and relative components averaging at least .90383 EN and .89084 ZH even at those direct ceilings. These statements only concern this development set with the pinned scorer. No hidden test ceiling was measured.

## Reproduce privately

Follow README setup, local data inspection and encoder setup first. Use fresh output folders. These commands require no GPU. The public scorer is downloaded separately. Results and caches contain restricted information.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python agreement.py
for seed in 2027 73
do
    python panel.py --seed "$seed" --out "runs/panel$seed"
    python panel_run.py "runs/panel$seed" "runs/panel$seed/selected" --gold private/ratings.jsonl
    python panel_run.py "runs/panel$seed" "runs/panel$seed/shared" --shared --gold private/ratings.jsonl
done
python nested.py runs/panel2027
python package_run.py valid private/system.jsonl runs/panel2027/selected/prediction.jsonl runs/panel2027/selected/prediction.jsonl private/validation-panel.zip
```

Use scoring.py for the exploratory original grid screen. It assumes a complete rectangular development panel. Use compare.py with the previous selected output folder and the new selected folder for paired uncertainty. Always pass the correct seed-2027 outputs to nested.py. For the test phase, run panel.py with --test private/test-system.jsonl and a fresh output path. Use panel_run.py with --template private/test-system.jsonl and omit --gold. Check the template, paired language alignment and eligibility before using package_run.py in test mode. Keep the private ZIP off GitHub.
