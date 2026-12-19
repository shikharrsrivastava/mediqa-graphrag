# CPU optimization results

The selected model improved the official development composite on both splits. The advantage is small and uncertain. Keep the earlier panel model for comparison. The two splits reuse the same 105 encounters and 19,005 rows. Neither measures performance on unseen test data.

| Method | Seed | English | Chinese |
|---|---:|---:|---:|
| Previous selected panel | 2027 | .44186 | .50078 |
| Optimized selection | 2027 | .44642 | .50382 |
| Previous selected panel | 73 | .43372 | .49112 |
| Optimized selection | 73 | .43599 | .49491 |
| Previous nested panel search | 2027 | .42124 | .48055 |
| Shared stack | 2027 | .42911 | .49215 |
| Shared stack | 73 | .43020 | .49162 |

All models keep languages, raters and candidates together for each encounter in five outer folds. The new second stage fits ridge regression on three inner folds of predictions from the outer training cases. It combines estimates from multiple axes and both languages. The shared stack averages this prediction with the original ensemble and uses shared threshold rules. Its weights are fitted without outer validation cases. These experiments were designed after exploring development results. The shared stack is a separate control, not a nested estimate of the tuned selection.

The selected version retains the previous English model and Chinese completeness model. Other Chinese dimensions use the stack. It reduces variation in case means by 50% for English and 25% for Chinese while preserving within-case comparisons, then writes binary fixed-point scores to keep tied groups stable in the official standard deviation calculation. These scores are for ranking, not calibrated probabilities. The retrieval stage is unchanged. See PANEL.md for assumptions about bilingual alignment.

| Primary split | Direct | Pair accuracy | Relative |
|---|---:|---:|---:|
| Previous English | .21227 | .69173 | .42157 |
| Selected English | .22595 | .69173 | .42157 |
| Previous Chinese | .29571 | .72038 | .48624 |
| Selected Chinese | .30918 | .70057 | .50171 |

For the selected change, 500 paired encounter bootstrap draws gave 95% percentile intervals of −.00005 to +.00915 for English and −.01084 to +.01773 for Chinese. Both include zero. These intervals condition on the fitted predictions and omit model selection uncertainty. Both splits informed development. No leaderboard run was used.

The next experiment should predict expert ties separately from candidate ordering. Train a symmetric classifier on held-out training predictions and select a consistent partition of each case's answers. Compare all three component scores with particular attention to the Chinese pair accuracy loss. Reserve any new labeled data for one locked evaluation.

## Reproduce on CPU

Follow README setup and private data inspection, including sh run.sh encoder. Use fresh paths. If panel outputs already exist for these seeds, skip panel.py. The inner cache takes around 223 MiB per seed here. All caches and outputs must remain private. Use a separate directory for each seed because filenames alone do not verify the split.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 2027 73
do
  python panel.py --seed "$seed" --out "runs/panel$seed"
  python inner_cache.py --seed "$seed" --out "runs/cache$seed"
  python stack.py --seed "$seed" --panel "runs/panel$seed" --inner "runs/cache$seed" --out "runs/opt$seed"
  for mode in selected shared
  do
    d="runs/opt$seed/$mode"
    python official_scorer.py private/ratings.jsonl "$d/prediction.jsonl" "$d/scores.json" > "$d/scorer.log"
  done
done
python panel_run.py runs/panel2027 runs/panel2027/selected --gold private/ratings.jsonl
python compare.py private/ratings.jsonl runs/panel2027/selected runs/opt2027/selected --scorer official_scorer.py --draws 500
python -m unittest discover
```

## When the test template is available

Inspect its field names, group sizes, language alignment and non-overlap first. The inference code expects uniform candidate counts per language and axis within each dataset. Synthetic tests exercise the five-to-six change. Actual test inputs were unavailable. Use development out-of-fold predictions for training the second stage and full-development fits for the new cases.

```sh
python panel.py --seed 2027 --test private/test-system.jsonl --out runs/testpanel
python stack.py --panel runs/panel2027 --test-panel runs/testpanel --test-template private/test-system.jsonl --out runs/testopt
```

Before submitting, review the current rules, check the prediction file against the template, and verify the code repository and registered team name. No submission is automatic.
