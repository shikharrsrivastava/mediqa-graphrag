# Sentence evidence and generalization checks

## Outcome

Keep the previous whole-answer bilingual model in both languages. The new approach scored higher on Chinese in the first split but lost ground in the repeat. It scored lower on English both times. Neither met the frozen promotion criteria. No leaderboard run was spent.

| Language | Split seed | Previous | Sentence evidence | Change |
|---|---:|---:|---:|---:|
| English | 2027 | .44658 | .44619 | −.00039 |
| Chinese | 2027 | .50426 | .50868 | +.00442 |
| English | 73 | .43799 | .43542 | −.00257 |
| Chinese | 73 | .49766 | .49671 | −.00095 |

The primary Chinese score is the highest observed in this comparison. Selecting it after seeing that one split would reward noise. We used all 19,005 development rows with the official scorer. Sentence extraction covered 1,050 candidate records and evaluated 23,377 unique directed comparisons.

The primary paired 95% intervals for the score change were −.00342 to +.00258 for English and −.00562 to +.01433 for Chinese. Both include zero.

## Method

The only change to the bilingual candidate in JUDGES.md is the source of the six evidence features. Instead of comparing whole answers, the model splits text into sentences, embeds them with frozen multilingual E5 and selects a nearest neighbor by cosine similarity. For each sentence in a candidate, MiniLM checks whether its closest expert sentence supports or contradicts it. In the reverse direction the model asks whether the candidate covers each expert sentence. It summarizes average and worst support, average and worst contradiction and average and worst coverage.

This is an approximation. A sentence can contain multiple claims, a pronoun can depend on surrounding text, and two experts can disagree. The maximum length of a segment is 300 characters, with 256 tokens per NLI pair. Missing coverage is distinct from an explicit contradiction. None of these scores establishes clinical correctness.

We kept the existing training pipeline. The regression layers learn from predictions on three inner folds. Each outer fold holds out 21 entire encounters, including both languages, all axes, references, ratings and candidates. The sentence extractor receives the system template only. Retrieval stays within the references supplied for that candidate and excludes normalized exact candidate copies. Only frozen text representations and predictions can be cached across folds without a training label. The supervised caches must remain specific to the training fold. The held-out labels do not enter the new model fit. Tests check that adding held-out ratings cannot change its predictions.

## Overfitting controls

The [protocol](PROTOCOL.md) was committed as 9797cdc before scoring. It fixes one bilingual challenger, two partitions and a decision rule. Earlier experiments used the same development labels, so no score from this study is a fresh test estimate. The paired percentile intervals resample cases with fitted predictions fixed and do not measure uncertainty from searching over earlier models. Prospective validation needs a previously unseen labeled set or the official held-out evaluation. Do not tune on leaderboard feedback.

The normalized text audit found repeated candidates across 28 distinct pairs of English encounters and 26 Chinese pairs. No normalized nonempty reference repeated across encounters or matched another encounter's candidate. Both fold schedules held out each encounter exactly once. Repeated answers can be generic and do not establish shared patient identity. We made no attempt to identify people. The sensitivity check removes affected encounters from both models' evaluation while leaving their training unchanged. It is a diagnostic, not a new training split.

Excluding all 21 encounters with repeated normalized text left 84. On this primary subset the previous and new English scores were .446575 and .446602. Chinese scores were .512303 and .518557. The English difference effectively disappeared. The Chinese improvement on this subset does not resolve the negative result on the second split.

## Reproduce privately
For a clean project copy, follow README.md to set up the environment, approved inputs and E5. Run `python fetch_judges.py` and then `python replay_claims.py` in the activated environment. This full replay needs no GGUF model. It stops if previous run directories exist. The measured experiment used the individual commands with existing caches.

### Reuse previous runs

After following README.md, OPTIMIZATION.md and JUDGES.md, retain the panel, inner and bilingual runs for both seeds. For seed 73 repeat the bilingual assembly in JUDGES.md with runs/augment73. The comparison uses the short directory names runs/aug2027 and runs/aug73. Use symbolic links below only when those short names do not already exist. Use fresh destinations and private local storage.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover
python leakage.py
python claims.py
for seed in 2027 73
do
  if [ ! -e "runs/aug$seed" ]; then ln -s "augment$seed" "runs/aug$seed"; fi
  python claim_eval.py --seed "$seed" --inner "runs/cache$seed" --out "runs/claims$seed"
done
python compare.py private/ratings.jsonl runs/aug2027/bilingual runs/claims2027 --scorer official_scorer.py --draws 500 --summary runs/claims2027/paired.json --sensitivity-template private/system.jsonl
python decision.py runs/claims2027/paired.json
```

The script prints a decision for each language. It cannot upload a run, change predictions or replace the previous model. The archive omits patient data, trained caches, weights and submission files. [Compute options](COMPUTE.md) includes provider links and the small hardware benchmark.
