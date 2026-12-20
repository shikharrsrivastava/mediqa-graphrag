# MEDIQA-MULTIREFEVAL 2027 · bilingual judge

[Phase 1 · CPU audit, strict split and single-GPU cross-encoder](PHASE1.md)

[Retrieval ablations and 5,000-draw paired evaluation](RESULTS_TRANSFER.md) · [Experiment log](docs/transfer-scores.csv) · [Reproduction](EVIDENCE_AUDIT.md)

**Clinical experiment** · [Clinical V3 replay and results](CLINICAL_RESULTS.md) · [Two-page architecture brief](docs/Clinical-v3-results.pdf)

The repaired graph scored 0.44157 in English and 0.50314 in Chinese on the primary development split. The submitted baseline remains the reference.

[Clinical GraphRAG · Mac instructions and development scores](CLINICAL.md)

[Graph v2 results and instructions](SIGNED.md) · [Offline evidence viewer](docs/Evidence-review.html)

[Apple Silicon pilot](START-HERE.txt) · [Source-balanced alignment results](ALIGNMENT.md)


**Shikhar Srivastava** · [Two-page pipeline summary](docs/GraphRAG-summary.pdf) · [Downloadable offline demo](docs/CPU-GraphRAG.html)

Download the HTML file and open it locally to compare six retrieval methods on fabricated English and Chinese examples. The repository excludes competition records, model weights, and predictions.

[CPU retrieval results and reproduction](CPU_RESULTS.md) · [Earlier GraphRAG experiments and GPU pilot](RESEARCH.md)

**Development experiments** · [GraphRAG pilot](GRAPH.md) · [Sentence evidence and overfitting checks](CLAIMS.md) · [Hardware and free services](COMPUTE.md) · [Tie and entailment experiments](JUDGES.md) · [Optimized judge](OPTIMIZATION.md) · [Panel model and nested validation](PANEL.md) · [Previous retrieval model](RETRIEVAL.md)

Train bilingual answer judges for [competition 18491](https://www.codabench.org/competitions/18491/). The panel model combines kernel ridge and tree regressors. The neural baseline shares features across English and Chinese. It has no dependency on any GraphRAG repository. The goal is to predict expert assessments. This is research software for offline evaluation, unsuitable for patient care.

**Development status** · Evaluated on the actual 19,005 validation rows using the public scorer, which matches the supplied starting kit byte for byte. See [results](VALIDATION.md) and [data use](DATA_USE.md). No competition data or private outputs are included. Use the development files only on an authorized noncommercial research machine.

## On your Mac

Use native Apple Silicon Python 3.12. Run the following inside the unzipped folder. The scorer and packages need internet for setup. Model training is CPU-only and works offline.

```sh
sh run.sh setup
sh run.sh smoke
```

The second command generates fabricated shape descriptions, runs the test suite, trains five case folds, calls the public evaluator for three methods, compares scores with a paired bootstrap and refits on all fabricated training data to write 675 held-out rows. To rerun, specify a fresh output path, for example `sh run.sh smoke runs/smoke2`. The test command does not use your private files.

## First real milestone

1. Keep your downloaded originals untouched. Put copies of the approved development **system template** and **expert ratings** in the private folder as `private/system.jsonl` and `private/ratings.jsonl`. The local names are conventions only. If a file is not JSONL, inspect its format before doing this.
2. Run `sh run.sh inspect`. It uses only the Python standard library. It prints field type counts, key mismatches, duplicates, missing references and aggregate language and axis counts. It omits raw values and unknown field names. Keep every data file, prediction, model artifact, manifest and embedding cache private. Review data-use rules before sharing even aggregate results.
3. Expect matching six-field keys, no invalid rows and at least one usable non-self reference per candidate. The public README describes 5,880 English and 13,125 Chinese development rows. Investigate differences. Do not fill missing inputs using gold-only fields.
4. Check whether translations or repeated patient records have different encounter IDs. Use a private JSON object mapping **every encounter ID as a string** to a case-family string if so. Pass `--families private/families.json` to every experiment and comparison. Otherwise the code groups by exact encounter ID. Shared families stay in one fold. For prediction, include the test IDs in this map too.
5. After confirming development labels may be used for training, run the first experiment and inspect the summaries.

```sh
sh run.sh train runs/lexical
cat runs/lexical/summary.json
.venv/bin/python compare.py private/ratings.jsonl runs/lexical/joint runs/lexical/ties --scorer official_scorer.py --draws 2000
```

The confirmed fields match the [public scorer and notebook](https://github.com/wyim/MEDIQA-MULTIREFEVAL-2027/tree/9727953c5c0a2c85e5aa9aef5cf487b09a794b79). The six keys are encounter_id, lang, candidate, candidate_author_id, metric, rater_id. The template supplies string reference texts, and ratings supply numeric value in {0, 0.5, 1}. Check that each author has one answer per case and axis. The model pools all distinct permitted references attached to the candidate and removes normalized exact copies. It ignores rubric and complexity fields. Rater and author identities are used for grouping only.

If the organizers disallow supervised fitting, skip training. Use a fixed overlap control via `.venv/bin/python inference.py private/system.jsonl private/fixed.jsonl` or a permitted frozen judge. No command submits results.

## What the models do

|Output folder|Method|
|---|---|
|ridge|Separate regularized linear control per language and metric, fitted to mean human ratings.|
|joint|New shared 24-unit neural network with axis-specific rating distributions. It outputs the expected rating, pooling predictions across raters.|
|ties|Same trained network with an ordered partition of scores. Dynamic programming maximizes expected pair agreement gain subject to a penalty for changing scores. Each group receives its exact arithmetic mean.|

**Training** uses a soft rating histogram, cross-entropy on common-rater pair votes, and squared error on standardized within-case advantages. A tied largest vote count becomes equality. Each rater's advantages are standardized before averaging. The default surrogate loss weights are 1, 0.35 and 0.15. These are tunable engineering choices. Official evaluation uses equal component weights. A higher rating on disagree represents more disagreement in the provisional prompt. The three-bin neural head uses the same numeric scale for every axis, including binary disagreement.

**Selection** uses the organizer's pooled held-out scores per language. Review the full per-axis `scores.json` and reject constant axes. A run records seeds, folds, versions, code hashes, input hashes and prediction hashes. Select methods separately for EN and ZH. The bootstrap conditions on trained predictions and cannot remove tuning bias. Use a small predetermined comparison set, check a second split seed and reserve untouched cases or use nested validation for larger searches.

## Development runs and packaging

The released template contains 41 rows with empty candidate strings. Preserve them exactly. The code represents missing lexical content by zeros. Each training fold has 84 encounters and each evaluation fold 21. Both languages and all candidate answers stay together. Run the following after setup and file inspection. Use fresh run directories.

```sh
sh run.sh train runs/base
.venv/bin/python calibrate.py runs/base/ridge/prediction.jsonl runs/base/pool --gold private/ratings.jsonl
.venv/bin/python text_model.py --out runs/char
.venv/bin/python text_model.py --out runs/char73 --seed 73
```

The character model learns a vocabulary from training answers only and combines candidate and reference character TF-IDF vectors with overlap features. The calibration step pools scores within a 0.095 range. This is a development choice. The character model assumes the confirmed shared encounter IDs. Use an explicit family split for any future data with different IDs for linked cases.

Use package_run.py with phase valid or test, the matching system template, one complete prediction file per language and a new ZIP filename. It writes only prediction.jsonl at archive root, verifies row counts, scores and keys, and checks the archive by reading it back. Keep this ZIP private. Test prediction requires a separate refit. For the character model add --test private/test-system.jsonl and choose a fresh --out. No unseen test inputs were supplied.

## Next experiments in priority order

```sh
sh run.sh encoder
sh run.sh train runs/e5 --encoder models/e5
sh run.sh train runs/e5-cues --encoder models/e5 --conflicts
sh run.sh train runs/point --pair-weight 0 --relative-weight 0
sh run.sh train runs/lexical-repeat --seed 73
```

- Encoder setup downloads about 488 MB from Hugging Face. If unavailable, `sh run.sh encoder --mirror` fetches the identical pinned files from ModelScope. All five hashes are verified. The [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) features compare candidate sentences to each reference in both directions. Long sentences are split into 300-character segments. Any remaining segment over 512 tokens fails explicitly. This is a similarity measure. In our eight handwritten examples, it often preferred similar wording with a changed fact.
- `--conflicts` adds optional warning features for presence, trajectory and side. They are narrow rules with limited scope handling and cannot verify medical truth. The eight examples guided their development. Evaluate on held-out data and review false positives. These features never override a grade directly.
- For the point-only ablation compare **joint** outputs. The tie head has no training signal when pair weight is zero. The point-only run's ties file should be ignored.
- If allowed, use a local Ollama model after verifying its prompts with the actual rubric. Run `.venv/bin/python judge.py private/system.jsonl private/judge.jsonl --limit 10` and then repeat without the limit. The default is qwen3:8b on loopback port 11434. Use an installed local model, record its digest, and change the cache file whenever weights or prompts change. Add `--judge private/judge.jsonl` to train. This optional adapter was tested with a mock server response only. It receives candidate and reference text, with no images. Do not include labeled demonstration examples from held-out cases.
- If a GPU is available, first measure a frozen judge on ten cases per language. Compare cases where semantic overlap agrees with expert ratings against cases involving contradictions and omissions. A 24 GB GPU is a reasonable pilot target. The compact model needs no GPU.

## Prediction rehearsal

Choose the recipe on development data, freeze it, and use the same options for the final refit. For example, to train the default model and validate a bilingual prediction file locally, run

```sh
sh run.sh train runs/refit --test private/test-system.jsonl
.venv/bin/python select_runs.py private/test-system.jsonl runs/refit/ties/prediction.jsonl runs/refit/joint/prediction.jsonl private/selected.jsonl
```

The example picks English ties and Chinese joint solely to illustrate the command. Replace both input paths with your actual selections. If using judge features, supply matching `--judge` and `--test-judge` caches. The refit saves PyTorch parameters and standardization statistics in joint.pt. The writer requires complete template keys and restores the exact original order. Use the live Codabench naming and archive requirements. Keep raw files and checkpoints out of any public release.

## Sources and limits

[Task and schedule](https://sites.google.com/view/mediqa2027/mediqa-eval) · [Public evaluator](https://github.com/wyim/MEDIQA-MULTIREFEVAL-2027/blob/9727953c5c0a2c85e5aa9aef5cf487b09a794b79/code/mediqa_multirefeval_script.py). The scorer is downloaded separately and verified by SHA-256. Review any newer organizer version before changing the digest, then rerun the parity checks. See VALIDATION.md for measured results and outstanding work.

### Exploratory calibration on high-tie metrics

The ratings showed a large number of expert ties in disagreement and Chinese relevance. To test a wider threshold on only these metrics, run the following after the character model. This is a second pass over already pooled scores, which must also be reproduced on a future test run.

```sh
.venv/bin/python calibrate.py runs/char/prediction.jsonl runs/char/adjust --high-tie-gap .20 --gold private/ratings.jsonl
.venv/bin/python package_run.py valid private/system.jsonl runs/char/adjust/prediction.jsonl runs/char/adjust/prediction.jsonl private/validation.zip
```

For a second split replace runs/char with runs/char73. Never use --gold with a test file. For the unreleased test phase, freeze the recipe, use text_model.py with --test to refit on development, recalibrate the new predictions without --gold and package with phase test and the test template. Verify that both the code and README identify the registered team before sharing with the organizers.
