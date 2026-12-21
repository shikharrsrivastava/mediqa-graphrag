# Phase 1 · One bilingual cross-encoder

**Decision** — Start with text. An image might help resolve conflicting descriptions, but a substantial fraction of the largest errors have clues in the supplied answers. Closing half the gap to .60 would require gains of .08537 EN and .05597 ZH on the locked split. We have no evidence yet that this model can do that.

## Run it

Use the repository root on the `experiments/phase1-preflight` branch. Use a private machine approved for the competition data. Keep the original valid starter ZIP at `private/startingkit.zip` or pass `--kit "/path/to/your.zip"` to either command. The runner reads only the three pinned files from the archive. It checks their SHA-256 digests before use.

Install once per machine with Python 3.12 in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Two-batch smoke test

```bash
python -m phase1.run --dry-run --device cpu
```

The first run downloads the public XLM-R tokenizer and config. No model weights or patient data are sent to a grading API. The smoke test uses a randomly initialized one-layer XLM-R, with one training group and a single inference batch covering two unrelated held encounters. It validates the data, group lock, label range, gradients, optimizer update, prediction coverage and both official score keys. It exercises tie decoding, then passes continuous scores to the official scorer since a random head can collapse into all ties. Treat scores under `private/phase1/smoke/` as integration checks only. CPU is the tested path. On Apple Silicon, `--device mps` is optional.

The CPU check passed using the pinned tokenizer and actual development kit. It processed a 25 × 195 training tensor with five targets and a 362 × 512 held tensor with 78 grades. The official scorer accepted all 362 rows. The run took 38.3 seconds after imports on this host with cached tokenizer files. A separate unit test reloads a tiny local checkpoint through AutoModel and checks backpropagation. The full checkpoint and CUDA path have not run yet.

### Single GPU run

```bash
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python -m phase1.run --device cuda --out private/phase1/cv-2027
```

Use a fresh output folder. Plan for one 24 GB NVIDIA GPU with a CUDA-enabled PyTorch install. This is a planning estimate. The runner uses BF16 when available, otherwise FP32, and reports peak allocated VRAM. The first launch downloads the pinned pretrained checkpoint. Each fold emits private predictions, then releases its model. Only after all five folds finish does the scorer evaluate all 19,005 rows together. Read `scores.json` and compare the two `ALL-{en,zh}-ALL-3scoring-mean` entries to .42926544 and .48806637. The run prints both deltas. For a staged run, see [the preflight report](PREFLIGHT.md). Use `--pilot` once, then `--resume` with the same output directory. A completed fold stores raw numeric predictions. An interrupted fold restarts. Final outputs go under a fresh `complete-*` directory. The decoder rounds merged grades once to a binary grid of 2⁻³⁰. This is validation code and does not submit or train a final test model.

## Frozen design

1. **Split.** Reuse the existing strict five folds, seed 2027. Join encounters transitively by identical normalized candidate or reference text in the same language. Keep both languages, all answers, dimensions and experts together. The runner verifies a fixed digest of all 105 encounter, group and fold assignments. Held group counts are 19, 18, 18, 18, 18. Held encounter counts are 25, 25, 18, 18, 19. Any mismatch stops the run.
2. **Inputs.** A single shared [XLM-R-base checkpoint](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) jointly attends to the pair `<s> metric | candidate </s></s> reference </s>`. Use one pair per expert. No IDs, labels, rubric, complexity, historical evidence or image features enter the network. Use longest-first truncation at 512 tokens. The current tokenizer profile shows 428 of 5,880 English pairs and zero of 13,125 Chinese pairs exceed this budget.
3. **One score.** Mean-pool unpadded hidden states, apply a single linear head and sigmoid, then average across the four EN or five ZH references. One value per candidate and dimension matches the rater-unknown objective. The training target is the mean of the expert votes, including the original direction of disagreement. There are 4,095 target grades across 945 encounter-language-dimension groups.
4. **Loss.** For each complete group let e be prediction minus target. Optimize mean squared e plus 0.25 times the mean squared difference between e values over unordered candidate pairs. This is MSE with extra weight on within-case differences. It rewards the correct direction and size of score differences, including ties. Pairwise vote accuracy is assessed separately. A fixed decoding rule merges adjacent scores when the full cluster span is at most half the smallest possible panel-mean change (.0625 EN, .05 ZH). Assign the cluster mean to each member. No fitted threshold or calibration stage.
5. **Training.** Fresh pretrained weights per fold, two epochs, AdamW at 2e-5, weight decay .01, 10% warmup with linear decay, gradient clipping at 1, activation checkpointing and four complete groups per optimizer step via accumulation. One group contains 12, 20 or 25 pairs. No early stopping, ensembling or per-axis model selection. Swapping a compatible 512-token encoder requires a new `--model` and `--revision`. Keep this first run unchanged.
6. **Decision.** Preserve the existing grader. Evaluate each language separately, including the three score components and tie behavior. If a gain reaches .005, repeat the unchanged recipe on an independently specified second partition and run a paired 5,000-draw text-group bootstrap before considering promotion. The runner deliberately locks the first partition. Any repeat requires its own manifest.

## CPU audit

Strict seed 2027, computed from saved predictions. MAE is against the panel mean. Direct and relative are correlations averaged over Pearson, Spearman and Kendall. Pair is majority-vote accuracy. MAE does not enter the official score. The baseline compresses the score range, so large absolute errors alone do not imply a wrong ranking.

| Language | Dimension | MAE ↓ | Direct ↑ | Pair ↑ | Relative ↑ |
|---|---|---:|---:|---:|---:|
| EN | Disagreement | .285 | .173 | .729 | .321 |
| EN | Completeness | .171 | .253 | .575 | .464 |
| EN | Factual accuracy | .228 | .217 | .610 | .417 |
| EN | Overall | .186 | .213 | .644 | .404 |
| ZH | Disagreement | .276 | .232 | .667 | .396 |
| ZH | Completeness | .149 | .385 | .643 | .625 |
| ZH | Factual accuracy | .223 | .294 | .665 | .475 |
| ZH | Overall | .173 | .363 | .651 | .558 |
| ZH | Relevance | .264 | .214 | .809 | .345 |

**Where errors occur.** On decisive English disagreement pairs the model picks the right direction 25.0% of the time, reverses 2.6% and predicts a tie on the remaining 72.4%. For Chinese relevance 91.3% of expert pair decisions are ties. Its high .809 pair score hides a .214 direct correlation. Chinese completeness is comparatively strong. English completeness has the weakest pair accuracy.

**What a photo might change.** A qualitative review used the three largest absolute panel residuals per language and dimension, chosen round-robin with no repeated text group. There were 27 cases. Each was classified by whether the supplied references gave a clear grading cue, visual descriptions conflicted enough to warrant an image, or the target remained unclear without the question or additional context. This is one exploratory review of extreme errors, without an independent clinical adjudicator or images.

| Evidence in reviewed cases | EN | ZH | Total |
|---|---:|---:|---:|
| Text gives a clear rating cue, such as a contradicted recommendation or omitted action | 10 | 12 | 22 |
| An image might resolve conflicting descriptions of injury location, depth or appearance | 1 | 2 | 3 |
| Unresolved even after reference comparison | 1 | 1 | 2 |

The proportions describe these failures only. They cannot partition the numerical composite gap. The kit lacks the original questions and images. A causal estimate requires a matched text versus text-plus-image experiment on the same held cases. Try that only after a text-only result and a verified permitted linkage.

**Feasibility.** Keeping pair and relative fixed would require direct scores of .7263 EN and .6334 ZH to reach .60. Both exceed the [panel-specific mathematical bounds](PANEL.md) of .5923 and .6183. Substantial improvements must therefore also affect ranking or relative advantage. No calculation here establishes that images are mandatory.

[Full original and strict audit](docs/phase1-audit.json) includes signed bias, direction errors, tie rates and exact scores. All 35 dimension and aggregate values per split were cross-checked against the saved official scorer outputs. To reproduce with the two private baseline artifacts, run the command below. The review flag is optional. Never publish the resulting review file, predictions, kit or checkpoints.

```bash
python -m phase1.audit private/startingkit.zip runs/aug2027/bilingual/prediction.jsonl private/research/strict2027.jsonl
```
