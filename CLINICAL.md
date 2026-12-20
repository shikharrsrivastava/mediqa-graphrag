# Clinical GraphRAG development experiment

[Completed Apple Silicon run and extraction replay](CLINICAL_RESULTS.md)

Run this in the unzipped clinical-v3 directory on the same Apple Silicon Mac used for graph-v2. Keep the mac-m2 and graph-v2 folders, their virtual environments, the cached Qwen3 weights and the organizer development ZIP in Downloads. The ZIP can keep its original name or a duplicate suffix. An extracted startingkit folder with the original JSONL files also works.

```bash
cd ~/Downloads/mediqa-graphrag-clinical-v3
bash mac-clinical.sh
```

The first run may take hours. Plug in the Mac, keep it on a hard surface and close memory-heavy apps. Control-C stops the experiment. Repeat the same command in the same directory to resume. Each completed Qwen operation is saved to SQLite. Model loading, scoring and partially completed panel training may repeat. The script checks thermal and memory status during model inference. If a thermal warning stops the run, allow the machine to cool. Avoid running two copies together. Do not move or delete the original folders mid-run.

Use the top-level **clinical-e5-report.json** to review scores. The optional second command `bash mac-clinical.sh bge` downloads the pinned BAAI/bge-m3 dense encoder (about 2.3 GB) and writes **clinical-bge-report.json**. It shares Qwen outputs for identical tasks, changes the retrieval encoder and leaves E5 in the common grading panel. Run E5 first. Both experiments process data locally. Keep private/, model caches, passages, labels, traces and predictions off GitHub. No code submits to Codabench.

## What changes

1. Verify the exact development files against their digests. Only system fields enter extraction. Exclude reference texts that match the candidate after normalization. Deduplicate text across 1,050 candidate answers and 945 expert references before calling the already installed Qwen3 4B 4-bit checkpoint via MLX.
2. Ask Qwen to divide text into verbatim clauses with grounded subject, relation type and object. Keep every word in order. Drop entity strings absent from the clause. Missing or altered clauses trigger rule segmentation for the affected segment. The report counts segments that pass this structural check. It does not certify medical correctness.
3. Construct a separate graph for each candidate's eligible references. Link clauses to expert sources, bilingual concepts, entities and relation types. Add directed subject–relation–object paths. Combine dense cosine similarity, lexical overlap, concept overlap and context checks. Compare this flat ranking with 12 iterations of personalized PageRank adjusted for query-independent node popularity.
4. Retrieve one clause per source. Qwen scores support, uncertainty and contradiction using the same label prompt as graph-v2. Pool the two highest-ranked sources and summarize cross-source variation and reverse coverage. The 13 new features feed a ridge predictor and a logistic pairwise ranker trained on shared raters' majority votes. There are no individual rater-ID embeddings. The common panel includes kernel models, Extra Trees and within-encounter predictions.
5. Compare four recipes on identical encounter folds. **graph** and **flat** preserve the panel's tie groups and adjust levels. **graph-rank** and **flat-rank** mix 12% of the ranker score into the panel before forming ties, allowing the order to change. The tie-preserving pair is primary. All candidates, raters and languages for an encounter stay in one fold. The report includes the organizer's three-part score for each language, two five-fold assignments and a 500-draw paired case bootstrap for graph minus flat on the primary assignment.

## Interpretation

The comparison measures the incremental effect of traversal. The flat control retains graph-derived clinical annotations. The primary ranking uses the first score per candidate and metric, so all rater rows share that score. No individual expert's hidden rating is an inference input. Scores from multiple partitions of 105 encounters remain exploratory. These data have informed prior design decisions. Look for consistent gains over both the flat comparison and the submitted baseline before spending another submission.

To reproduce the CPU control, install the earlier E5 and MiniLM weights and official scorer as described in the repository, prepare private/system.jsonl and private/ratings.jsonl, and run `python clinical_cpu.py`. This intentionally uses rule segmentation and MiniLM in place of both Qwen stages. Existing fold-matched panel predictions and cached model probabilities were reused for the recorded run.

## CPU results on development data

19,005 rows, 14,513 distinct pairs. Qwen and BGE-M3 results are pending on Apple Silicon.

| Variant | English 2027 | Chinese 2027 | English 73 | Chinese 73 |
|---|---:|---:|---:|---:|
| Submitted baseline | 0.44658 | 0.50426 | 0.43799 | 0.49766 |
| graph | 0.44650 | 0.50032 | 0.43559 | 0.49045 |
| flat | 0.44680 | 0.50067 | 0.43573 | 0.49053 |
| graph-rank | 0.43633 | 0.48549 | 0.42137 | 0.49294 |
| flat-rank | 0.43747 | 0.48511 | 0.42112 | 0.49191 |

The 95% paired intervals for graph minus flat on the primary split were [−0.00133, +0.00092] in English and [−0.00083, +0.00015] in Chinese. No reliable gain. Keep the submitted baseline.
