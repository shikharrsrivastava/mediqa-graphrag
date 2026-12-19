# Development results · 16 December 2026

These are local out-of-fold estimates on the uploaded development set. The Codabench leaderboard and 93-case test set have not been evaluated. The packaged scorer matched the pinned public version by SHA-256. Development informed design choices, including the 0.095 score gap. Treat comparisons as exploratory. The two seeds repartition the same cases, so they do not constitute independent replications.

## Results by language

Each row reports the official language-specific 3scoring mean, with its three components shown separately. Scores come from pooled predictions on five folds of 21 held-out encounters each. Both languages, all candidates and all raters for an encounter stay in one fold. Each candidate and metric gets a common rating across raters. The pipeline uses the system template for features and human ratings as targets. Complexity and rubric fields are excluded. No patient images, external clinical information, author identities as features, or remote model APIs were used.

|Method|Seed|EN direct|EN pair|EN relative|EN mean|ZH direct|ZH pair|ZH relative|ZH mean|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Overlap ridge|2027|0.13246|0.16391|0.24010|0.17882|0.27604|0.23105|0.45944|0.32217|
|Overlap ridge|73|0.13747|0.16792|0.26879|0.19139|0.26543|0.22990|0.45477|0.31670|
|Overlap ridge with pooling|2027|0.10132|0.60451|0.17651|0.29411|0.26525|0.53867|0.44110|0.41500|
|Overlap ridge with pooling|73|0.10863|0.59950|0.16281|0.29031|0.25339|0.52667|0.43076|0.40360|
|Neural judge|2027|0.07446|0.15890|0.22029|0.15122|0.27431|0.23124|0.46270|0.32275|
|Neural judge|73|0.10382|0.16491|0.23515|0.16796|0.27418|0.22952|0.46519|0.32296|
|Neural judge with constrained ties|2027|0.06341|0.37043|0.21186|0.21523|0.25722|0.57105|0.43968|0.42265|
|Neural judge with constrained ties|73|0.08765|0.38596|0.21436|0.22933|0.26362|0.56000|0.45560|0.42641|
|Character TF-IDF with pooling|2027|0.17551|0.53534|0.33396|0.34827|0.31901|0.52133|0.49476|0.44504|
|Character TF-IDF with pooling|73|0.18200|0.54336|0.33377|0.35304|0.31615|0.52076|0.48799|0.44163|
|E5 plus overlap ridge|2027|0.19631|0.17243|0.31640|0.22838|0.28557|0.23200|0.47020|0.32926|
|E5 plus neural judge|2027|0.14418|0.16541|0.24397|0.18452|0.27968|0.23219|0.47406|0.32865|
|E5 plus overlap ridge with pooling|2027|0.19170|0.52231|0.31069|0.34157|0.27712|0.53943|0.46019|0.42558|
|E5 with constrained ties|2027|0.13460|0.45614|0.22226|0.27100|0.26450|0.55962|0.45702|0.42705|
|Character model, high-tie adjustment|2027|0.15347|0.67268|0.29322|0.37312|0.29798|0.65733|0.42485|0.46005|
|Character model, high-tie adjustment|73|0.15702|0.68170|0.27517|0.37130|0.29259|0.65429|0.42281|0.45656|

## Selection notes

The character model with standard pooling gained 0.0542 English and 0.0300 Chinese over pooled overlap ridge on seed 2027. Across 500 paired encounter bootstrap draws, the exploratory 95% intervals for the differences were [0.0216, 0.0890] and [0.0130, 0.0504]. This resampling holds fitted predictions fixed.

Expert ties made up 81.7% of English disagreement pairs, 86.9% of Chinese disagreement pairs and 91.3% of Chinese relevance pairs. A second pooling pass with gap 0.20 on those axes improved pairwise accuracy but reduced the two correlation components. The selected score gap is exploratory and needs independent validation. These intervals apply only to standard pooling versus the overlap control.

## Checks and limitations

- Verified 19,005 matching six-field keys and 105 shared encounters, with 5,880 English and 13,125 Chinese rows. Kept all 41 empty candidate strings in their original positions. The initial input validator incorrectly rejected them.
- The first neural tie decoder yielded undefined English relative correlations because every group was constant. Discarded that run. The revised decoder limits score spread within a cluster and falls back to unpooled estimates for a collapsed axis. The separate character model uses a simpler complete-linkage rule.
- Measured with Python 3.12 on Linux CPU. All 25 tests passed. Apple Silicon and the Codabench Python 3.9 container have not been independently tested. Only predictions go to the scoring container.
- The character model can pick up writing style or repeated response templates. Check sensitivity to unfamiliar authors, changed candidate counts, and paraphrasing before committing the test recipe. A strong next comparison is a locally hosted open-weight judge on identical splits.
- The private validation archive was checked for the single root member prediction.jsonl and correct row coverage. It is excluded from this source release. The registered team name and repository access must be finalized separately.
