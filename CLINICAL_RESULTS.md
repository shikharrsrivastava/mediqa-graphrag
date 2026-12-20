# Clinical GraphRAG on Apple Silicon

**Decision** — Keep the submitted bilingual baseline. Repairing the extraction format substantially increased coverage. It did not improve the primary graph composite in either language. The rank adjustment helped in some settings and lost ground in others.

[Two-page architecture brief](docs/Clinical-v3-results.pdf) · [Mac setup and earlier CPU experiment](CLINICAL.md) · [Component scores](docs/clinical-replay.csv)

## Development composites

These are local scores from the official scorer on grouped development folds. Seeds 2027 and 73 repartition the same 105 encounters. They are not independent test sets. Only the baseline went to Codabench, where it displayed 0.4466 English and 0.5043 Chinese.

| Method | English 2027 | Chinese 2027 | English 73 | Chinese 73 |
|---|---:|---:|---:|---:|
| Submitted baseline, local | 0.44658 | 0.50426 | 0.43799 | 0.49766 |
| Original graph | 0.44227 | 0.50331 | 0.43512 | 0.49321 |
| Original flat | 0.44284 | 0.50326 | 0.43528 | 0.49305 |
| Original graph with ranking | 0.44185 | 0.50194 | 0.42815 | 0.50224 |
| Original flat with ranking | 0.44370 | 0.49744 | 0.43243 | 0.50174 |
| Repaired graph | 0.44157 | 0.50314 | 0.43427 | 0.49227 |
| Repaired flat | 0.44208 | 0.50270 | 0.43364 | 0.49213 |
| Repaired graph with ranking | 0.44307 | 0.49823 | 0.43195 | 0.50636 |
| Repaired flat with ranking | 0.44735 | 0.49868 | 0.43152 | 0.50456 |

On the primary split the repaired graph scored 0.00051 below flat in English and 0.00044 above flat in Chinese. Both original graph-minus-flat paired intervals included zero. Those intervals apply only to the original run. Repeated development comparisons are exploratory.

## What changed

Qwen3-4B in 4-bit MLX took 19,129 seconds to process 6,824 segments on a 16 GB M2 Air. The first pass accepted 306 segments and evaluated 14,577 pairs. Restoring punctuation recovered 2,265 segments and dropping unsupported roles recovered 603 more. The replay accepted 3,174 segments (46.5%) and used fallback splitting on 3,650. Structural acceptance does not establish medical accuracy.

The replay plan counted 19,022 pairs, including 7,785 cached judgments and 11,237 new comparisons. The table and CSV transcribe aggregate Mac run output to five decimals. No individual answers, judgments or ratings are included.

## Replay after the original E5 run

From the clinical directory with the original private cache and environments specified in CLINICAL.md, run the following. Use the overlay filename printed by the recovery script in both commands.

```bash
python3 audit_extractions.py
python3 recover_v3.py
python3 replay_v3.py --plan --overlay overlay-410e903bb4b030ed.json
python3 replay_v3.py --overlay overlay-410e903bb4b030ed.json
```

Keep all local caches and raw reports private. See [data use](DATA_USE.md).
