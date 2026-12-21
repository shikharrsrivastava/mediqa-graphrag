#!/usr/bin/env bash
# Reproduce the CPU comparisons from the repository root on a private machine.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
zip=${1:-private/startingkit.zip}
prior=${2:-private/research}
run=${3:-preflight}
[[ $run =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out=private/$run
mkdir "$out"
mkdir -p "$out/input/private"
python - "$zip" "$out/input" <<'PY'
import sys
from pathlib import Path
from phase1.data import kit
source=kit(sys.argv[1]).resolve()
out=Path(sys.argv[2])
for file in ('system.jsonl','ratings.jsonl'):
    (out/'private'/file).symlink_to(source/file)
(out/'official_scorer.py').symlink_to(source/'official_scorer.py')
PY
python fetch_judges.py
python -m phase1.budget "$zip" "$prior/strict2027.jsonl" "$out/budget.json"
python -m phase1.cache_pairs "$zip" models/nli "$out/pairs"
python -m phase1.cache_pairs "$zip" models/nli "$out/blank" --blank
python -m phase1.probes "$zip" "$prior" "$out"
for probe in targets decisions loss_probe replay; do
    python -m "phase1.$probe" "$zip" "$out"
done
project=$out/input
python confirm_transfer.py "$project" "$out" "$out/check" primary blank continuous mse --draws 0
python confirm_transfer.py "$project" "$out" "$out/controls" cls shared half_scale double_scale --base primary --draws 0
python confirm_transfer.py "$project" "$out" "$out/targetcheck" individual repeated majority relative --prefix targets --base primary --draws 0
python confirm_transfer.py "$project" "$out/decoder" "$out/decisioncheck" legacy_gap quarter --base primary --draws 0
python confirm_transfer.py "$project" "$out/loss" "$out/lcheck" pair_ce three --base primary --draws 0
c++ -O3 -std=c++17 -fPIC -shared cluster_stats.cpp -o "$out/cluster.so"
python cluster_stats.py "$project" private "$out/cluster.so" "$out/stats.json" "$run:primary" "$run:primary:blank" "$run:primary:continuous" "$run:primary:mse"
python cluster_stats.py "$project" "$out" "$out/cluster.so" "$out/other.json" decoder:legacy_gap:primary decoder:legacy_gap loss:three:primary loss:three loss:pair_ce
python -m phase1.report "$out"
