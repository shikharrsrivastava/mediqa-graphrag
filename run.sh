#!/bin/sh
# No uploads. Only setup and encoder operations download public files.
set -eu
cd "$(dirname "$0")"
umask 077
export PYTHONUTF8=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
py="${PYTHON_BIN:-.venv/bin/python}"
case "${1:-}" in
  setup)
    mkdir -p private
    python3.12 -m venv .venv
    "$py" -m pip install -r requirements.txt
    "$py" fetch.py
    "$py" -m unittest discover -v
    ;;
  inspect)
    python3 inspect_files.py private/system.jsonl private/ratings.jsonl
    ;;
  encoder)
    shift
    "$py" fetch.py --e5 "$@"
    "$py" probe.py
    ;;
  smoke)
    parent="${2:-runs/smoke}"
    "$py" -m unittest discover -v
    "$py" demo.py "$parent/data"
    "$py" experiment.py --dev "$parent/data/dev.jsonl" --gold "$parent/data/gold.jsonl" --out "$parent/cv"
    "$py" compare.py "$parent/data/gold.jsonl" "$parent/cv/ridge" "$parent/cv/ties" --draws 25 --scorer official_scorer.py
    "$py" experiment.py --dev "$parent/data/dev.jsonl" --gold "$parent/data/gold.jsonl" --test "$parent/data/test.jsonl" --out "$parent/refit"
    "$py" select_runs.py "$parent/data/test.jsonl" "$parent/refit/ties/prediction.jsonl" "$parent/refit/joint/prediction.jsonl" "$parent/check.jsonl"
    ;;
  train)
    shift
    out=${1:?Provide a new run directory}
    shift
    "$py" experiment.py --dev private/system.jsonl --gold private/ratings.jsonl --out "$out" "$@"
    ;;
  *) echo 'Use sh run.sh setup | inspect | encoder | smoke | train runs/name [options]' >&2; exit 2;;
esac
