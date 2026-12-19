#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
base="${MEDIQA_BASE:-$HOME/Downloads/mediqa-graphrag-mac-m2}"
v2="${MEDIQA_V2:-$HOME/Downloads/mediqa-graphrag-graph-v2}"
py="$base/.mac-venv/bin/python"
mlx="$v2/.mlx/bin/python"
mode="${1:-e5}"
case "$mode" in e5|bge) ;; *) echo "Use e5 or bge"; exit 1;; esac
if [ ! -x "$py" ] || [ ! -x "$mlx" ]; then
 echo "Keep both earlier folders in Downloads with the environments you used for graph-v2."
 exit 1
fi
"$py" -c 'from mac_guard import Guard;Guard()'
"$py" -c 'from fetch import fetch,URL,SCORER; import sys,pathlib; p=pathlib.Path(sys.argv[1])/"official_scorer.py"; fetch(p.resolve().as_uri() if p.exists() else URL,"official_scorer.py",SCORER)' "$base"
if [ "$mode" = bge ]; then
 "$py" -c 'import shutil,sys;sys.exit(0 if shutil.disk_usage(".").free>10*1024**3 else "Keep over 10 GiB free for BGE.")'
 "$py" -c 'from clinical_bge import model_path; model_path()'
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$py" -u clinical.py --e5 "$base/models/e5" --mlx "$mlx" --encoder "$mode"
