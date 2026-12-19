#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=0
mode="${1:-compare}"
case "$mode" in compare|mlx|private) ;; *) echo "Choose compare, mlx or private"; exit 1;; esac
base="${MEDIQA_BASE:-$HOME/Downloads/mediqa-graphrag-mac-m2}"
if [ -x .mac-venv/bin/python ] && [ -d models/nli ]; then base="$PWD"; fi
py="$base/.mac-venv/bin/python"
if [ ! -x "$py" ] || [ ! -f "$base/models/e5/model.safetensors" ]; then
  echo 'Could not find the earlier M2 setup. Run bash mac-pilot.sh here first.'
  exit 1
fi
"$py" -c 'from mac_guard import Guard; Guard()'
if [ "$mode" = private ];then
  test -s private/system.jsonl || { echo 'Missing local template in private/system.jsonl';exit 1; }
  mkdir -p private/signed
  "$py" signed_batch.py --device mps --encoder "$base/models/e5" --nli "$base/models/nli" --out private/signed
  exit
fi
extra=()
if [ "$mode" = mlx ];then
  "$py" -c 'import sys,platform,shutil;sys.exit(0 if int(platform.mac_ver()[0].split(".")[0])>=15 and shutil.disk_usage(".").free>10*1024**3 else "Use macOS 15 or later with over 10 GiB free for the optional MLX experiment.")'
  if [ ! -x .mlx/bin/python ]; then "$py" -m venv .mlx;fi
  .mlx/bin/python -m pip install --only-binary=:all: -r mlx-requirements.txt
  .mlx/bin/python mlx_probe.py
  extra=(--judge private/qwen-mlx.jsonl)
fi
"$py" signed_check.py --models "$base/models" --device mps --out "graph-report-$mode.json" ${extra[@]+"${extra[@]}"}
