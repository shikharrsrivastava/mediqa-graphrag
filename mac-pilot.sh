#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_ENABLE_MPS_FALLBACK=0
if [ "$(uname -sm)" != "Darwin arm64" ]; then echo 'Use native Terminal on Apple Silicon.'; exit 1; fi
if ! command -v python3.12 >/dev/null; then echo 'Install the signed macOS universal2 Python 3.12.10 package from python.org, then reopen Terminal.'; exit 1; fi
python3.12 -c 'from mac_guard import preflight; preflight()'
if [ ! -x .mac-venv/bin/python ]; then python3.12 -m venv .mac-venv; fi
source .mac-venv/bin/activate
if [ ! -f .mac-venv/setup-ok ]; then
  python -m pip install --only-binary=:all: -r requirements.txt psutil==7.0.0 pyobjc-framework-Cocoa==11.1
  touch .mac-venv/setup-ok
fi
python -c 'from mac_guard import Guard; Guard()'
python fetch.py --e5
python fetch_judges.py
python metal_pilot.py --count "${1:-4}"
