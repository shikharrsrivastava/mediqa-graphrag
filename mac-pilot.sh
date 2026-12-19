#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=0
if [ "$(uname -sm)" != "Darwin arm64" ]; then echo 'Use native Terminal on Apple Silicon.'; exit 1; fi
PY=''
for candidate in .mac-venv/bin/python python3.13 python3.12 python3; do
  if "$candidate" -c 'import sys,platform,sysconfig; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) and platform.machine()=="arm64" and not sysconfig.get_config_var("Py_GIL_DISABLED") else 1)' 2>/dev/null; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then echo 'Use standard Apple Silicon Python 3.13 or 3.12.'; exit 1; fi
"$PY" -V
"$PY" -c 'from mac_guard import preflight; preflight()'
if [ ! -x .mac-venv/bin/python ]; then "$PY" -m venv .mac-venv; elif [ "$PY" != .mac-venv/bin/python ]; then echo 'Existing environment is incompatible. Unzip into a fresh folder.'; exit 1; fi
source .mac-venv/bin/activate
if [ ! -f .mac-venv/setup-ok ]; then
  python -m pip install --only-binary=:all: -r requirements.txt psutil==7.0.0 pyobjc-framework-Cocoa==11.1
  touch .mac-venv/setup-ok
fi
python -c 'from mac_guard import Guard; Guard()'
python fetch.py --e5
python fetch_judges.py
python metal_pilot.py --count "${1:-48}"
