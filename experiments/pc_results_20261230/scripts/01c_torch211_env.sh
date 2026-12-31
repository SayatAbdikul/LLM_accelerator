#!/bin/bash
# Isolated CPU-only environment with the torch version recorded in the pinned conversion metadata (2.11.0)
# and the NumPy version the Mac used (2.2.6). Nothing is installed into the existing environment.
set -euo pipefail
source "$(dirname "$0")/env.sh"
V="$SCRATCH/venv-torch211"
test ! -e "$V"
export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python3 -m venv "$V"
"$V/bin/python" -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
"$V/bin/python" -m pip install --quiet numpy==2.2.6 safetensors
"$V/bin/python" -m pip freeze
"$V/bin/python" -c "import torch, numpy, safetensors; print('torch', torch.__version__, 'numpy', numpy.__version__, 'safetensors', safetensors.__version__)"
du -sm "$V"
