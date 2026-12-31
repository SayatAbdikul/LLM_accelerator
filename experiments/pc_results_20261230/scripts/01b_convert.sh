#!/bin/bash
# Offline conversion of the verified safetensors file, exactly as the task's block gives it.
# Optional first argument: an alternative Python interpreter (used only if the default torch cannot reproduce the pinned file hash).
set -euo pipefail
source "$(dirname "$0")/env.sh"
PYTHON="${1:-$PYTHON}"
WEIGHTS="$SCRATCH/weights/model.safetensors"
cd "$SCRATCH/stock"
export PYTHONPATH="$PWD/software"
P="${CONVERT_OUT:-$SCRATCH/gpt2_converted_nanogpt.pt}"
META="$D/gpt2_converted_nanogpt.pt.json"
test ! -e "$P" && test ! -e "$P.json"
"$PYTHON" -c "import torch, numpy, safetensors; print('torch', torch.__version__, 'numpy', numpy.__version__, 'safetensors', safetensors.__version__)"
"$PYTHON" - "$WEIGHTS" "$META" <<'PY'
from pathlib import Path
import hashlib, json, sys
pin=json.loads(Path(sys.argv[2]).read_text())["provenance"]
for k,p in [("source_sha256",sys.argv[1]),("converter_sha256","software/tools/convert_hf_gpt2_to_nanogpt.py")]:
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1048576), b""): h.update(b)
    if h.hexdigest()!=pin[k]: raise SystemExit("Pin mismatch: "+k)
PY
"$PYTHON" software/tools/convert_hf_gpt2_to_nanogpt.py "$WEIGHTS" --config "$META" --output "$P"
ls -l "$P" "$P.json"; sha256sum "$P"
"$PYTHON" - "$META" "$P.json" <<'PY'
import json,sys
from pathlib import Path
a,b=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
for k in ("model_args","format","checkpoint_sha256"):
    if a[k]!=b[k]: raise SystemExit("Mismatch: "+k)
for k in ("source_sha256","converter_sha256","configuration_sha256"):
    if a["provenance"][k]!=b["provenance"][k]: raise SystemExit("Mismatch: "+k)
PY
cmp "$SCRATCH/stock/$META" "$SCRATCH/current/$META" && echo "tracked metadata identical in both revisions"
test -z "$(git -C "$SCRATCH/stock" status --porcelain)"
echo "conversion verified against every pin"
