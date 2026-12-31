#!/bin/bash
# Fetch only model.safetensors at the pinned revision into its own empty directory; verify size and SHA-256.
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="$SCRATCH/weights"
mkdir "$W"                                  # must be new and empty
PIN="$SCRATCH/stock/$D/hf_gpt2/config.provenance.json"
REV=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['revision'])" "$PIN")
SIZE=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['weights_size_bytes'])" "$PIN")
SHA=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['weights_sha256'])" "$PIN")
test "$REV" = 607a30d783dfa663caf39e06633721c8d4cfcd7e
echo "free before: $(df -B1 --output=avail "$SCRATCH" | tail -1) bytes; need $SIZE"
curl --location --fail --silent --show-error --retry 3 --output "$W/model.safetensors" \
    "https://huggingface.co/openai-community/gpt2/resolve/$REV/model.safetensors"
GOT_SIZE=$(stat -c %s "$W/model.safetensors")
GOT_SHA=$(sha256sum "$W/model.safetensors" | cut -d' ' -f1)
echo "size $GOT_SIZE (pin $SIZE)"; echo "sha256 $GOT_SHA (pin $SHA)"
test "$GOT_SIZE" = "$SIZE" && test "$GOT_SHA" = "$SHA"
chmod a-w "$W/model.safetensors"
echo "weights verified"
