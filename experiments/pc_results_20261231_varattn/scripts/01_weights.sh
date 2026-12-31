#!/bin/bash
# The pinned checkpoint, by the procedure verified in the first package (its README, finding 1): fetch the pinned
# weights file, convert it with the repository's converter, rewrite only torch's serialization-id record as libc++
# computes it, and accept the result only if its SHA-256 equals the tracked pin. No pin or metadata file is edited.
# The two intermediates are deleted after the checks.
# usage: 01_weights.sh [ATTEMPT_DIR_NAME [VERIFIED_SAFETENSORS_TO_MOVE_IN]]
# The converter output must be a file named gpt2_converted_nanogpt.pt: torch stores the file's base name as the
# directory of every record inside the archive, so another name gives other bytes (attempt 1 failed on that).
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="$SCRATCH/${1:-weights}"; mkdir "$W"                 # must be new and empty
PIN="$PINNED/$D/hf_gpt2/config.provenance.json"; META="$D/gpt2_converted_nanogpt.pt.json"
pin() { "$PYTHON" -B -c "import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2].split('.'): d=d[k]
print(d)" "$1" "$2"; }
REV=$(pin "$PIN" revision); SIZE=$(pin "$PIN" weights_size_bytes); SHA=$(pin "$PIN" weights_sha256)
test "$REV" = 607a30d783dfa663caf39e06633721c8d4cfcd7e
echo "free before: $(df -B1 --output=avail "$SCRATCH" | tail -1) bytes; need about $((SIZE + 2 * 498000000))"
if [ -n "${2:-}" ]; then
    mv "$2" "$W/model.safetensors"; echo "reusing the file fetched by an earlier attempt (verified again below)"
else
    curl --location --fail --silent --show-error --retry 3 --output "$W/model.safetensors" \
        "https://huggingface.co/openai-community/gpt2/resolve/$REV/model.safetensors"
fi
test "$(stat -c %s "$W/model.safetensors")" = "$SIZE"
test "$(sha256sum "$W/model.safetensors" | cut -d' ' -f1)" = "$SHA"
echo "weights file verified: $SIZE bytes, sha256 $SHA"
cd "$PINNED"; export PYTHONPATH="$PWD/software"
test "$(sha256sum software/tools/convert_hf_gpt2_to_nanogpt.py | cut -d' ' -f1)" = "$(pin "$META" provenance.converter_sha256)"
test "$SHA" = "$(pin "$META" provenance.source_sha256)"
L="$W/gpt2_converted_nanogpt.pt"; test ! -e "$CKPT"
"$PYTHON" -B software/tools/convert_hf_gpt2_to_nanogpt.py "$W/model.safetensors" --config "$META" --output "$L" > "$W/convert.log"
echo "Linux converter output: $(stat -c %s "$L") bytes, sha256 $(sha256sum "$L" | cut -d' ' -f1) (not the pin on Linux; first package, finding 1)"
"$PYTHON" -I -B "$ARCHIVE/section1/idcheck/libcxx_id.py" "$ARCHIVE/section1/idcheck/record_names.txt" "$L" "$CKPT"
got=$(sha256sum "$CKPT" | cut -d' ' -f1)
for tree in "$PINNED" "$PATCHED"; do test "$got" = "$(pin "$tree/$META" checkpoint_sha256)"; done
test "$got" = "$CKPT_SHA256"
echo "checkpoint sha256 $got equals the tracked pin in both worktrees"
"$PYTHON" -B - "$L" "$CKPT" "$PINNED/$META" <<'PY'
import json, sys, zipfile
import torch
from tools.train_tiny_fixture import payload_sha256
linux, pinned, meta_path = sys.argv[1:4]
import numpy as np
a, b = np.fromfile(linux, np.uint8), np.fromfile(pinned, np.uint8)
assert a.size == b.size
offsets = [int(i) for i in np.flatnonzero(a != b)]
del a, b
z = zipfile.ZipFile(pinned)
assert z.testzip() is None
last_weight = max(i.header_offset + 30 + len(i.filename) + 64 + i.file_size for i in z.infolist()
                  if "/data/" in i.filename and not i.filename.endswith("serialization_id"))
assert offsets and min(offsets) > last_weight, "a weight or pickle byte differs"
print("bytes differing from the Linux converter output:", len(offsets), "; all after the last weight byte")
meta = json.load(open(meta_path))
digests = []
for path in (linux, pinned):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_args"] == meta["model_args"]
    assert all(bool(torch.isfinite(t).all()) for t in payload["state_dict"].values())
    digests.append(payload_sha256(payload))
assert digests[0] == digests[1]
print("payload identical; portable payload digest:", digests[1], "; torch", torch.__version__)
PY
rm -f "$W/model.safetensors" "$L" "$L.json"
chmod a-w "$CKPT"
test -z "$(git -C "$PINNED" status --porcelain)"
ls -l "$CKPT"; ls -la "$W"; echo "checkpoint ready"
