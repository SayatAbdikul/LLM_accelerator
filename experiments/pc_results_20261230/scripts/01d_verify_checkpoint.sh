#!/bin/bash
# The file at $P is the Linux converter output with only torch's '.data/serialization_id' record rewritten as
# libc++ computes it (section1/idcheck/libcxx_id.py). This script checks that file against the tracked pin and
# against the Linux converter output. No tracked or generated metadata is edited.
set -euo pipefail
source "$(dirname "$0")/env.sh"
P="$SCRATCH/gpt2_converted_nanogpt.pt"; L="$SCRATCH/idcheck/linux_output.pt"
for tree in stock current; do
    META="$SCRATCH/$tree/$D/gpt2_converted_nanogpt.pt.json"
    pin=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_sha256'])" "$META")
    got=$(sha256sum "$P" | cut -d' ' -f1)
    echo "$tree pin $pin"; echo "$tree got $got"; test "$pin" = "$got"
done
echo "file SHA-256 equals the tracked checkpoint_sha256 in both revisions"
echo "bytes that differ between the Linux converter output and the pinned-hash file (offset, linux, pinned):"
cmp -l "$L" "$P" | tee "$SCRATCH/tmp/cmp.txt" | head -40 || true
echo "differing bytes: $(wc -l < "$SCRATCH/tmp/cmp.txt"); sizes: $(stat -c %s "$L") $(stat -c %s "$P")"
"$PYTHON" -B - "$L" "$P" "$SCRATCH/tmp/cmp.txt" "$SCRATCH/current" "$SCRATCH/current/$D/gpt2_converted_nanogpt.pt.json" <<'PY'
import json, struct, sys, zipfile
linux, pinned, cmp_path, tree, meta_path = sys.argv[1:6]
sys.path.insert(0, tree + "/software")
import torch
from tools.train_tiny_fixture import payload_sha256
offsets = [int(line.split()[0]) - 1 for line in open(cmp_path)]
z = zipfile.ZipFile(pinned)
info = [i for i in z.infolist() if i.filename.endswith("/.data/serialization_id")][0]
raw = open(pinned, "rb").read()
name_len, extra_len = struct.unpack_from("<HH", raw, info.header_offset + 26)
start = info.header_offset + 30 + name_len + extra_len
first_tensor_end = max(i.header_offset + 30 + len(i.filename) + 64 + i.file_size for i in z.infolist() if "/data/" in i.filename and not i.filename.endswith("serialization_id"))
print("id record data at", start, "..", start + 39, "; last weight byte before", first_tensor_end)
inside = [o for o in offsets if start <= o < start + 40]
after = [o for o in offsets if o >= start + 40]
before = [o for o in offsets if o < start]
print("differing bytes: in the id text", len(inside), "; in zip bookkeeping after it (CRC-32 fields)", len(after), "; before it (weights, pickle)", len(before))
assert not before and min(offsets) > first_tensor_end
assert z.testzip() is None
meta = json.load(open(meta_path))
digests = {}
for tag, path in (("linux", linux), ("pinned", pinned)):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["model_args"] == meta["model_args"], (payload["model_args"], meta["model_args"])
    assert all(bool(torch.isfinite(t).all()) for t in payload["state_dict"].values())
    digests[tag] = payload_sha256(payload)
    print(tag, "loads; tensors", len(payload["state_dict"]), "; parameters", sum(t.numel() for t in payload["state_dict"].values()),
          "; model_args match tracked metadata; payload_sha256", digests[tag])
assert digests["linux"] == digests["pinned"]
print("payload identical; portable payload digest (tools.train_tiny_fixture.payload_sha256):", digests["pinned"])
print("torch", torch.__version__)
PY
rm -f "$SCRATCH/tmp/cmp.txt"
echo "checkpoint verified"
