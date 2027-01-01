#!/bin/bash
# The model for this run's work folder: the archived driver's own setup (rotation, calibration, scales:
# weight_only_int8_quarot), run in the tree of the commit under test from the pinned checkpoint, through the
# wrapper.  Its payload file digest, scales digest and calibration record must equal the ones kept by the
# key-prefetch validation (which equalled the variable-attention validation's, checked there against the
# quality-gate model).  The checkpoint is deleted afterwards (it can be rebuilt).
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$EXP"; mkdir -p "$EXP"
ln -s "$CKPT" "$SRC/$D/gpt2_converted_nanogpt.pt"
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
"$PYTHON" -B "$WRAPPER" -- setup --work "$EXP" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" \
    --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" | tail -3 | cut -c1-300
rm "$SRC/$D/gpt2_converted_nanogpt.pt"
"$PYTHON" -I -B - "$EXP/model" "$EARLIER/work/model" <<'PY'
import hashlib, json, sys
from pathlib import Path
new, old = Path(sys.argv[1]), Path(sys.argv[2])
n, o = json.loads((new / "setup.json").read_text()), json.loads((old / "setup.json").read_text())
h = hashlib.sha256()
with open(new / "payload_ptq.pt", "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
host = {"seconds", "peak_rss_bytes", "source"}          # run time, memory, and the source tree's own file digests
for r in (n, o):
    r["checkpoint"] = {k: v for k, v in r["checkpoint"].items() if k != "path"}      # where the file lay; bytes and digest stay
diff = sorted(k for k in set(n) | set(o) if k not in host and n.get(k) != o.get(k))
assert h.hexdigest() == n["payload_ptq_file_sha256"] == o["payload_ptq_file_sha256"], "payload digest differs from the kept record"
assert (new / "scales.json").read_bytes() == (old / "scales.json").read_bytes() and n["scales_sha256"] == o["scales_sha256"]
assert not diff, diff
print("model equals the kept record: payload file", n["payload_ptq_file_sha256"], "| scales", n["scales_sha256"],
      "| preset", n["preset"], "| fields compared", len(set(n) | set(o)) - len(host), "| payload bytes", n["payload_ptq_bytes"])
PY
chmod a-w "$EXP"/model/*
test -z "$(git -C "$SRC" status --porcelain)"
chmod u+w "$CKPT"; rm "$CKPT"; echo "checkpoint deleted"
