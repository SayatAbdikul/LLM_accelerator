#!/bin/bash
# Completes 10_model.sh, whose first run stopped at its comparison with the kept record: that comparison included
# the folder the checkpoint lay in (the only differing field; bytes and digest of the checkpoint were equal).  The
# comparison was corrected to leave the path out; the model written by the first run is checked, not made again.
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -f "$EXP/model/payload_ptq.pt" && test ! -e "$EXP/ref_b16"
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
mkdir "$EXP/ref_b16" "$EXP/plan"
for f in "$EARLIER"/work/ref_b16/*; do cp "$f" "$EXP/ref_b16/"; cmp "$f" "$EXP/ref_b16/$(basename "$f")"; done
test ! -e "$EXP/ref_b16/resume.kv.z"                       # the history is complete
chmod a-w "$EXP"/ref_b16/*
A="$ARCHIVE/section4/records"
cmp "$A/plan/bases.json" "$EARLIER/work/plan/bases.json"
cp "$A/plan/bases.json" "$EXP/plan/bases.json"; chmod a-w "$EXP/plan/bases.json"
echo "software history copied: $(ls "$EXP/ref_b16" | wc -l) files, $(du -sb "$EXP/ref_b16" | cut -f1) bytes; data address record copied"
chmod u+w "$CKPT"; rm "$CKPT"; echo "checkpoint deleted"
