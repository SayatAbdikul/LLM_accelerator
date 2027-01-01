#!/bin/bash
# Batch-one software history, generated here: the archive of the first package kept only the record of its
# batch-one history (digests of the targets and of the cache checkpoints), not the checkpoints themselves.  The
# archived driver's own "reference" command runs the stock program of this tree on the software model from the
# first archived input stream, one continuous history of 512 positions, and writes the targets at the nine
# positions, the cache checkpoints before positions 62, 254 and 510 and its negative control.  Afterwards the new
# record is compared with the archived one: same model, same tokens, and the same digest of every target's logits
# and cache and of every checkpoint.
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e "$EXP/ref_b1"
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
"$PYTHON" -B "$WRAPPER" -- reference --work "$EXP" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" \
    --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" --batch 1 | grep -v "position [0-9]*[0-9] done" | tail -5 | cut -c1-300
test ! -e "$EXP/ref_b1/resume.kv.z"
"$PYTHON" -I -B - "$EXP/ref_b1/reference.json" "$ARCHIVE/section4/records/ref_b1/reference.json" "$PKG/setup/reference_b1_against_archive.json" <<'PY'
import json, sys
from pathlib import Path
new, old = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
assert new["complete"] is True and new["negative_control_changed_logits"] is True and new["batch"] == old["batch"] == 1
assert new["window"] == old["window"] == 512 and new["kv_cache_bytes"] == old["kv_cache_bytes"]
targets = {p: {k: new["targets"][p][k] == old["targets"][p][k] for k in ("logits_sha256", "kv_sha256", "tokens", "argmax", "rows")}
           for p in sorted(old["targets"], key=int)}
checkpoints = {p: new["checkpoints"][p] == old["checkpoints"][p] for p in sorted(old["checkpoints"], key=int)}
out = {"archived_record": "section4/records/ref_b1/reference.json of the first package",
       "model_identity_identical": new["model_identity"] == old["model_identity"],
       "stock_program_hashes": {"this_tree": new["hashes"], "archive": old["hashes"],
                                "identical": {k: new["hashes"][k] == old["hashes"][k] for k in new["hashes"]}},
       "positions": sorted(int(p) for p in new["targets"]), "targets_identical": targets,
       "checkpoints_identical": checkpoints,
       "checkpoint_digests": {p: new["checkpoints"][p]["kv_sha256"] for p in new["checkpoints"]},
       "top1_equals_next_token": {p: new["targets"][p].get("top1_equals_next_token") for p in new["targets"]},
       "seconds_for_512_positions": sum(new["step_seconds"].values()) if False else None,
       "peak_rss_bytes": new["peak_rss_bytes"]}
out["passed"] = (out["model_identity_identical"] and sorted(new["targets"]) == sorted(old["targets"])
                 and sorted(new["checkpoints"]) == sorted(old["checkpoints"])
                 and all(all(v.values()) for v in targets.values()) and all(checkpoints.values()))
del out["seconds_for_512_positions"]
Path(sys.argv[3]).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print("software history against the archived record:", "identical digests at", len(targets), "targets and", len(checkpoints),
      "checkpoints" if out["passed"] else "DIFFERS", "| stock program identical to the archive's:", out["stock_program_hashes"]["identical"])
assert out["passed"], out
PY
chmod a-w "$EXP"/ref_b1/*
echo "software history: $(ls "$EXP/ref_b1" | wc -l) files, $(du -sb "$EXP/ref_b1" | cut -f1) bytes"
