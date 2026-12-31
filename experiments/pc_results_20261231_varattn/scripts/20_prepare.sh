#!/bin/bash
# The experiment's own work folder, on the patched tree.  The model (rotated, calibrated weights and scales) and the
# batch-16 software history made by the pinned stage are hard-linked in read-only; the original data address record
# is copied from the full first package; then the three plans are compiled through the wrapper.
set -euo pipefail
source "$(dirname "$0")/env.sh"
S="$PINWORK/s4"; A="$ARCHIVE/section4/records"
"$PYTHON" -I -B - "$PINWORK" <<'PY'
import json, sys
from pathlib import Path
w = Path(sys.argv[1])
r, v = json.loads((w / "replay_software.json").read_text()), json.loads((w / "vector_software.json").read_text())
assert r["passed"] is True and v["passed"] is True, "a pinned software stage did not pass"
assert v["model"]["equals_quality_gate_model"] is True and v["plan"]["equals_archived_record"] is True
assert v["software_history"]["equals_archived_record"] is True and v["not_compared"] == [], v["not_compared"]
assert v["plan"]["data_base"] == 3577312 and r["source"] == v["source"]
print("pinned software stages passed; model, plan and software history equal the archived records")
PY
test ! -e "$EXP"; mkdir -p "$EXP/model" "$EXP/ref_b16" "$EXP/plan"
chmod a-w "$S"/model/* "$S"/ref_b16/*
for f in payload_ptq.pt scales.json setup.json check_setup.json; do ln "$S/model/$f" "$EXP/model/$f"; done
for f in "$S"/ref_b16/*; do ln "$f" "$EXP/ref_b16/"; done
test ! -e "$EXP/ref_b16/resume.kv.z"                       # the history is complete
"$PYTHON" -I -c 'import json, sys; a, b = (json.load(open(p)) for p in sys.argv[1:]); assert a == b, "data address records differ"' "$A/plan/bases.json" "$S/plan/bases.json"
cp "$A/plan/bases.json" "$EXP/plan/bases.json"; chmod a-w "$EXP/plan/bases.json"
cd "$PATCHED"
export PYTHONPATH="$PATCHED/software:$PATCHED/experiments/attention"
for v in vector variable array; do
    "$PYTHON" -B "$WRAPPER" -- compile --work "$EXP" --model gpt2 --stock-src "$PATCHED" --pilot-src "$PATCHED" \
        --fixtures "$PATCHED/$D" --streams "$SECTION4/streams.json" --batch 16 --variant "$v"
done
"$PYTHON" -I -B - "$EXP" "$A" <<'PY'
import json, sys
from pathlib import Path
w, a = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda p: json.loads(Path(p).read_text())
vec, var, arr, bases = (load(w / "plan" / n) for n in ("b16_vector.json", "b16_variable.json", "b16_array.json", "bases.json"))
keys = ("hashes", "data_base", "decode_bytes", "image_bytes", "scan", "resolved_scales_sha256", "window")
for name, new in (("b16_vector", vec), ("b16_array", arr)):
    old = load(a / "plan" / f"{name}.json")
    assert all(old[k] == new[k] for k in keys), f"{name} differs from the archived plan"
d = bases["defaults"]["b16"]
assert bases["b16"] == 3577312 == max(d.values()) and len(d) == 10 and d["vector"] == vec["data_base"] and d["array"] == arr["data_base"]
print("fixed and stock plans equal the archived plans; data address", bases["b16"], "is the largest of", len(d), "original plans")
print("variable event:", json.dumps(var["wrapper"]["variable_attention_events"]["decode"]))
print("vector products in decode: fixed", vec["vector_products_in_decode"], "variable", var["vector_products_in_decode"])
print("decode template identical in both schedules:", vec["hashes"]["decode_instrs"] == var["hashes"]["decode_instrs"],
      "| prefill identical:", vec["hashes"]["prefill_instrs"] == var["hashes"]["prefill_instrs"],
      "| weights identical:", vec["hashes"]["shared_data"] == var["hashes"]["shared_data"] == arr["hashes"]["shared_data"])
print("default data address: fixed", vec["data_base"], "variable", var["data_base"], "stock", arr["data_base"])
PY
