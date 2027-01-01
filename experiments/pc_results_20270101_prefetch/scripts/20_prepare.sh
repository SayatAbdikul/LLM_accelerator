#!/bin/bash
# The three plans of this run, compiled in the tree of the commit under test through the wrapper: the serial and the
# key-prefetch schedule, and the stock array program (the program that made the software history).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
for v in variable prefetch array; do
    "$PYTHON" -B "$WRAPPER" -- compile --work "$EXP" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" \
        --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" --batch 16 --variant "$v" | head -1 | cut -c1-200
done
"$PYTHON" -I -B - "$EXP" "$EARLIER/work" <<'PY'
import json, sys
from pathlib import Path
w, e = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda p: json.loads(Path(p).read_text())
ser, pre, arr, bases = (load(w / "plan" / n) for n in ("b16_variable.json", "b16_prefetch.json", "b16_array.json", "bases.json"))
old, old_arr, ref = load(e / "plan" / "b16_variable.json"), load(e / "plan" / "b16_array.json"), load(w / "ref_b16" / "reference.json")
keys = ("hashes", "data_base", "decode_bytes", "image_bytes", "scan", "resolved_scales_sha256", "window", "model_identity")
assert all(old[k] == ser[k] for k in keys), "serial plan differs from the earlier variable plan"
assert all(old_arr[k] == arr[k] for k in keys) and ref["hashes"] == arr["hashes"], "stock plan differs from the earlier one"
d = bases["defaults"]["b16"]
assert bases["b16"] == 3577312 == max(d.values()) and len(d) == 10
print("serial plan equals the earlier variable plan; stock plan equals the earlier one and made the software history")
for name, r in (("serial", ser), ("prefetch", pre)):
    x = r["wrapper"]
    print(name, "options:", json.dumps(x["compiler_options"]), "| key prefetch:", json.dumps({k: x["key_prefetch"][k] for k in
          ("groups", "groups_with_second_slot", "prefetched_heads", "slot_bytes", "events_in_prefill")}),
          "| vector products", x["vector_products_in_decode"], "of", x["head_products"], "| sites", x["attention_sites"])
print("decode template identical:", ser["hashes"]["decode_instrs"] == pre["hashes"]["decode_instrs"],
      "| prefill identical:", ser["hashes"]["prefill_instrs"] == pre["hashes"]["prefill_instrs"],
      "| weights identical:", ser["hashes"]["shared_data"] == pre["hashes"]["shared_data"] == arr["hashes"]["shared_data"],
      "| default data address:", ser["data_base"], pre["data_base"], arr["data_base"], "| used:", bases["b16"])
PY
