#!/bin/bash
# The three plans of this run, compiled at batch 1 in the tree of the commit under test through the wrapper: the
# baseline and the streaming schedule, and the stock array program (the program that makes the software history).
# Then the driver's common data address (the largest default of the three), and a first look at what the compiler
# did: streaming events by layer kind, key-prefetch groups, and the stock plan against the first package's.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
sg() { "$PYTHON" -B "$WRAPPER" -- "$1" --work "$EXP" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" \
        --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" "${@:2}"; }
for v in baseline stream array; do sg compile --batch 1 --variant "$v" | head -1 | cut -c1-200; done
sg bases | cut -c1-300
chmod a-w "$EXP"/plan/*
"$PYTHON" -I -B - "$EXP" "$ARCHIVE/section4/records" "$PKG/setup/plans.json" <<'PY'
import json, sys
from pathlib import Path
w, a = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda p: json.loads(Path(p).read_text())
base, stream, arr, bases = (load(w / "plan" / n) for n in ("b1_baseline.json", "b1_stream.json", "b1_array.json", "bases.json"))
old_arr, old_bases = load(a / "plan" / "b1_array.json"), load(a / "plan" / "bases.json")
keys = ("hashes", "data_base", "decode_bytes", "prefill_bytes", "image_bytes", "resolved_scales_sha256", "window", "model_identity")
out = {"data_base_used": bases["b1"], "data_base_defaults": bases["defaults"]["b1"], "archive_data_base_b1": old_bases["b1"],
       "stock_plan_against_archive": {k: old_arr.get(k) == arr.get(k) for k in keys},
       "decode_bytes": {n: r["decode_bytes"] for n, r in (("baseline", base), ("stream", stream), ("array", arr))},
       "hashes": {n: r["hashes"] for n, r in (("baseline", base), ("stream", stream), ("array", arr))}}
for name, r in (("baseline", base), ("stream", stream), ("array", arr)):
    x = r["wrapper"]
    out[name] = {"compiler_options": x["compiler_options"], "key_prefetch": x["key_prefetch"], "stream_gemv": x["stream_gemv"],
                 "words": x["words"], "compiler_dma_load_bytes": x["compiler_dma_load_bytes"],
                 "compiler_dma_store_bytes": x["compiler_dma_store_bytes"], "vector_products_in_decode": x["vector_products_in_decode"],
                 "head_products": x["head_products"], "attention_sites": x.get("attention_sites")}
    print(name, "| options:", json.dumps(x["compiler_options"]), "| decode words", x["words"]["decode"]["instructions"],
          "| matmul", json.dumps(x["words"]["decode"]["matmul"]), "| vector products", x["vector_products_in_decode"], "of", x["head_products"])
    print("   key prefetch:", json.dumps({k: x["key_prefetch"][k] for k in ("groups", "groups_with_second_slot", "prefetched_heads",
                                                                           "slot_bytes", "events_in_prefill")}),
          "| loads by buffer:", json.dumps(x["words"]["decode"]["loads_by_buffer"]),
          "| compiler DMA load bytes:", x["compiler_dma_load_bytes"]["decode"])
s = stream["wrapper"]["stream_gemv"]
print("streaming: events", s["events"], "| weight bytes", s["weight_bytes"], "of", s["model_linear_weight_bytes"], "linear weight bytes | beats", s["beats"])
print("   by layer kind:", json.dumps(s["by_node_kind"]))
print("   shapes K x N:", json.dumps(s["shapes_k_x_n"]))
print("prefill identical:", base["hashes"]["prefill_instrs"] == stream["hashes"]["prefill_instrs"] == arr["hashes"]["prefill_instrs"],
      "| weights identical:", base["hashes"]["shared_data"] == stream["hashes"]["shared_data"] == arr["hashes"]["shared_data"],
      "| decode templates differ:", len({base["hashes"]["decode_instrs"], stream["hashes"]["decode_instrs"], arr["hashes"]["decode_instrs"]}) == 3)
print("data address used:", bases["b1"], "| defaults:", json.dumps(bases["defaults"]["b1"]), "| first package's batch-1 address:", old_bases["b1"])
print("stock plan against the first package's batch-1 stock plan:", json.dumps(out["stock_plan_against_archive"]))
Path(sys.argv[3]).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
PY
