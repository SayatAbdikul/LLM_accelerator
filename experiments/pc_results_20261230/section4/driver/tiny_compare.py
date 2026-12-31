#!/usr/bin/env python3
"""Self-test of s4.py on the small synthetic model against experiments/attention's own results.

usage: tiny_compare.py <s4 tiny work dir> <attention work dir> [--hardware]
Without --hardware: plan hashes vs results/stock.json and reference outputs vs results/software.json.
With --hardware: every s4 step record (run with --no-relocate) vs results/tiny.json and trim-hardware.json:
identical program image, input cache, logits, cache and cycle count.
"""
import json
import sys
from pathlib import Path

work, att = Path(sys.argv[1]), Path(sys.argv[2])
hardware = "--hardware" in sys.argv[3:]
res = att / "results"
stock = json.loads((res / "stock.json").read_text())
sw = json.loads((res / "software.json").read_text())
checked = 0
for b in (1, 16):
    for name in ("array", "stock_full"):
        plan = json.loads((work / "plan" / f"b{b}_{name}.json").read_text())
        mine = [plan["hashes"][k] for k in ("prefill_instrs", "decode_instrs", "shared_data")]
        assert mine == stock[str(b)], (b, name, "program hashes differ from the attention experiment's stock.json")
        checked += 1
print(checked, "plan hash sets equal the attention experiment's unmodified-program hashes")
names = {"b1_full": (1, "stock_full")}
for n in ("separate_full", "separate_live", "packed_full", "packed_live", "separate_skip_zero_full",
          "separate_skip_zero_live", "stock_full"):
    names[n] = (16, n)
checked = 0
for theirs, (b, mine) in names.items():
    ref = json.loads((work / f"ref_b{b}" / "reference.json").read_text())
    for row in sw["variants"][theirs]:
        t = ref["targets"][str(row["position"])]
        assert (t["logits_sha256"], t["kv_sha256"]) == (row["logits"], row["kv"]), (theirs, row["position"])
        assert t["tokens"] == row["layout"]["tokens"]
        if row["position"] == 62:
            assert ref["checkpoints"]["62"]["kv_sha256"] == row["input_kv"]
        checked += 1
print(checked, "reference outputs (HostRunner history) equal the attention experiment's software targets")
if not hardware:
    sys.exit()
hw = json.loads((res / "tiny.json").read_text())
assert hw["passed"]
trim = json.loads((res / "trim-hardware.json").read_text())
theirs_rows = {(n, r["position"]): r for n, rows in hw["variants"].items() for r in rows}
for r in trim:
    theirs_rows[("packed_trim", r["position"])] = r
names["packed_trim"] = (16, "packed_trim")
checked = 0
missing = []
for theirs, (b, mine) in names.items():
    steps = {}
    for f in sorted((work / "steps" / f"b{b}_{mine}").glob("block_*.json")):
        for s in json.loads(f.read_text())["steps"]:
            steps[s["position"]] = s
    for (n, pos), row in sorted(theirs_rows.items()):
        if n != theirs:
            continue
        if pos not in steps:
            missing.append((theirs, pos))
            continue
        s = steps[pos]
        h = s["hardware"]
        got = (s["program_sha256"], s["input_kv_sha256"], h["logits_sha256"], h["kv_sha256"], h["cycles"],
               h["retired_instructions"], h["pilot_rows_reported"], h["data_sha256"], s["tokens"],
               h["fetch_ar_stall_cycles"], h["sync_wait_cycles"])
        want = (row["program_sha256"], row["input_kv"], row["logits"], row["kv"], row["cycles"],
                row["retired_instructions"], row["marked_qk"], row["dram_sha256"], row["tokens"],
                row["fetch_ar_stall_cycles"], row["sync_wait_cycles"])
        assert got == want, (theirs, pos, got, want)
        assert h["dma"] == row["dma"] and h["systolic_phases"] == row["systolic_phases"], (theirs, pos, "counters")
        b = row["busy_cycles"]          # the attention experiment keeps the runner's raw busy counters
        assert h["busy_cycles"] == {"array": b["systolic"] - h["busy_cycles"]["vector"], "vector": h["busy_cycles"]["vector"],
                                    "helper": b["helper"], "sfu": b["sfu"]}, (theirs, pos, "busy")
        checked += 1
print(checked, "hardware step records equal the attention experiment's: program, input cache, logits, cache, cycles, counters")
print("not run by s4:", missing)
assert not missing
