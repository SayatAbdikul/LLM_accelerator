#!/usr/bin/env python3
"""Section 4: Markdown tables from the driver's summary, its difference records and the logits captures.

usage: 04n_report.py SUMMARY_DIR WORK_DIR CAPTURE_DIR > tables.md
  SUMMARY_DIR  output of "s4.py summary" (steps.csv, cross_schedule_checks.json)
  WORK_DIR     the driver's work folder (steps/<tag>/block_*.json, attempts/<attempt>/difference_p*.json or .json.gz)
  CAPTURE_DIR  section4/logits_capture (one folder per capture, each with analysis.json)
Nothing is measured here; this only arranges recorded values and forms sums and ratios of them.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

summary, work, captures = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = list(csv.DictReader(open(summary / "steps.csv")))
checks = json.loads((summary / "cross_schedule_checks.json").read_text())
INT = ("batch", "position", "cycles", "array_busy", "vector_busy", "helper_busy", "sfu_busy", "array_steps",
       "vector_dispatches", "retired_instructions", "dma_read_bytes", "dma_write_bytes", "dma_accepted_bytes",
       "fetch_ar_stall_cycles", "kv_bytes_changed", "marked_products", "gelu_words_differing", "gelu_max_fp16_units",
       "logit_words_differing", "logit_max_fp16_units", "top1_changed_rows", "cache_bytes_differing")
for r in rows:
    for k in INT:
        r[k] = int(r[k] or 0)
    for k in [k for k in r if k.startswith("sync_wait_")]:
        r[k] = int(r[k] or 0)
    r["hardware_seconds"] = float(r["hardware_seconds"])
    r["schedule"] = r["tag"].split("_", 1)[1]
ORDER = ["array", "stock_full", "vector", "separate_full", "separate_live", "packed_full", "packed_live",
         "separate_skip_zero_full", "separate_skip_zero_live", "packed_trim"]
NOTE = {
    "array": "stock program; runner without the vector unit",
    "stock_full": "stock program; pilot runner",
    "vector": "stock program with vector scores; runner with the vector unit",
    "separate_full": "primary: one product per head, full rows",
    "separate_live": "primary: one product per head, active rows",
    "packed_full": "primary: packed heads, full rows",
    "packed_live": "primary: packed heads, active rows",
    "separate_skip_zero_full": "separate heads, full rows, single-head clears skipped",
    "separate_skip_zero_live": "separate heads, active rows, single-head clears skipped",
    "packed_trim": "packed heads, active rows, clears shortened to the live rows",
}
PRIMARY = ["separate_full", "separate_live", "packed_full", "packed_live"]
# (what changes, schedule with the change, schedule without it)
PAIRS = [
    ("Packed heads instead of separate, full rows", "packed_full", "separate_full"),
    ("Packed heads instead of separate, active rows", "packed_live", "separate_live"),
    ("Active rows instead of full, separate heads", "separate_live", "separate_full"),
    ("Active rows instead of full, packed heads", "packed_live", "packed_full"),
    ("Value prefetch on (stock program) instead of off, packed heads, full rows", "stock_full", "packed_full"),
    ("Single-head clears skipped, separate heads, full rows", "separate_skip_zero_full", "separate_full"),
    ("Single-head clears skipped, separate heads, active rows", "separate_skip_zero_live", "separate_live"),
    ("Clears shortened to the live rows, packed heads, active rows", "packed_trim", "packed_live"),
    ("Vector scores instead of array scores, stock program", "vector", "array"),
    ("Pilot runner instead of the stock runner, same stock program", "stock_full", "array"),
]


def n(x):
    return f"{x:,}"


def table(header, lines):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for line in lines:
        print("| " + " | ".join(str(c) for c in line) + " |")
    print()


def difference_record(tag, position):
    """The difference record of one accepted step, found through the block record that names its attempt."""
    for f in sorted((work / "steps" / tag).glob("block_*.json")):
        block = json.loads(f.read_text())
        if position in block["block"]:
            path = work / "attempts" / block["attempt"] / f"difference_p{position}.json"
            packed = path.with_name(path.name + ".gz")  # the package keeps these records gzip-compressed
            if path.exists():
                return json.loads(path.read_text())
            return json.loads(gzip.decompress(packed.read_bytes())) if packed.exists() else None
    return None


for batch in sorted({r["batch"] for r in rows}):
    part = [r for r in rows if r["batch"] == batch]
    positions = sorted({r["position"] for r in part})
    by = {(r["schedule"], r["position"]): r for r in part}
    schedules = [s for s in ORDER if any(k[0] == s for k in by)] + sorted({k[0] for k in by} - set(ORDER))
    complete = [s for s in schedules if all((s, p) in by for p in positions)]

    def total(s, key="cycles", only=None):
        return sum(by[(s, p)][key] for p in (only or positions) if (s, p) in by)

    print(f"## Batch {batch}\n")
    print(f"### Cycles per step (batch {batch})\n")
    base = "array" if "array" in complete else None
    lines = []
    for s in schedules:
        cells = [n(by[(s, p)]["cycles"]) if (s, p) in by else "—" for p in positions]
        done = sum((s, p) in by for p in positions)
        ratio = f"{total(base) / total(s):.4f}" if base and s in complete else "—"
        lines.append([f"`{s}`", NOTE.get(s, ""), *cells, f"{n(total(s))} ({done} steps)", ratio])
    table(["Schedule", "What it is", *[f"p{p}" for p in positions], "Sum", "`array` sum ÷ this sum"], lines)

    if all(s in complete for s in PRIMARY):
        print(f"### The four primary schedules, {4 * len(positions)} steps (batch {batch})\n")
        sf, sl, pf, pl = (total(s) for s in PRIMARY)
        table(["Head products", "Full rows, cycles", "Active rows, cycles", "Full ÷ active"],
              [["separate", n(sf), n(sl), f"{sf / sl:.4f}"], ["packed", n(pf), n(pl), f"{pf / pl:.4f}"],
               ["separate ÷ packed", f"{sf / pf:.4f}", f"{sl / pl:.4f}", ""]])

    pairs = [(w, a, b) for w, a, b in PAIRS if any((a, p) in by and (b, p) in by for p in positions)]
    if pairs:
        print(f"### One change at a time (batch {batch})\n")
        print("Sums run over the positions both schedules completed. A ratio above 1 means the change saves cycles.\n")
        lines = []
        for what, a, b in pairs:
            common = [p for p in positions if (a, p) in by and (b, p) in by]
            decode = [p for p in common if p != 0]
            ta, tb = total(a, only=common), total(b, only=common)
            da, db = total(a, only=decode), total(b, only=decode)
            lines.append([what, f"`{a}`", f"`{b}`", len(common), n(ta), n(tb), f"{tb / ta:.4f}",
                          n(round((tb - ta) / len(common))), f"{db / da:.4f}" if decode else "—"])
        table(["Change", "With", "Without", "Steps", "Cycles with", "Cycles without", "Without ÷ with",
               "Cycles saved per step", "Without ÷ with, decode steps only"], lines)

    arrays = [s for s in complete if total(s, "vector_busy") == 0]
    if len(complete) > 1 and arrays:
        best = min(total(s) for s in arrays)
        fastest = [s for s in arrays if total(s) == best]
        prim = [s for s in PRIMARY if s in complete]
        best_primary = min(prim, key=total) if prim else None
        print(f"### Every complete schedule against the fastest array schedules (batch {batch})\n")
        print("Fastest schedule that uses no vector unit: " + ", ".join(f"`{s}`" for s in fastest)
              + f" ({n(best)} cycles over {len(positions)} steps)."
              + (f" Fastest of the four primary schedules: `{best_primary}` ({n(total(best_primary))} cycles)."
                 if best_primary else "") + "\n")
        lines = []
        for s in complete:
            lines.append([f"`{s}`", n(total(s)), f"{best / total(s):.4f}",
                          f"{total(best_primary) / total(s):.4f}" if best_primary else "—",
                          f"{batch * len(positions) / (total(s) * 30e-9):.3f}",
                          f"{batch * len(positions) / (total(s) * 40e-9):.3f}",
                          f"{total(s) * 30e-9 / len(positions):.3f}", f"{total(s) * 40e-9 / len(positions):.3f}"])
        table(["Schedule", "Cycles", "Fastest array schedule ÷ this", "Fastest primary ÷ this",
               "Tokens/s at 30 ns (assumed)", "Tokens/s at 40 ns (assumed)", "Mean step time at 30 ns, s",
               "Mean step time at 40 ns, s"], lines)

    print(f"### Activity, summed over each schedule's steps (batch {batch})\n")
    waits = sorted({k for r in part for k in r if k.startswith("sync_wait_")})
    lines = []
    for s in schedules:
        mine = [by[(s, p)] for p in positions if (s, p) in by]
        cyc = sum(r["cycles"] for r in mine)
        acc = sum(r["dma_accepted_bytes"] for r in mine)
        lines.append([f"`{s}`", len(mine), n(cyc), n(sum(r["array_busy"] for r in mine)),
                      n(sum(r["vector_busy"] for r in mine)), n(sum(r["vector_dispatches"] for r in mine)),
                      n(sum(r["sfu_busy"] for r in mine)), n(sum(r["retired_instructions"] for r in mine)),
                      n(sum(r["dma_read_bytes"] for r in mine)), n(sum(r["dma_write_bytes"] for r in mine)),
                      f"{acc / cyc:.3f}", f"{100 * acc / cyc / 16:.1f} %",
                      n(sum(r["fetch_ar_stall_cycles"] for r in mine)),
                      *[n(sum(r[w] for r in mine)) for w in waits], n(sum(r["kv_bytes_changed"] for r in mine)),
                      n(sum(r["marked_products"] for r in mine)),
                      f"{sum(r['hardware_seconds'] for r in mine):,.0f}"])
    table(["Schedule", "Steps", "Cycles", "Array busy cycles", "Vector busy cycles", "Vector dispatches",
           "SFU busy cycles", "Instructions retired", "DMA read bytes", "DMA write bytes", "Bytes moved per cycle",
           "Share of the 16-byte ceiling", "Instruction-fetch stall cycles",
           *[w.replace("sync_wait_", "SYNC wait cycles, ") for w in waits], "Cache bytes changed",
           "Products with a row mark", "Simulation wall time, s"], lines)

    print(f"### Agreement across schedules and with the software model (batch {batch})\n")
    lines = []
    for c in [c for c in checks if c["batch"] == batch]:
        p = c["position"]
        mine = [by[(s, p)] for s in schedules if (s, p) in by]

        def one(key):
            vals = sorted({r[key] for r in mine})
            return n(vals[0]) if len(vals) == 1 else "differs: " + ", ".join(n(v) for v in vals)
        k = len(c["schedules"])
        lines.append([p, k,
                      "yes" if c["logits_identical"] and c["kv_identical"] else "**NO**",
                      "yes" if c["input_cache_identical"] else "**NO**",
                      "yes" if c["software_outputs_identical"] else "**NO**",
                      "software history" if c["input_on_software_history"] else "previous hardware output",
                      f"{c['hardware_equals_plain_software_outputs']} of {k}",
                      one("gelu_words_differing"), one("gelu_max_fp16_units"), one("logit_words_differing"),
                      one("top1_changed_rows"), one("cache_bytes_differing")])
    table(["Position", "Schedules", "Hardware logits and cache identical across schedules", "Same input cache",
           "Software runs identical across schedules", "Input cache is",
           "Hardware logits and cache equal the plain software run", "GELU words differing",
           "Largest GELU difference, FP16 units", "Logit words differing", "Rows with another top-1 token",
           "Cache bytes differing"], lines)

    differing = sorted({r["position"] for r in part if r["logit_words_differing"] or r["cache_bytes_differing"]})
    if differing:
        print(f"### Steps whose logits or cache differ from the plain software run (batch {batch})\n")
        ref = "array" if "array" in schedules else schedules[0]
        print(f"Taken from the difference records of the `{ref}` schedule. In every one of these steps the software "
              "model with the hardware's GELU outputs substituted reproduced the hardware's whole data image. "
              "The fifth column passes over tensors that differ by no more than the GELU band of 3 FP16 units: "
              "at batch 1 those are unused buffer rows that still hold copies of GELU outputs.\n")
        lines = []
        for p in differing:
            d = difference_record(f"b{batch}_{ref}", p)
            if d is None:
                lines.append([p] + ["record not found"] * 11)
                continue
            g, lo, ca = d["companion"]["gelu"], d["outputs"]["logits"], d["outputs"]["cache"]
            after = next((t for t in d["scratch"]["tensors"]
                          if "gelu" not in t["name"] and t["max_fp16_units"] > d["gelu_band_fp16_units"]), None)
            hist = ", ".join(f"{k} unit{'s' if k != '1' else ''}: {n(v)}" for k, v in sorted(g["units_histogram"].items()))
            lines.append([p, "yes" if d["companion"]["equals_hardware_data"] and d["accepted"] else "**NO**",
                          f"{n(g['differing_words'])} of {n(g['live_words'])}", hist,
                          f"`{after['name']}`: {n(after['differing_words'])} words, largest {after['max_abs_difference']:.6g}"
                          if after else "none",
                          f"{lo['rows_with_differences']} of {lo['rows']}",
                          f"{n(lo['differing_words'])} of {n(lo['words'])}", f"{lo['max_abs_difference']:.6g}",
                          lo["max_fp16_units"], lo["top1_changed_rows"],
                          f"{n(ca['differing_bytes'])} of {n(ca['bytes'])}", ca["max_abs_integer_difference"]])
        table(["Position", "Companion run reproduces the hardware image", "GELU words differing",
               "By size of the GELU difference",
               "First tensor other than a GELU output that differs by more than the band, in allocation order",
               "Logit rows differing", "Logit words differing", "Largest logit difference",
               "Largest logit difference, FP16 units", "Rows with another top-1 token", "Cache bytes differing",
               "Largest cache difference, INT8 steps"], lines)

print("## Effect of the differences on the predicted tokens\n")
print("From the logits captures (`section4/logits_capture/<name>/analysis.json`): reruns of single blocks that keep "
      "the software and the hardware logits of every stored row. Targets are the next token of each stream.\n")
lines = []
for f in sorted(captures.glob("*/analysis.json")):
    a = json.loads(f.read_text())
    s = a["summary"]
    lines.append([f"`{f.parent.name}`", ", ".join(str(p["position"]) for p in a["positions"]), s["rows"],
                  s["rows_with_differing_logits"], s["top1_changed_rows"],
                  f"{s['largest_software_top1_margin_among_changed']:.6g}" if s["top1_changed_rows"] else "—",
                  f"{s['max_abs_logit_difference']:.6g}", f"{s['max_abs_log_probability_difference']:.4f}",
                  f"{s['mean_target_nll_software']:.6f}" if s.get("rows_with_target") else "—",
                  f"{s['mean_target_nll_hardware']:.6f}" if s.get("rows_with_target") else "—",
                  f"{s['max_abs_target_nll_difference']:.4f}" if s.get("rows_with_target") else "—",
                  f"{s['software_top1_equals_target']} / {s['hardware_top1_equals_target']}"
                  if s.get("rows_with_target") else "—"])
table(["Capture", "Positions", "Stored rows", "Rows with differing logits", "Rows with another top-1 token",
       "Largest software top-1 margin among those rows", "Largest logit difference",
       "Largest log-probability difference", "Mean target NLL, software", "Mean target NLL, hardware",
       "Largest per-row target NLL difference", "Top-1 equals target, software / hardware"], lines)
