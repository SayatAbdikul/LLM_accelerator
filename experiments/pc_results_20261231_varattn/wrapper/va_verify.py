#!/usr/bin/env python3
"""Independent comparison of the fixed and the variable-length vector attention schedule from what the runs left
behind: the driver's plan and step records, the simulator summaries, and the logits rows, complete caches and
instruction streams saved by va.py.  It uses neither the archived driver nor the compiler: only the standard
library and NumPy.  Hardware outputs of the two schedules are compared byte for byte, with no tolerance.

  va_verify.py --work WORK --archive-table section4/summary/steps.csv [--archive-records DIR] --out DIR

Writes OUT/comparison.json (every check, with the first differing value of any output that differs) and
OUT/steps.csv (one row per step and schedule).  Exit status 0 only if every check holds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zlib
from pathlib import Path

DRIVER_SHA256 = "09d3f7bcb743109fb6f5cff23ad2e68af12a85dfef99a24a88b8c2631b3f2ae6"


def sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")


def tiles_for(live_keys: int) -> int:
    """16-key tiles covering the live keys."""
    return (live_keys + 15) // 16


GPT2_CONTROLS = {            # historical controls named by the task; each is compared with what was measured
    "head_products": 2304, "vector_cycles_per_tile": 77, "fixed_vector_busy_cycles": 5_677_056,
    "fixed_decode_cycles_total": 334_183_023,
    "position_511": {"program_sha256": "6ec644e9fba8a85f9bfff762e749d3e58d3653b4abdcfb4c58a9b17fc6bc3e61",
                     "cycles": 43_172_550},
    "live_64": {"vector_busy_cycles": 709_632, "dma_read_bytes_saved": 134_184_960},
    "data_base": 3_577_312,
}
HOST_COLUMNS = ("software_seconds", "hardware_seconds")       # the only columns of the archived table not compared
HOST_FIELDS = {"attempt", "peak_rss_bytes", "compile_seconds", "seconds", "wall_time_s", "companion_seconds", "runner"}


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(set(a) | set(b)) for x in
                (differences(a[k], b[k], f"{path}/{k}") if k in a and k in b else [[f"{path}/{k}", a.get(k), b.get(k)]])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (p, q) in enumerate(zip(a, b)) for x in differences(p, q, f"{path}/{i}")]
    return [] if a == b else [[path, a, b]]


def results_only(value):
    if isinstance(value, dict):
        return {k: results_only(v) for k, v in value.items() if k not in HOST_FIELDS}
    return [results_only(v) for v in value] if isinstance(value, list) else value


def first_byte_difference(a, b, item=1):
    """First differing element of two byte strings, as (element index, value a, value b), or None."""
    import numpy as np
    if len(a) != len(b):
        return {"lengths": [len(a), len(b)]}
    kind = {1: np.uint8, 2: "<u2"}[item]
    x, y = np.frombuffer(a, kind), np.frombuffer(b, kind)
    idx = np.flatnonzero(x != y)
    if not idx.size:
        return None
    i = int(idx[0])
    return {"differing_elements": int(idx.size), "element_bytes": item, "first_index": i,
            "first_values": [int(x[i]), int(y[i])], "last_index": int(idx[-1])}


def main(argv=None):
    import numpy as np
    p = argparse.ArgumentParser(prog="va_verify.py")
    p.add_argument("--work", required=True), p.add_argument("--out", required=True)
    p.add_argument("--archive-table", required=True, help="section4/summary/steps.csv of the archived run")
    p.add_argument("--archive-records", help="section4/records of the full archived package, when available")
    p.add_argument("--fixed", default="vector"), p.add_argument("--variable", default="variable")
    p.add_argument("--stock", default="array@on", help="schedule with the stock program")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--memory", help="simulator peak memory per step, measured outside the wrapper (JSON by tag and position)")
    a = p.parse_args(argv)
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    batch = a.batch
    memory = load(a.memory) if a.memory else {}
    tags = {"fixed": f"b{batch}_{a.fixed}", "variable": f"b{batch}_{a.variable}", "stock": f"b{batch}_{a.stock}"}
    plans = {k: load(work / "plan" / f"{tags[k].split('@')[0]}.json") for k in tags}
    ref = load(work / f"ref_b{batch}" / "reference.json")
    bases = load(work / "plan" / "bases.json")
    table = load(work / "plan" / f"sites_b{batch}_variable.json")
    gpt2 = plans["fixed"]["model"] == "gpt2"
    controls = GPT2_CONTROLS if gpt2 else None
    window = plans["fixed"]["window"]
    full_tiles = tiles_for(window)
    products = plans["fixed"]["vector_products_expected"]
    failures, result = [], {"schedules": tags, "model": plans["fixed"]["model"], "batch": batch, "window": window}

    checks = []

    def check(ok, name, detail=None):
        checks.append({"check": name, "passed": bool(ok)})
        if not ok:
            failures.append({"check": name, "detail": detail})
        return bool(ok)

    # ---- plans: the same weights, prefill, layout and addresses; distinct records
    pf, pv, ps = plans["fixed"], plans["variable"], plans["stock"]
    same = ["window", "batch", "model", "data_base", "prefill_bytes", "decode_bytes", "shared_data_bytes",
            "kv_cache_bytes", "logits_row_bytes", "prefill_store_rows", "image_bytes", "resolved_scales_sha256",
            "resolved_scale_count", "model_identity", "vector_products_expected", "vector_products_in_decode",
            "vector_fallback", "expected", "scan", "qkt_selection"]
    plan_diff = [x for k in same for x in differences(pf.get(k), pv.get(k), k)]
    result["plans"] = {
        "fixed_options": pf["wrapper"]["compiler_options"], "variable_options": pv["wrapper"]["compiler_options"],
        "stock_options": ps["wrapper"]["compiler_options"],
        "variable_event": pv["wrapper"]["variable_attention_events"]["decode"],
        "fixed_events": pf["wrapper"]["variable_attention_events"]["decode"],
        "hashes": {k: plans[k]["hashes"] for k in plans},
        "prefill_program_identical": pf["hashes"]["prefill_instrs"] == pv["hashes"]["prefill_instrs"],
        "decode_template_identical": pf["hashes"]["decode_instrs"] == pv["hashes"]["decode_instrs"],
        "weights_identical": pf["hashes"]["shared_data"] == pv["hashes"]["shared_data"] == ps["hashes"]["shared_data"],
        "vector_products": {k: plans[k].get("vector_products_in_decode") for k in ("fixed", "variable")},
        "head_products": products, "attention_sites": len(table["sites"]),
        "sites_by_role": {r: sum(1 for s in table["sites"] if s[1] == r) for r in sorted({s[1] for s in table["sites"]})},
        "differences_between_fixed_and_variable_plan": plan_diff,
        "data_base_default": {k: plans[k]["data_base"] for k in plans}, "data_base_used": bases[f"b{batch}"],
        "bases_record": bases,
    }
    check(pf["wrapper"]["compiler_options"]["qkt_vector"] is True
          and pf["wrapper"]["compiler_options"]["variable_attention"] is False, "fixed schedule options")
    check(pv["wrapper"]["compiler_options"]["qkt_vector"] is True
          and pv["wrapper"]["compiler_options"]["variable_attention"] is True, "variable schedule options")
    check(len(result["plans"]["variable_event"]) == 1 and result["plans"]["variable_event"][0]["enabled"] is True
          and not result["plans"]["fixed_events"], "compiler event")
    check(pf["vector_products_in_decode"] == pv["vector_products_in_decode"] == products
          and not pf["vector_fallback"] and not pv["vector_fallback"], "every decode product on the vector unit")
    check(not plan_diff, "fixed and variable plans equal apart from the instruction templates", plan_diff[:5])
    check(result["plans"]["weights_identical"] and result["plans"]["prefill_program_identical"], "weights and prefill program identical across the plans")
    check(ref["hashes"]["shared_data"] == pf["hashes"]["shared_data"] and ref.get("complete") is True
          and ref.get("negative_control_changed_logits") is True and ref["model_identity"] == pf["model_identity"],
          "software history: complete, negative control, same model and weights")
    # The history is the stock array program's: the stock plan compiled here must be that program.
    check(ref["hashes"] == ps["hashes"] and ref["window"] == window and ref["kv_cache_bytes"] == pf["kv_cache_bytes"],
          "software history made with the stock program compiled here",
          [ref["hashes"], ps["hashes"]])
    result["software_history"] = {"stock_program_identical_to_this_tree": ref["hashes"] == ps["hashes"],
                                  "complete": ref.get("complete"), "negative_control_changed_logits":
                                  ref.get("negative_control_changed_logits"), "model_identity": ref["model_identity"],
                                  "checkpoints": {k: v["kv_sha256"] for k, v in ref["checkpoints"].items()}}
    defaults = bases.get("defaults", {}).get(f"b{batch}", {})
    check(bases[f"b{batch}"] == max(defaults.values()) and defaults.get("vector") == pf["data_base"]
          and defaults.get("array") == ps["data_base"] and pv["data_base"] <= bases[f"b{batch}"],
          "data address record: largest default of the original plans, covers every schedule", {"bases": bases, "plans": result["plans"]["data_base_default"]})
    if controls:
        check(bases[f"b{batch}"] == controls["data_base"] and len(defaults) == 10 and products == controls["head_products"],
              "original data address 3577312 from the ten original batch-16 plans")

    # ---- step records
    steps, blocks = {}, {}
    for key, tag in tags.items():
        for f in sorted((work / "steps" / tag).glob("block_*.json")):
            blk = load(f)
            check(blk["passed"] is True and blk["driver_sha256"] == DRIVER_SHA256, f"{tag} {f.name}: passed flag set, written by the archived driver")
            blocks[(key, blk["block"][0])] = blk
            for i, s in enumerate(blk["steps"]):
                obs = load(work / "observed" / tag / f"p{s['position']}.json")
                run = load(work / "attempts" / blk["attempt"] / f"runner_p{s['position']}.json")
                steps[(key, s["position"])] = {"record": s, "observed": obs, "runner": run, "block": blk["block"],
                                               "index": i, "python_peak_rss_bytes": blk["peak_rss_bytes"]}
    positions = sorted({p for (k, p) in steps if k == "fixed"})
    spec_blocks = sorted({tuple(v["block"]) for (k, _), v in steps.items() if k == "fixed"})
    result["positions"] = positions
    check(sorted(p for (k, p) in steps if k == "variable") == positions, "the two schedules cover the same positions")
    decode = [p for p in positions if p > 0]
    if controls:
        check(positions == [0, 1, 2, 62, 63, 254, 255, 510, 511], "nine positions per vector schedule", positions)
    runners = {v["record"]["runner"]["sha256"] for v in steps.values()}
    result["runner"] = {"sha256": sorted(runners),
                        "parameters": next(iter(steps.values()))["record"]["runner"]["parameters"]}
    check(len(runners) == 1, "one runner for every step", sorted(runners))
    check(all(v["record"]["runner"]["parameters"].get("GEMV_ENABLE") == "1'b1"
              and v["runner"]["configuration"] == {"sfu_synth_mode": 1, "helper_synth_mode": 1, "fetch_buffer_enabled": True}
              for v in steps.values()), "runner configuration: vector unit explicit, synthesizable helper and SFU, fetch buffer")

    # ---- every step on its own: halt, no fault, finite logits, records agree with the stored outputs
    stored = {}
    for (key, position), v in sorted(steps.items()):
        s, o, r, h = v["record"], v["observed"], v["runner"], v["record"]["hardware"]
        tag = tags[key]
        check(s["passed"] is True, f"{tag} p{position} passed flag")
        check(r["status"] == "halted" and r["done"] is True and r["fault"] is False and r["fault_code"] == 0
              and r["timeout"] is False and not r["violations"] and not r["forbidden_overlap_violation"]
              and r["parse_error"] is None, f"{tag} p{position} halted without fault")
        logits = (work / "observed" / tag / f"p{position}.logits.bin").read_bytes()
        kv = zlib.decompress((work / "observed" / tag / f"p{position}.kv.z").read_bytes())
        code = zlib.decompress((work / "observed" / tag / f"p{position}.code.z").read_bytes())
        rows = s["stored_rows"]
        check(sha(logits) == h["logits_sha256"] == o["logits_sha256"] and sha(kv) == h["kv_sha256"] == o["kv_sha256"]
              and o["data_sha256"] == h["data_sha256"] and o["program_sha256"] == s["program_sha256"] == r["program_sha256"]
              and sha(code) == o["instruction_sha256"],
              f"{tag} p{position}: stored outputs are the ones the driver recorded")
        words = np.frombuffer(logits, "<f2")
        check(len(kv) == pf["kv_cache_bytes"] and words.size * 2 == len(logits) and words.size % rows == 0
              and rows == (batch if position else pf["prefill_store_rows"]),
              f"{tag} p{position}: output sizes", [len(kv), len(logits), rows])
        check(bool(np.isfinite(words).all()) and o["logits_all_finite"], f"{tag} p{position}: finite logits")
        check(o["weights_region_equals_compiled_weights"] and o["weights_region_sha256"] == s["weights_sha256"]
              == pf["hashes"]["shared_data"], f"{tag} p{position}: weights unchanged by the run")
        check(s["data_base"] == bases[f"b{batch}"] and s["default_data_base"] == plans[key]["data_base"],
              f"{tag} p{position}: data address")
        check(s["tokens"] == ref["targets"][str(position)]["tokens"], f"{tag} p{position}: tokens")
        stored[(key, position)] = (logits, kv, code)
        v["logit_rows"], v["vocab"] = rows, words.size // rows

    # ---- cache continuity inside each schedule
    continuity = []
    for (key, start), blk in sorted(blocks.items()):
        prev = None
        for s in blk["steps"]:
            if prev is None:
                want = "empty" if start == 0 else ref["checkpoints"][str(start)]["kv_sha256"]
                source = "empty" if start == 0 else f"software checkpoint after {start} tokens"
            else:
                want, source = prev["hardware"]["kv_sha256"], f"this schedule's own hardware output of position {prev['position']}"
            ok = s["input_kv_sha256"] == want and s["input_kv_source"] == source
            continuity.append({"schedule": tags[key], "position": s["position"], "input_kv_sha256": s["input_kv_sha256"],
                               "source": s["input_kv_source"], "as_required": ok})
            check(ok, f"{tags[key]} p{s['position']}: input cache", [s["input_kv_sha256"], want])
            prev = s
    result["cache_continuity"] = continuity

    # ---- fixed against variable, byte for byte, at every position
    compared = []
    site_pcs = {s[0] for s in table["sites"]}
    for position in positions:
        f, v = steps[("fixed", position)], steps[("variable", position)]
        (fl, fk, fc), (vl, vk, vc) = stored[("fixed", position)], stored[("variable", position)]
        fs, vs, fh, vh = f["record"], v["record"], f["record"]["hardware"], v["record"]["hardware"]
        live, tiles = position + 1, tiles_for(position + 1)
        row = {"position": position, "stream": fs["stream"], "live_keys": live if position else None,
               "tiles": tiles if position else None,
               "logit_rows_compared": f["logit_rows"], "logit_words_compared": len(fl) // 2,
               "cache_bytes_compared": len(fk),
               "logits_identical": fl == vl, "cache_identical": fk == vk,
               "logits_sha256": [fh["logits_sha256"], vh["logits_sha256"]],
               "kv_sha256": [fh["kv_sha256"], vh["kv_sha256"]],
               "whole_data_image_identical": fh["data_sha256"] == vh["data_sha256"],
               "input_cache_identical": fs["input_kv_sha256"] == vs["input_kv_sha256"],
               "input_source_identical": fs["input_kv_source"] == vs["input_kv_source"],
               "tokens_identical": fs["tokens"] == vs["tokens"],
               "weights_identical": fs["weights_sha256"] == vs["weights_sha256"],
               "software_outputs_identical": (fs["software"]["logits_sha256"], fs["software"]["kv_sha256"]) ==
                                             (vs["software"]["logits_sha256"], vs["software"]["kv_sha256"]),
               "software_image_identical": fs["software"]["data_sha256"] == vs["software"]["data_sha256"],
               "program_identical": fs["program_sha256"] == vs["program_sha256"],
               "input_on_software_history": [fs["input_equals_reference_history"], vs["input_equals_reference_history"]],
               "software_equals_history": [fs["software_equals_reference_history"], vs["software_equals_reference_history"]],
               "hardware_against_plain_software": [fh["reference_comparison"], vh["reference_comparison"]]}
        if not row["logits_identical"]:
            d = first_byte_difference(fl, vl, 2)
            if "first_index" in d:
                d["row"], d["column"] = divmod(d["first_index"], f["vocab"])
            row["first_logit_difference"] = d
        if not row["cache_identical"]:
            row["first_cache_difference"] = first_byte_difference(fk, vk)
        for name in ("logits_identical", "cache_identical", "input_cache_identical", "input_source_identical",
                     "tokens_identical", "weights_identical", "software_outputs_identical"):
            check(row[name], f"p{position}: {name}", {k: row[k] for k in row if k.startswith("first_")} or None)
        # instruction streams: which words differ, and are they all resizable sites at the width the live keys need
        if position and len(fc) == len(vc):
            xa, xb = np.frombuffer(fc, np.uint8).reshape(-1, 8), np.frombuffer(vc, np.uint8).reshape(-1, 8)
            pcs = set(np.flatnonzero((xa != xb).any(axis=1)).tolist())
            wf, wv = f["observed"].get("widths"), v["observed"].get("widths")
            row["instruction_words"] = len(fc) // 8
            row["instruction_words_differing"] = len(pcs)
            row["differing_words_all_at_attention_sites"] = pcs <= site_pcs
            if wf and wv:
                row["fixed_sites_equal_template"] = wf["every_site_equals_template"]
                row["variable_sites_at_width_for_live_keys"] = wv["every_site_at_width_for_live_keys"]
                row["variable_sites_differing_from_template"] = wv["sites_differing_from_template"]
                row["variable_runtime_values"] = {r: x["runtime_values"] for r, x in wv["by_role"].items()}
                row["fixed_runtime_values"] = {r: x["runtime_values"] for r, x in wf["by_role"].items()}
                row["load_bytes_saved_by_width"] = wv["load_bytes_saved_against_template"]
                check(wf["every_site_equals_template"], f"p{position}: fixed schedule ran at full width")
                check(wv["every_site_at_width_for_live_keys"], f"p{position}: variable schedule width", wv["by_role"])
                check(len(pcs) == wv["sites_differing_from_template"] and pcs <= site_pcs,
                      f"p{position}: instruction words differing between the schedules")
                check((tiles == full_tiles) == (len(pcs) == 0) == row["program_identical"],
                      f"p{position}: programs identical exactly when the live keys fill the window")
            else:
                check(False, f"p{position}: runtime widths were not read")
        elif position == 0:
            check(row["program_identical"], "prefill programs identical")
        # counters
        row["cycles"] = [fh["cycles"], vh["cycles"]]
        row["cycles_saved"] = fh["cycles"] - vh["cycles"]
        row["fixed_to_variable_cycle_ratio"] = fh["cycles"] / vh["cycles"]
        row["cycle_reduction_percent"] = 100.0 * (fh["cycles"] - vh["cycles"]) / fh["cycles"]
        row["vector_dispatches"] = [fh["vector_dispatches"], vh["vector_dispatches"]]
        row["vector_busy_cycles"] = [fh["busy_cycles"]["vector"], vh["busy_cycles"]["vector"]]
        row["dma_read_bytes"] = [fh["dma"]["read_bytes"], vh["dma"]["read_bytes"]]
        row["dma_read_bytes_saved"] = fh["dma"]["read_bytes"] - vh["dma"]["read_bytes"]
        row["dma_write_bytes"] = [fh["dma"]["write_bytes"], vh["dma"]["write_bytes"]]
        counters = differences(results_only({k: x for k, x in fh.items() if k not in ("data_sha256", "difference_from_software")}),
                               results_only({k: x for k, x in vh.items() if k not in ("data_sha256", "difference_from_software")}))
        row["deterministic_counters_identical"] = not counters
        row["counters_differing"] = sorted({d[0].split("/")[1] for d in counters})
        if position:
            check(fh["vector_dispatches"] == vh["vector_dispatches"] == products, f"p{position}: vector dispatches",
                  row["vector_dispatches"])
            check(vh["busy_cycles"]["vector"] * full_tiles == fh["busy_cycles"]["vector"] * tiles,
                  f"p{position}: variable vector busy cycles proportional to the tiles", row["vector_busy_cycles"])
            check(row["dma_read_bytes_saved"] == row.get("load_bytes_saved_by_width"),
                  f"p{position}: DMA read bytes saved equal the shortened loads",
                  [row["dma_read_bytes_saved"], row.get("load_bytes_saved_by_width")])
            if tiles == full_tiles:
                check(not counters, f"p{position}: counters identical at the full window", counters[:5])
            if controls:
                want = products * controls["vector_cycles_per_tile"] * tiles
                row["variable_vector_busy_expected"] = want
                check(fh["busy_cycles"]["vector"] == controls["fixed_vector_busy_cycles"],
                      f"p{position}: fixed vector busy cycles", fh["busy_cycles"]["vector"])
                check(vh["busy_cycles"]["vector"] == want, f"p{position}: variable vector busy cycles",
                      [vh["busy_cycles"]["vector"], want])
        else:
            check(fh["vector_dispatches"] == vh["vector_dispatches"] == 0 and not counters, "prefill: no vector work, same counters")
        compared.append(row)
    result["fixed_against_variable"] = compared

    # ---- the stock program wherever a hardware input is off the software history
    stock = []
    off = [p for p in positions if not all(steps[(k, p)]["record"]["input_equals_reference_history"] for k in ("fixed", "variable"))]
    result["positions_off_software_history"] = off
    for position in sorted(p for (k, p) in steps if k == "stock"):
        s, f = steps[("stock", position)], steps[("fixed", position)]
        (sl, sk, _), (fl, fk, _) = stored[("stock", position)], stored[("fixed", position)]
        row = {"position": position, "logits_identical_to_fixed": sl == fl, "cache_identical_to_fixed": sk == fk,
               "input_cache_identical": s["record"]["input_kv_sha256"] == f["record"]["input_kv_sha256"],
               "software_outputs_identical": (s["record"]["software"]["logits_sha256"], s["record"]["software"]["kv_sha256"])
               == (f["record"]["software"]["logits_sha256"], f["record"]["software"]["kv_sha256"]),
               "cycles": s["record"]["hardware"]["cycles"], "vector_dispatches": s["record"]["hardware"]["vector_dispatches"],
               "runner_role": s["record"]["runner_role"]}
        for name in ("logits_identical_to_fixed", "cache_identical_to_fixed", "input_cache_identical", "software_outputs_identical"):
            check(row[name], f"stock p{position}: {name}")
        check(row["vector_dispatches"] == 0, f"stock p{position}: no vector work")
        stock.append(row)
    result["stock_program"] = stock
    check(set(off) <= {r["position"] for r in stock}, "a stock record for every position off the software history", off)

    # ---- the fixed control against the archived table and records
    with open(a.archive_table, newline="") as handle:
        old = {(r["tag"], int(r["position"])): r for r in csv.DictReader(handle)}
    summary_csv = work / "summary" / "steps.csv"
    archive = {"table_sha256": sha_file(a.archive_table)}
    if not controls:
        archive["table_comparison"] = "not applicable: the archived table is of trained GPT-2 124M"
    elif summary_csv.is_file():
        with open(summary_csv, newline="") as handle:
            new = {(r["tag"], int(r["position"])): r for r in csv.DictReader(handle)}
        d = {"fixed": [], "stock": []}
        for key, old_tag in (("fixed", f"b{batch}_vector"), ("stock", f"b{batch}_array")):
            for position in sorted(p for (k, p) in steps if k == key):
                o, n = old.get((old_tag, position)), new.get((tags[key], position))
                if o is None or n is None:
                    d[key].append([f"{old_tag}/p{position}", o is not None, n is not None])
                    continue
                skip = set(HOST_COLUMNS) | {"tag"} | ({"runner_role"} if key == "stock" else set())
                d[key] += [[f"{old_tag}/p{position}/{c}", x, n.get(c, "0")] for c, x in o.items()
                           if c not in skip and x != n.get(c, "0")]
        outputs = ("program_sha256", "logits_sha256", "kv_sha256", "input_kv_source")
        archive["fixed_rows_compared"] = sum(1 for (k, p) in steps if k == "fixed")
        archive["fixed_columns_compared"] = len(next(iter(old.values()))) - len(HOST_COLUMNS) - 1
        archive["fixed_table_differences"] = d["fixed"]
        archive["columns_not_compared"] = sorted(HOST_COLUMNS) + ["tag"]
        check(not d["fixed"], "fixed control equals the archived table", d["fixed"][:5])
        # The archived stock rows ran on the runner built without the vector unit; here the stock program ran on
        # the vector-capable runner.  Its program and outputs must be the archived ones; counters are reported.
        archive["stock_rows_compared"] = sum(1 for (k, p) in steps if k == "stock")
        archive["stock_table_differences"] = d["stock"]
        archive["stock_outputs_equal_archived"] = not any(x[0].rsplit("/", 1)[-1] in outputs or len(x[0].split("/")) < 3
                                                          for x in d["stock"])
        check(archive["stock_outputs_equal_archived"], "stock program and outputs equal the archived rows", d["stock"][:5])
    else:
        check(False, "the driver's summary table is present")
    if a.archive_records and controls:
        rec = Path(a.archive_records)
        d = {}
        for key, old_tag in (("fixed", f"b{batch}_vector"), ("stock", f"b{batch}_array")):
            for (k, start), blk in sorted(blocks.items()):
                f = rec / "steps" / old_tag / f"block_{start}.json"
                if k != key or not f.is_file():
                    continue
                o, n = results_only(load(f)), results_only(blk)
                for x in (o, n):
                    x.pop("variant", None)
                    for s in x["steps"]:
                        for name in ("variant", "runner_role") if key == "stock" else ():
                            s.pop(name, None)
                d[f"{old_tag}/block_{start}"] = differences(o, n)
        archive["block_records_compared"] = sorted(d)
        archive["block_record_differences"] = {k: x[:20] for k, x in d.items() if x}
        archive["block_record_fields_left_out"] = sorted(HOST_FIELDS)
        check(not any(x for k, x in d.items() if k.startswith(f"b{batch}_vector/")),
              "block records of the fixed control equal the archived records", archive["block_record_differences"])
        for name in ("b16_vector", "b16_array"):
            f = rec / "plan" / f"{name}.json"
            if f.is_file() and batch == 16:
                o, n = load(f), plans["fixed" if name.endswith("vector") else "stock"]
                keys = ("hashes", "data_base", "decode_bytes", "image_bytes", "scan", "resolved_scales_sha256", "window")
                dd = [x for k in keys for x in differences(o.get(k), n.get(k), k)]
                archive[f"plan_{name}_equals_archived"] = not dd
                check(not dd, f"plan {name} equals the archived plan", dd[:5])
        f = rec / f"ref_b{batch}" / "reference.json"
        if f.is_file():
            o = load(f)
            dd = [x for k in ("hashes", "checkpoints", "kv_cache_bytes", "window", "model_identity")
                  for x in differences(o.get(k), ref.get(k), k)]

            def outputs(targets):
                return {q: {k: x.get(k) for k in ("logits_sha256", "kv_sha256", "tokens", "argmax")} for q, x in targets.items()}
            dd += differences(outputs(o["targets"]), outputs(ref["targets"]), "targets")
            archive["software_history_equals_archived"] = not dd
            check(not dd, "software history equals the archived record", dd[:5])
    fixed_decode = sum(steps[("fixed", p)]["record"]["hardware"]["cycles"] for p in decode)
    variable_decode = sum(steps[("variable", p)]["record"]["hardware"]["cycles"] for p in decode)
    archived_decode = sum(int(old[(f"b{batch}_vector", p)]["cycles"]) for p in decode if (f"b{batch}_vector", p) in old)
    archive["archived_fixed_decode_cycles_total"] = archived_decode
    result["archived_control"] = archive
    by_position = {r["position"]: r for r in compared}
    if controls and check(("fixed", 511) in steps, "position 511 was run"):
        last = steps[("fixed", 511)]["record"]
        got = {"program_sha256": last["program_sha256"], "cycles": last["hardware"]["cycles"]}
        result["position_511_fixed"] = {"got": got, "expected": controls["position_511"]}
        check(got == controls["position_511"], "position 511 of the fixed control: stated program hash and cycles", got)
    if controls:
        check(fixed_decode == archived_decode == controls["fixed_decode_cycles_total"], "fixed decode cycle total equals the archived and the stated total",
              [fixed_decode, archived_decode, controls["fixed_decode_cycles_total"]])
    if controls and check(63 in by_position, "position 63 was run"):
        r63 = by_position[63]
        result["live_64"] = {"vector_busy_cycles": r63["vector_busy_cycles"], "dma_read_bytes": r63["dma_read_bytes"],
                             "dma_read_bytes_saved": r63["dma_read_bytes_saved"], "expected": controls["live_64"],
                             "cycles": r63["cycles"], "cycle_reduction_percent": r63["cycle_reduction_percent"],
                             "fixed_to_variable_cycle_ratio": r63["fixed_to_variable_cycle_ratio"]}
        check(r63["vector_busy_cycles"][1] == controls["live_64"]["vector_busy_cycles"]
              and r63["dma_read_bytes_saved"] == controls["live_64"]["dma_read_bytes_saved"], "64 live keys: stated vector busy cycles and DMA read bytes saved", result["live_64"])
    if controls:
        for position in (510, 511):
            r = by_position.get(position)
            check(r is not None and r["program_identical"] and r["deterministic_counters_identical"],
                  f"p{position}: identical programs and counters at the full window", r and r["counters_differing"])

    # ---- totals over the decode steps only (no prefill, no stock rows)
    result["decode_totals"] = {
        "positions": decode, "steps": len(decode), "tokens": batch * len(decode),
        "fixed_cycles": fixed_decode, "variable_cycles": variable_decode,
        "cycles_saved": fixed_decode - variable_decode,
        "aggregate_speedup_fixed_over_variable": fixed_decode / variable_decode,
        "aggregate_cycle_reduction_percent": 100.0 * (fixed_decode - variable_decode) / fixed_decode,
        "fixed_cycles_per_token": fixed_decode / (batch * len(decode)),
        "variable_cycles_per_token": variable_decode / (batch * len(decode)),
        "simulator_wall_seconds": {k: sum(steps[(k, p)]["record"]["hardware"]["wall_time_s"] for p in decode)
                                   for k in ("fixed", "variable")},
        "simulator_user_seconds": {k: sum(steps[(k, p)]["observed"]["simulator"]["user_seconds"] for p in decode)
                                   for k in ("fixed", "variable")},
        "note": "chip cycles are deterministic counters of the simulated design; wall and CPU seconds are this "
                "host's simulator speed and say nothing about the chip",
    }
    if controls:
        check(len(decode) == 8, "eight decode steps", decode)

    # ---- per-step table
    waits = sorted({k for v in steps.values() for k in v["record"]["hardware"]["sync_wait_cycles"]})
    fields = ["schedule", "tag", "block_start", "position", "stream", "live_keys", "tiles", "cycles", "cycles_per_token",
              "fixed_cycles", "fixed_to_variable_cycle_ratio", "cycle_reduction_percent",
              "array_busy", "vector_busy", "sfu_busy", "helper_busy", "vector_dispatches", "retired_instructions",
              "dma_read_bytes", "dma_write_bytes", *["sync_wait_" + k for k in waits], "fetch_ar_stall_cycles",
              "simulator_wall_seconds", "simulator_user_seconds", "simulator_peak_rss_bytes",
              "simulator_peak_rss_source", "driver_python_peak_rss_bytes_block", "software_seconds", "program_sha256", "logits_sha256", "kv_sha256",
              "data_sha256", "input_kv_sha256", "input_kv_source", "input_on_software_history",
              "hw_image_equals_plain_software", "hw_logits_equal_plain_software", "hw_cache_equals_plain_software",
              "gelu_words_differing", "gelu_max_fp16_units", "logit_words_differing", "logit_max_fp16_units",
              "top1_changed_rows", "cache_bytes_differing"]
    table_rows = []
    for key in ("fixed", "variable", "stock"):
        for position in sorted(p for (k, p) in steps if k == key):
            v = steps[(key, position)]
            s, h, o = v["record"], v["record"]["hardware"], v["observed"]
            d = h.get("difference_from_software") or {}
            fixed_cycles = steps[("fixed", position)]["record"]["hardware"]["cycles"]
            row = {"schedule": key, "tag": tags[key], "block_start": v["block"][0], "position": position,
                   "stream": s["stream"], "live_keys": position + 1 if position else "",
                   "tiles": tiles_for(position + 1) if position else "", "cycles": h["cycles"],
                   "cycles_per_token": round(h["cycles"] / batch, 3), "fixed_cycles": fixed_cycles,
                   "fixed_to_variable_cycle_ratio": round(fixed_cycles / h["cycles"], 6) if key == "variable" else "",
                   "cycle_reduction_percent": round(100.0 * (fixed_cycles - h["cycles"]) / fixed_cycles, 4) if key == "variable" else "",
                   "array_busy": h["busy_cycles"]["array"], "vector_busy": h["busy_cycles"]["vector"],
                   "sfu_busy": h["busy_cycles"]["sfu"], "helper_busy": h["busy_cycles"]["helper"],
                   "vector_dispatches": h["vector_dispatches"], "retired_instructions": h["retired_instructions"],
                   "dma_read_bytes": h["dma"]["read_bytes"], "dma_write_bytes": h["dma"]["write_bytes"],
                   **{"sync_wait_" + k: h["sync_wait_cycles"].get(k, 0) for k in waits},
                   "fetch_ar_stall_cycles": h["fetch_ar_stall_cycles"],
                   "simulator_wall_seconds": round(h["wall_time_s"], 1),
                   "simulator_user_seconds": round(o["simulator"]["user_seconds"], 1),
                   # Not the wrapper's ru_maxrss of the child: on Linux that figure also carries the resident
                   # size of the forking driver at the exec, so it overstates the simulator several times over.
                   "simulator_peak_rss_bytes": memory.get(tags[key], {}).get(str(position), {}).get("bytes", ""),
                   "simulator_peak_rss_source": memory.get(tags[key], {}).get(str(position), {}).get("source", "not measured"),
                   "driver_python_peak_rss_bytes_block": v["python_peak_rss_bytes"],
                   "software_seconds": round(s["software"]["seconds"], 1), "program_sha256": s["program_sha256"],
                   "logits_sha256": h["logits_sha256"], "kv_sha256": h["kv_sha256"], "data_sha256": h["data_sha256"],
                   "input_kv_sha256": s["input_kv_sha256"], "input_kv_source": s["input_kv_source"],
                   "input_on_software_history": s["input_equals_reference_history"],
                   "hw_image_equals_plain_software": h["equals_software_data"],
                   "hw_logits_equal_plain_software": h["equals_software_logits"],
                   "hw_cache_equals_plain_software": h["equals_software_cache"],
                   "gelu_words_differing": d.get("gelu", {}).get("differing_words", 0),
                   "gelu_max_fp16_units": d.get("gelu", {}).get("max_fp16_units", 0),
                   "logit_words_differing": d.get("logits", {}).get("differing_words", 0),
                   "logit_max_fp16_units": d.get("logits", {}).get("max_fp16_units", 0),
                   "top1_changed_rows": d.get("logits", {}).get("top1_changed_rows", 0),
                   "cache_bytes_differing": d.get("cache", {}).get("differing_bytes", 0)}
            table_rows.append(row)
    with open(out / "steps.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)
    # The GELU-band diagnostic of each hardware run against the plain software run of its own program, kept apart
    # from the schedule comparison: no band applies between the two hardware schedules.
    result["plain_software_differences"] = [
        {"schedule": tags[k], "position": p, "comparison": v["record"]["hardware"]["reference_comparison"],
         "difference": v["record"]["hardware"].get("difference_from_software")}
        for (k, p), v in sorted(steps.items()) if not v["record"]["hardware"]["equals_software_data"]]
    result["blocks_run"] = [list(b) for b in spec_blocks]
    result["simulator_memory"] = {
        "note": "peak resident memory of the simulator process, measured outside the wrapper; the wrapper's own "
                "ru_maxrss figure in records/observed is not used (it includes the forking driver's memory)",
        "by_schedule_and_position": {tags[k]: memory.get(tags[k], {}) for k in tags}}
    result["checks_run"] = len(checks)
    result["checks_failed"] = len(failures)
    result["checks"] = checks
    result["failures"] = failures
    result["schedules_match"] = not any(f["check"].startswith("p") and ("logits_identical" in f["check"] or "cache_identical" in f["check"])
                                        for f in failures) and len(compared) == len(positions) > 0
    result["passed"] = not failures
    save(out / "comparison.json", result)
    print(f"verify: {len(steps)} step records, {len(compared)} positions compared between the schedules, "
          f"{len(checks)} checks, {len(failures)} failed")
    for f in failures[:20]:
        print("  FAILED:", f["check"], "" if f["detail"] is None else json.dumps(f["detail"])[:300])
    t = result["decode_totals"]
    print(f"decode cycles: fixed {t['fixed_cycles']}, variable {t['variable_cycles']}, "
          f"speedup {t['aggregate_speedup_fixed_over_variable']:.4f}, reduction {t['aggregate_cycle_reduction_percent']:.2f}%")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
