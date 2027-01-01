#!/usr/bin/env python3
"""Independent comparison of the serial and the key-prefetch vector attention schedule from what the runs left
behind: the driver's plan and step records, the raw simulator summaries, and the logits rows, complete caches and
instruction streams saved by kp.py.  It uses neither the archived driver nor the compiler: only the standard
library and NumPy, with its own reading of the instruction words.  Hardware outputs of the two schedules are
compared byte for byte, with no tolerance.  Adapted from wrapper/va_verify.py of the variable-attention validation.

  kp_verify.py --work WORK --out DIR [--earlier EARLIER_WORK] [--memory FILE] [--runner-sha256 HEX]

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
# This file's own reading of the instruction word (big-endian 64 bits).  Compared with the constants of the tree
# that compiled the programs, which kp.py stores in the site table.
ISA = {"opcode_shift": 59, "sync": 2, "config_tile": 3, "load": 7, "matmul": 10, "m_buf_id_shift": 57,
       "m_sram_off_shift": 41, "m_xfer_len_shift": 25, "r_src2_buf_shift": 39, "r_src2_off_shift": 23, "r_sreg_shift": 1,
       "c_n_shift": 39, "c_k_shift": 29, "buf_wbuf": 1, "vector_escape": [3, 15], "sync_mask_shift": 56}
FIELD = {"xfer_len": (25, 0xFFFF), "N": (39, 0x3FF), "K": (29, 0x3FF)}      # resizable fields: shift, mask
SRAM_OFF = 0xFFFF << 41                                                     # LOAD: buffer offset, 16-byte units
SRC2_OFF = 0xFFFF << 23                                                     # MATMUL: second operand offset
UNIT = 16
CLOCKS_HZ = (25_000_000, 33_333_000)        # 25 MHz and 33.333 MHz, taken literally as 33,333,000 Hz
GPT2_CONTROLS = {            # controls named by the task; each is compared with what was measured
    "head_products": 2304, "vector_cycles_per_tile": 77, "data_base": 3_577_312,
    "serial_cycles": {63: 26_273_095, 511: 43_172_550}, "serial_decode_cycles_total": 254_669_679,
    "positions": [0, 1, 2, 62, 63, 254, 255, 510, 511],
}
HOST_FIELDS = {"attempt", "peak_rss_bytes", "compile_seconds", "seconds", "wall_time_s", "companion_seconds", "runner"}
# Counters that have to be the same in both schedules at every step (traffic, instruction count, computation).
SAME_WORK = ("dma", "sram_accesses", "retired_instructions", "busy_cycles", "vector_dispatches", "vector_busy_cycles",
             "array_steps", "configuration")


def sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")


def tiles_for(live_keys: int) -> int:
    """16-key tiles covering the live keys."""
    return (live_keys + 15) // 16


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


def words_of(code):
    import numpy as np
    return np.frombuffer(code, ">u8")


def stream_shape(code, table):
    """This file's own reading of one decode instruction stream: the vector products, the key loads (the resizable
    LOADs with role "key" of the schedule's site table) and what stands between each vector product and the wait
    for the vector unit that follows it."""
    import numpy as np
    w = words_of(code)
    op = (w >> np.uint64(ISA["opcode_shift"])).astype(np.int64)
    vector = ((op == ISA["matmul"]) & (((w >> np.uint64(ISA["r_src2_buf_shift"])) & np.uint64(3)) == ISA["vector_escape"][0])
              & (((w >> np.uint64(ISA["r_sreg_shift"])) & np.uint64(15)) == ISA["vector_escape"][1]))
    vector_wait = (op == ISA["sync"]) & (((w >> np.uint64(ISA["sync_mask_shift"])) & np.uint64(7)) == 2)
    key_pcs = np.array(sorted(s[0] for s in table["sites"] if s[1] == "key"), dtype=np.int64)
    is_key = np.zeros(len(w), bool)
    is_key[key_pcs] = True
    products = np.flatnonzero(vector)
    spans, problems = [], []
    for pc in products.tolist():                       # words between the product and its SYNC on the vector unit
        end = pc + 1
        while end < len(w) and not vector_wait[end]:
            end += 1
            if end - pc > 16:
                break
        if end >= len(w) or not vector_wait[end]:
            problems.append(["no wait for the vector unit after the product at", pc])
        spans.append((pc + 1, end))
    return {"w": w, "op": op, "products": products, "key_pcs": key_pcs, "is_key": is_key, "spans": spans,
            "problems": problems}


def widths(code, table, live_keys):
    """Each resizable site of the stream that ran, by this file's own field extraction: at the width the live keys
    need, and equal to the template word outside the resized field."""
    w = words_of(code)
    tiles, at_width, outside, changed, by_role = tiles_for(live_keys), 0, 0, 0, {}
    load_bytes = {"template": 0, "runtime": 0}
    for pc, role, field, units, template_word, template_value in table["sites"]:
        shift, mask = FIELD[field]
        word, template = int(w[pc]), int(template_word, 16)
        value = (word >> shift) & mask
        needed = min(tiles * units, template_value) if field == "xfer_len" else tiles - 1
        r = by_role.setdefault(role, {"field": field, "sites": 0, "runtime_values": {}})
        r["sites"] += 1
        r["runtime_values"][str(value)] = r["runtime_values"].get(str(value), 0) + 1
        at_width += value == needed
        outside += (word ^ template) & ~(mask << shift) == 0 and (template >> shift) & mask == template_value
        changed += word != template
        if field == "xfer_len":
            load_bytes["template"] += UNIT * template_value
            load_bytes["runtime"] += UNIT * value
    n = len(table["sites"])
    return {"sites": n, "tiles": tiles, "sites_at_width_for_live_keys": at_width, "sites_equal_template_outside_field": outside,
            "sites_differing_from_template": changed, "by_role": by_role, "load_bytes": load_bytes,
            "all_at_width": at_width == n, "all_template_outside_field": outside == n}


def compare_streams(serial_code, prefetch_code, serial_table, prefetch_table):
    """The structural relation between the two decode streams of one position.  Serial order per head product:
    ... key LOAD, wait for DMA, CONFIG_TILE, vector MATMUL, wait for the vector unit.  Prefetch order: the next
    head's key LOAD (with its address words and its DMA wait) stands between the vector MATMUL and the wait for the
    vector unit, and loads into the other of two key slots.  Undoing exactly that (each moved group put back in
    front of the CONFIG_TILE of the next product, each key offset set back to the serial slot) must give the serial
    stream word for word."""
    import numpy as np
    s, p = stream_shape(serial_code, serial_table), stream_shape(prefetch_code, prefetch_table)
    out = {"words": [len(s["w"]), len(p["w"])], "vector_products": [len(s["products"]), len(p["products"])],
           "key_loads": [len(s["key_pcs"]), len(p["key_pcs"])], "problems": s["problems"] + p["problems"]}
    out["serial_products_followed_directly_by_vector_wait"] = sum(1 for a, b in s["spans"] if a == b)
    moved = [(a, b) for a, b in p["spans"] if b > a]
    out["prefetch_products_followed_by_a_moved_load"] = len(moved)
    out["prefetch_products_followed_directly_by_vector_wait"] = len(p["spans"]) - len(moved)
    shapes = {}
    for a, b in moved:
        k = ",".join(str(int(x)) for x in p["op"][a:b])
        shapes[k] = shapes.get(k, 0) + 1
    out["moved_group_opcode_sequences"] = shapes
    # every moved group holds exactly one key LOAD, which is the key load of the next product
    one_key = all(int(p["is_key"][a:b].sum()) == 1 for a, b in moved)
    out["every_moved_group_holds_exactly_one_key_load"] = one_key
    out["key_loads_moved"] = int(sum(int(p["is_key"][a:b].sum()) for a, b in moved))
    out["key_loads_in_serial_place"] = len(p["key_pcs"]) - out["key_loads_moved"]
    if out["problems"] or len(s["w"]) != len(p["w"]) or len(s["products"]) != len(p["products"]) or not one_key:
        out["rebuilt_equals_serial"] = False
        return out
    # Slot use in the prefetch stream: product i reads the slot its own key load filled; a moved load never writes
    # the slot the product in flight reads, and the two slots do not overlap.
    pw = p["w"]
    load_of_product, overlap_hazard, slot_pairs = {}, 0, {}
    keys_sorted = p["key_pcs"].tolist()
    prod = p["products"].tolist()
    for i, pc in enumerate(prod):                     # the key load of product i is the i-th key load of the stream
        load_of_product[i] = keys_sorted[i]
    reads_own = 0
    for i, pc in enumerate(prod):
        lw, mw = int(pw[load_of_product[i]]), int(pw[pc])
        reads_own += ((lw & SRAM_OFF) >> 41) == ((mw & SRC2_OFF) >> 23) and ((lw >> 57) & 3) == ISA["buf_wbuf"]
    for i, (a, b) in enumerate(p["spans"]):
        if b == a:
            continue
        load_pc = a + int(np.flatnonzero(p["is_key"][a:b])[0])
        lw, mw = int(pw[load_pc]), int(pw[prod[i]])
        dst, length = (lw & SRAM_OFF) >> 41, (lw >> 25) & 0xFFFF
        active = (mw & SRC2_OFF) >> 23
        active_len = (int(pw[load_of_product[i]]) >> 25) & 0xFFFF
        if not (dst + length <= active or active + active_len <= dst):
            overlap_hazard += 1
        slot_pairs[f"{active}->{dst}"] = slot_pairs.get(f"{active}->{dst}", 0) + 1
        if load_pc != load_of_product.get(i + 1):
            out["problems"].append(["moved key load is not the next product's", load_pc, i])
    out["products_reading_the_slot_their_own_key_load_filled"] = reads_own
    out["moved_loads_overlapping_the_slot_in_use"] = overlap_hazard
    out["slot_of_product_in_flight_to_slot_loaded"] = slot_pairs
    # Rebuild the serial order: take each moved group out, put it back before the CONFIG_TILE that precedes the next
    # vector product, then set the key offsets of LOAD and MATMUL back to what the serial stream has there.
    order, remove = [], {}
    for i, (a, b) in enumerate(p["spans"]):
        if b > a:
            remove[a] = (b, prod[i + 1] - 1 if i + 1 < len(prod) else None)
    insert_at = {}
    for a, (b, target) in remove.items():
        if target is None or int(p["op"][target]) != ISA["config_tile"]:
            out["problems"].append(["no CONFIG_TILE before the next product for the group at", a])
            out["rebuilt_equals_serial"] = False
            return out
        insert_at[target] = (a, b)
    skip = np.zeros(len(pw), bool)
    for a, (b, _) in remove.items():
        skip[a:b] = True
    for pc in range(len(pw)):
        if pc in insert_at:
            a, b = insert_at[pc]
            order.extend(range(a, b))
        if not skip[pc]:
            order.append(pc)
    rebuilt = pw[np.array(order, dtype=np.int64)]
    sw = s["w"]
    diff = np.flatnonzero(rebuilt != sw)
    origin = np.array(order, dtype=np.int64)
    only_offsets, loads, matmuls, other = True, 0, 0, 0
    is_product_p, is_product_s = np.zeros(len(pw), bool), np.zeros(len(sw), bool)
    is_product_p[p["products"]] = True
    is_product_s[s["products"]] = True
    for j in diff.tolist():
        x = int(rebuilt[j]) ^ int(sw[j])
        src = int(origin[j])
        if p["is_key"][src] and s["is_key"][j] and x & ~SRAM_OFF == 0:
            loads += 1
        elif is_product_p[src] and is_product_s[j] and x & ~SRC2_OFF == 0:
            matmuls += 1
        else:
            other += 1
            only_offsets = False
    out.update(words_differing_after_reordering=int(diff.size), key_loads_on_the_second_slot=loads,
               vector_products_on_the_second_slot=matmuls, other_words_differing=other,
               rebuilt_equals_serial=bool(only_offsets and len(rebuilt) == len(sw)),
               words_in_other_place=int(sum(b - a for a, b in moved)))
    return out


def main(argv=None):
    import numpy as np
    p = argparse.ArgumentParser(prog="kp_verify.py")
    p.add_argument("--work", required=True), p.add_argument("--out", required=True)
    p.add_argument("--earlier", help="work folder of the variable-attention validation (its 'variable' schedule is this run's serial control)")
    p.add_argument("--earlier-tag", default="variable")
    p.add_argument("--serial", default="variable"), p.add_argument("--prefetch", default="prefetch")
    p.add_argument("--stock", default="array", help="stock plan, compiled here, whose program made the software history")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--runner-sha256", help="digest of the runner as built (setup/runner.txt)")
    p.add_argument("--memory", help="simulator peak memory per step, measured outside the wrapper (JSON by tag and position)")
    a = p.parse_args(argv)
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    batch = a.batch
    memory = load(a.memory) if a.memory else {}
    tags = {"serial": f"b{batch}_{a.serial}", "prefetch": f"b{batch}_{a.prefetch}"}
    plans = {k: load(work / "plan" / f"{tags[k]}.json") for k in tags}
    stock_file = work / "plan" / f"b{batch}_{a.stock}.json"
    stock_plan = load(stock_file) if stock_file.is_file() else None
    ref = load(work / f"ref_b{batch}" / "reference.json")
    bases = load(work / "plan" / "bases.json")
    tables = {k: load(work / "plan" / f"sites_{tags[k]}.json") for k in tags}
    ps, pp = plans["serial"], plans["prefetch"]
    gpt2 = ps["model"] == "gpt2"
    controls = GPT2_CONTROLS if gpt2 else None
    window = ps["window"]
    products = ps["vector_products_expected"]
    failures, checks = [], []
    result = {"schedules": tags, "model": ps["model"], "batch": batch, "window": window, "clocks_hz": list(CLOCKS_HZ)}

    def check(ok, name, detail=None):
        checks.append({"check": name, "passed": bool(ok)})
        if not ok:
            failures.append({"check": name, "detail": detail})
        return bool(ok)

    # ---- plans: the same weights, calibration, prefill, layout and addresses; only the decode order differs
    same = ["window", "batch", "model", "data_base", "prefill_bytes", "decode_bytes", "shared_data_bytes",
            "kv_cache_bytes", "logits_row_bytes", "prefill_store_rows", "image_bytes", "resolved_scales_sha256",
            "resolved_scale_count", "model_identity", "vector_products_expected", "vector_products_in_decode",
            "vector_fallback", "expected", "scan", "qkt_selection", "tree"]
    plan_diff = [x for k in same for x in differences(ps.get(k), pp.get(k), k)]
    so, po = ps["wrapper"]["compiler_options"], pp["wrapper"]["compiler_options"]
    kp_s, kp_p = ps["wrapper"]["key_prefetch"], pp["wrapper"]["key_prefetch"]
    option_diff = sorted(k for k in set(so) | set(po) if so.get(k) != po.get(k))
    result["plans"] = {
        "serial_options": so, "prefetch_options": po, "options_differing": option_diff,
        "variable_attention_event": {k: plans[k]["wrapper"]["variable_attention_events"]["decode"] for k in plans},
        "key_prefetch": {"serial": kp_s, "prefetch": kp_p},
        "hashes": {k: plans[k]["hashes"] for k in plans},
        "prefill_program_identical": ps["hashes"]["prefill_instrs"] == pp["hashes"]["prefill_instrs"],
        "decode_template_identical": ps["hashes"]["decode_instrs"] == pp["hashes"]["decode_instrs"],
        "weights_identical": ps["hashes"]["shared_data"] == pp["hashes"]["shared_data"],
        "head_products": products, "differences_between_the_plans": plan_diff,
        "attention_sites": {k: len(tables[k]["sites"]) for k in tables},
        "sites_by_role": {k: {r: sum(1 for s in tables[k]["sites"] if s[1] == r) for r in sorted({s[1] for s in tables[k]["sites"]})}
                          for k in tables},
        "data_base_default": {k: plans[k]["data_base"] for k in plans}, "data_base_used": bases[f"b{batch}"],
        "wrapper_sha256": sorted({plans[k]["wrapper"]["sha256"] for k in plans}),
        "instruction_fields_of_the_compiling_tree": tables["prefetch"].get("isa"),
    }
    check(so.get("qkt_vector") is True and so.get("variable_attention") is True and so.get("key_prefetch") is False,
          "serial schedule options: qkt_vector, variable_attention, no key_prefetch", so)
    check(po.get("qkt_vector") is True and po.get("variable_attention") is True and po.get("key_prefetch") is True,
          "prefetch schedule options: qkt_vector, variable_attention, key_prefetch", po)
    check(option_diff == ["key_prefetch"], "the two compiles differ in key_prefetch only", option_diff)
    check(all(len(e) == 1 and e[0].get("enabled") is True for e in result["plans"]["variable_attention_event"].values()),
          "variable attention reported enabled by the compiler in both schedules")
    check(kp_s["groups"] == 0 and kp_s["events_in_prefill"] == 0, "no key prefetch in the serial compile", kp_s)
    check(kp_p["groups"] > 0 and kp_p["groups_with_second_slot"] == kp_p["groups"] and kp_p["events_in_prefill"] == 0
          and kp_p["prefetched_heads"] + kp_p["groups"] == products and len(kp_p["slot_bytes"]) == 1,
          "key prefetch enabled in every packed group of the prefetch compile (no silent fallback)", kp_p)
    check(ps["vector_products_in_decode"] == pp["vector_products_in_decode"] == products
          and not ps["vector_fallback"] and not pp["vector_fallback"], "every decode product on the vector unit")
    check(not plan_diff, "the plans are equal apart from the decode instruction template", plan_diff[:5])
    check(result["plans"]["weights_identical"] and result["plans"]["prefill_program_identical"],
          "weights and prefill program identical across the plans")
    check(not result["plans"]["decode_template_identical"], "the prefetch decode program differs from the serial one")
    for k in tables:
        check(tables[k]["decode_instrs_sha256"] == plans[k]["hashes"]["decode_instrs"] and tables[k]["decode_window"] == window,
              f"{tags[k]}: table of resizable instructions belongs to this plan")
        isa = tables[k].get("isa") or {}
        check(all(isa.get(n) == ISA[n] for n in ISA if n in isa) and len(isa) >= 8,
              f"{tags[k]}: instruction fields read here are those of the compiling tree", isa)
    check(ref["hashes"]["shared_data"] == ps["hashes"]["shared_data"] and ref.get("complete") is True
          and ref.get("negative_control_changed_logits") is True and ref["model_identity"] == ps["model_identity"]
          and ref["window"] == window and ref["kv_cache_bytes"] == ps["kv_cache_bytes"],
          "software history: complete, negative control, same model, weights and cache size")
    if check(stock_plan is not None, "stock plan compiled in this tree"):
        check(ref["hashes"] == stock_plan["hashes"] and stock_plan["wrapper"]["compiler_options"] is None,
              "software history made with the stock program as compiled by this tree", [ref["hashes"], stock_plan["hashes"]])
    result["software_history"] = {"stock_program_identical_to_this_tree": bool(stock_plan and ref["hashes"] == stock_plan["hashes"]),
                                  "complete": ref.get("complete"), "negative_control_changed_logits":
                                  ref.get("negative_control_changed_logits"), "model_identity": ref["model_identity"],
                                  "checkpoints": {k: v["kv_sha256"] for k, v in ref["checkpoints"].items()}}
    defaults = bases.get("defaults", {}).get(f"b{batch}", {})
    check(bases[f"b{batch}"] == max(defaults.values()) and all(plans[k]["data_base"] <= bases[f"b{batch}"] for k in plans),
          "data address record: largest default of the original plans, covers both schedules",
          {"bases": bases, "plans": result["plans"]["data_base_default"]})
    if controls:
        check(bases[f"b{batch}"] == controls["data_base"] and len(defaults) == 10 and products == controls["head_products"],
              "original data address 3577312 from the ten original batch-16 plans")

    # ---- step records
    steps, blocks = {}, {}
    for key, tag in tags.items():
        for f in sorted((work / "steps" / tag).glob("block_*.json")):
            blk = load(f)
            check(blk["passed"] is True and blk["driver_sha256"] == DRIVER_SHA256,
                  f"{tag} {f.name}: passed flag set, written by the archived driver")
            blocks[(key, blk["block"][0])] = blk
            for i, s in enumerate(blk["steps"]):
                obs = load(work / "observed" / tag / f"p{s['position']}.json")
                run = load(work / "attempts" / blk["attempt"] / f"runner_p{s['position']}.json")
                steps[(key, s["position"])] = {"record": s, "observed": obs, "runner": run, "block": blk["block"],
                                               "index": i, "python_peak_rss_bytes": blk["peak_rss_bytes"]}
    positions = sorted({q for (k, q) in steps if k == "serial"})
    result["positions"] = positions
    check(positions and sorted(q for (k, q) in steps if k == "prefetch") == positions,
          "the two schedules cover the same positions", positions)
    both = [q for q in positions if ("prefetch", q) in steps]
    decode = [q for q in both if q > 0]
    if controls:
        check(positions == controls["positions"], "nine positions per schedule", positions)
    runners = {v["record"]["runner"]["sha256"] for v in steps.values()}
    result["runner"] = {"sha256": sorted(runners),
                        "parameters": next(iter(steps.values()))["record"]["runner"]["parameters"] if steps else None}
    check(len(runners) == 1, "one simulator for every step of both schedules", sorted(runners))
    if a.runner_sha256:
        check(runners == {a.runner_sha256}, "the simulator is the one built from the commit under test", sorted(runners))
    check(all(v["record"]["runner"]["parameters"].get("GEMV_ENABLE") == "1'b1"
              and v["record"]["runner"]["parameters"].get("DRAM_SIZE") in (None, "1073741824") or not gpt2
              for v in steps.values()) and all(
              v["runner"]["configuration"] == {"sfu_synth_mode": 1, "helper_synth_mode": 1, "fetch_buffer_enabled": True}
              and v["record"]["runner"]["parameters"].get("GEMV_ENABLE") == "1'b1" for v in steps.values()),
          "simulator configuration: vector unit explicit, 1 GiB memory, synthesizable helper and SFU, fetch buffer")

    # ---- every step on its own: halt, no fault, no assertion message, finite logits, records agree with the outputs
    stored = {}
    for (key, position), v in sorted(steps.items()):
        s, o, r, h = v["record"], v["observed"], v["runner"], v["record"]["hardware"]
        tag = tags[key]
        check(s["passed"] is True, f"{tag} p{position} passed flag")
        check(r["status"] == "halted" and r["done"] is True and r["fault"] is False and r["fault_code"] == 0
              and r["timeout"] is False and not r["violations"] and not r["forbidden_overlap_violation"]
              and r["parse_error"] is None, f"{tag} p{position} halted without fault or violation")
        so_ = o["simulator_output"]
        check(so_["assertion_failed_lines"] == 0 and so_["error_lines"] == 0 and o["simulator"]["exit_status"] == 0,
              f"{tag} p{position}: no assertion or error message from the simulator, exit status 0", so_)
        logits = (work / "observed" / tag / f"p{position}.logits.bin").read_bytes()
        kv = zlib.decompress((work / "observed" / tag / f"p{position}.kv.z").read_bytes())
        code = zlib.decompress((work / "observed" / tag / f"p{position}.code.z").read_bytes())
        rows = s["stored_rows"]
        check(sha(logits) == h["logits_sha256"] == o["logits_sha256"] and sha(kv) == h["kv_sha256"] == o["kv_sha256"]
              and o["data_sha256"] == h["data_sha256"] and o["program_sha256"] == s["program_sha256"] == r["program_sha256"]
              and sha(code) == o["instruction_sha256"] and len(code) == s["instruction_bytes"],
              f"{tag} p{position}: stored outputs are the ones the driver recorded")
        words = np.frombuffer(logits, "<f2")
        check(len(kv) == ps["kv_cache_bytes"] and words.size * 2 == len(logits) and words.size % rows == 0
              and rows == (batch if position else ps["prefill_store_rows"]),
              f"{tag} p{position}: output sizes", [len(kv), len(logits), rows])
        check(bool(np.isfinite(words).all()) and o["logits_all_finite"], f"{tag} p{position}: finite logits")
        check(o["weights_region_equals_compiled_weights"] and o["weights_region_sha256"] == s["weights_sha256"]
              == ps["hashes"]["shared_data"], f"{tag} p{position}: weights unchanged by the run")
        check(s["data_base"] == bases[f"b{batch}"] and s["default_data_base"] == plans[key]["data_base"]
              and o["data_base"] == s["data_base"], f"{tag} p{position}: data address")
        check(s["tokens"] == ref["targets"][str(position)]["tokens"], f"{tag} p{position}: tokens")
        # the overlap counter as the simulator wrote it (it leaves the field out when the count is zero)
        ov = int(r.get("vector_dma_overlap_cycles", 0))
        check(o["overlap"]["vector_dma_overlap_cycles"] == ov and o["overlap"]["field_in_summary"] == ("vector_dma_overlap_cycles" in r)
              and o["overlap"]["dma_sys_cobusy"] == r["port_a"]["dma_sys_cobusy"] == h["port_a"]["dma_sys_cobusy"]
              and r["vector_busy_cycles"] == h["vector_busy_cycles"] == h["busy_cycles"]["vector"] and r["cycles"] == h["cycles"],
              f"{tag} p{position}: overlap and cycle counters read from the raw simulator summary")
        check(ov <= r["vector_busy_cycles"] and ov <= r["port_a"]["dma_sys_cobusy"],
              f"{tag} p{position}: overlap within vector busy and DMA co-busy cycles",
              [ov, r["vector_busy_cycles"], r["port_a"]["dma_sys_cobusy"]])
        stored[(key, position)] = (logits, kv, code)
        v["logit_rows"], v["vocab"], v["overlap"] = rows, words.size // rows, ov

    # ---- cache continuity inside each schedule: software checkpoint, then the schedule's own hardware cache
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

    # ---- serial against prefetch, byte for byte, at every position
    compared = []
    groups = kp_p["groups"]
    second_slot_loads = sum(((n + 1) // 2) * c for n, c in kp_p["prefetched_heads_per_group"])
    for position in both:
        f, v = steps[("serial", position)], steps[("prefetch", position)]
        (fl, fk, fc), (vl, vk, vc) = stored[("serial", position)], stored[("prefetch", position)]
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
               "instruction_stream_identical": fc == vc,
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
        # counters
        fr, vr = f["runner"], v["runner"]
        row["cycles"] = [fh["cycles"], vh["cycles"]]
        row["cycles_saved"] = fh["cycles"] - vh["cycles"]
        row["speedup"] = fh["cycles"] / vh["cycles"]
        row["cycle_reduction_percent"] = 100.0 * (fh["cycles"] - vh["cycles"]) / fh["cycles"]
        row["vector_dma_overlap_cycles"] = [f["overlap"], v["overlap"]]
        row["overlap_field_in_summary"] = ["vector_dma_overlap_cycles" in fr, "vector_dma_overlap_cycles" in vr]
        row["vector_dispatches"] = [fh["vector_dispatches"], vh["vector_dispatches"]]
        row["vector_busy_cycles"] = [fh["busy_cycles"]["vector"], vh["busy_cycles"]["vector"]]
        row["retired_instructions"] = [fh["retired_instructions"], vh["retired_instructions"]]
        row["dma"] = {k: [fh["dma"][k], vh["dma"].get(k)] for k in sorted(fh["dma"])}
        row["dma_sys_cobusy"] = [fh["port_a"]["dma_sys_cobusy"], vh["port_a"]["dma_sys_cobusy"]]
        row["sync_wait_cycles"] = {k: [fh["sync_wait_cycles"].get(k), vh["sync_wait_cycles"].get(k)]
                                   for k in sorted(set(fh["sync_wait_cycles"]) | set(vh["sync_wait_cycles"]))}
        row["tokens_per_second"] = {str(hz): [batch * hz / fh["cycles"], batch * hz / vh["cycles"]] for hz in CLOCKS_HZ}
        work_diff = [x for k in SAME_WORK for x in differences(fr.get(k), vr.get(k), k)]
        work_diff += differences(fh["busy_cycles"], vh["busy_cycles"], "record/busy_cycles")
        work_diff += differences(fs["software"]["instructions_executed"], vs["software"]["instructions_executed"], "software/instructions_executed")
        row["work_counters_identical"] = not work_diff
        host = {"wall_time_s", "program_sha256", "logits"}
        every = differences({k: x for k, x in fr.items() if k not in host}, {k: x for k, x in vr.items() if k not in host})
        row["summary_fields_differing"] = sorted({d[0] for d in every})
        row["summary_differences"] = every[:60]
        row["simulator_logits_identical"] = fr.get("logits") == vr.get("logits")
        check(not work_diff, f"p{position}: DMA traffic, SRAM accesses, retired instructions, unit busy cycles, "
                             f"vector dispatches and array steps identical", work_diff[:6])
        if position:
            check(fh["vector_dispatches"] == vh["vector_dispatches"] == products, f"p{position}: vector dispatches",
                  row["vector_dispatches"])
            check(f["overlap"] == 0 and "vector_dma_overlap_cycles" not in fr,
                  f"p{position}: no vector/DMA overlap in the serial schedule", f["overlap"])
            check(v["overlap"] > 0 and "vector_dma_overlap_cycles" in vr,
                  f"p{position}: vector/DMA overlap cycles counted in the prefetch schedule", v["overlap"])
            row["overlap_fraction_of_vector_busy"] = v["overlap"] / vh["busy_cycles"]["vector"]
            row["cycles_saved_per_overlap_cycle"] = row["cycles_saved"] / v["overlap"] if v["overlap"] else None
            if controls:
                want = products * controls["vector_cycles_per_tile"] * tiles
                row["vector_busy_expected"] = want
                check(fh["busy_cycles"]["vector"] == vh["busy_cycles"]["vector"] == want,
                      f"p{position}: vector busy cycles are products x 77 x tiles in both schedules",
                      [row["vector_busy_cycles"], want])
            # instruction streams
            wf, wv = widths(fc, tables["serial"], live), widths(vc, tables["prefetch"], live)
            row["widths"] = {"serial": {k: wf[k] for k in ("sites", "sites_at_width_for_live_keys", "sites_differing_from_template", "load_bytes")},
                             "prefetch": {k: wv[k] for k in ("sites", "sites_at_width_for_live_keys", "sites_differing_from_template", "load_bytes")},
                             "runtime_values": {r: x["runtime_values"] for r, x in wv["by_role"].items()}}
            check(wf["all_at_width"] and wf["all_template_outside_field"] and wv["all_at_width"] and wv["all_template_outside_field"]
                  and wf["sites"] == wv["sites"] and wf["by_role"] == wv["by_role"],
                  f"p{position}: every resizable instruction of both streams at the width for {live} live keys", row["widths"])
            for key, w_, o_ in (("serial", wf, f["observed"]), ("prefetch", wv, v["observed"])):
                ow = o_.get("widths") or {}
                check(ow.get("every_site_at_width_for_live_keys") is True and ow.get("sites") == w_["sites"]
                      and ow.get("load_bytes_runtime") == w_["load_bytes"]["runtime"],
                      f"p{position}: {tags[key]} widths as read by the wrapper with the compiler's decoder agree")
            st = compare_streams(fc, vc, tables["serial"], tables["prefetch"])
            row["streams"] = st
            check(not st["problems"] and st["words"][0] == st["words"][1] and st["vector_products"] == [products, products]
                  and st["key_loads"] == [products, products], f"p{position}: both streams hold {products} key loads and vector products", st)
            check(st["serial_products_followed_directly_by_vector_wait"] == products,
                  f"p{position}: serial stream waits for the vector unit directly after every product")
            check(st["prefetch_products_followed_by_a_moved_load"] == products - groups == kp_p["prefetched_heads"]
                  and st["every_moved_group_holds_exactly_one_key_load"] and st["key_loads_in_serial_place"] == groups,
                  f"p{position}: prefetch stream issues the next head's key load before the vector wait for "
                  f"{products - groups} of {products} products",
                  {k: st[k] for k in st if k.startswith("prefetch_") or k.startswith("key_loads")})
            check(st.get("rebuilt_equals_serial") is True and st.get("other_words_differing") == 0,
                  f"p{position}: prefetch stream is the serial stream with those loads moved and the key slot alternating",
                  {k: st.get(k) for k in ("words_differing_after_reordering", "other_words_differing", "problems")})
            check(st.get("key_loads_on_the_second_slot") == st.get("vector_products_on_the_second_slot") == second_slot_loads,
                  f"p{position}: {second_slot_loads} key loads and products on the second key slot",
                  [st.get("key_loads_on_the_second_slot"), st.get("vector_products_on_the_second_slot")])
            check(st.get("products_reading_the_slot_their_own_key_load_filled") == products
                  and st.get("moved_loads_overlapping_the_slot_in_use") == 0,
                  f"p{position}: every product reads the slot its own load filled; no moved load touches the slot in use")
            check(not row["program_identical"], f"p{position}: the two schedules ran different programs")
        else:
            check(row["instruction_stream_identical"] and row["program_identical"], "prefill: identical program in both schedules")
            check(fh["vector_dispatches"] == vh["vector_dispatches"] == 0 and f["overlap"] == v["overlap"] == 0
                  and not every, "prefill: no vector work, no overlap, every counter identical", every[:5])
        compared.append(row)
    result["serial_against_prefetch"] = compared

    # ---- the stock program on the same simulator, wherever a hardware input is off the software history
    stock_tag, stock_rows = f"b{batch}_{a.stock}@on", []
    off = [q for q in both if not all(steps[(k, q)]["record"]["input_equals_reference_history"] for k in ("serial", "prefetch"))]
    result["positions_off_software_history"] = off
    for f in sorted((work / "steps" / stock_tag).glob("block_*.json")):
        blk = load(f)
        check(blk["passed"] is True and blk["driver_sha256"] == DRIVER_SHA256, f"{stock_tag} {f.name}: passed flag set")
        for s in blk["steps"]:
            q, h = s["position"], s["hardware"]
            r = load(work / "attempts" / blk["attempt"] / f"runner_p{q}.json")
            sl = (work / "observed" / stock_tag / f"p{q}.logits.bin").read_bytes()
            sk = zlib.decompress((work / "observed" / stock_tag / f"p{q}.kv.z").read_bytes())
            row = {"position": q, "cycles": h["cycles"], "vector_dispatches": h["vector_dispatches"],
                   "runner_sha256": s["runner"]["sha256"], "halted_without_fault": r["status"] == "halted" and not r["fault"]
                   and not r["violations"], "stored_outputs_are_the_recorded_ones": sha(sl) == h["logits_sha256"] and sha(sk) == h["kv_sha256"]}
            for key in ("serial", "prefetch"):
                if (key, q) not in steps:
                    continue
                x = steps[(key, q)]["record"]
                row[f"logits_identical_to_{key}"] = sl == stored[(key, q)][0]
                row[f"cache_identical_to_{key}"] = sk == stored[(key, q)][1]
                row[f"input_cache_identical_to_{key}"] = s["input_kv_sha256"] == x["input_kv_sha256"]
                row[f"software_outputs_identical_to_{key}"] = (s["software"]["logits_sha256"], s["software"]["kv_sha256"]) == (
                    x["software"]["logits_sha256"], x["software"]["kv_sha256"])
            for name, value in row.items():
                if isinstance(value, bool):
                    check(value, f"stock p{q}: {name}")
            check(row["vector_dispatches"] == 0 and row["runner_sha256"] in runners, f"stock p{q}: no vector work, same simulator")
            stock_rows.append(row)
    result["stock_program"] = stock_rows
    check(set(off) <= {r["position"] for r in stock_rows}, "a stock record for every position off the software history", off)

    # ---- the serial control: the stated cycle counts, and the earlier variable-attention run
    control = {}
    if controls:
        got = {q: steps[("serial", q)]["record"]["hardware"]["cycles"] for q in controls["serial_cycles"] if ("serial", q) in steps}
        control["stated_cycles"] = {"expected": {str(k): v for k, v in controls["serial_cycles"].items()},
                                    "got": {str(k): v for k, v in got.items()}}
        for q, want in controls["serial_cycles"].items():
            check(got.get(q) == want, f"serial control: {q + 1} keys, {want} cycles", got.get(q))
        serial_positions = [q for q in positions if q > 0]
        total = sum(steps[("serial", q)]["record"]["hardware"]["cycles"] for q in serial_positions)
        control["decode_total"] = {"expected": controls["serial_decode_cycles_total"], "got": total, "steps": len(serial_positions)}
        check(len(serial_positions) == 8 and total == controls["serial_decode_cycles_total"],
              f"serial control: eight decode steps, {controls['serial_decode_cycles_total']} cycles", [len(serial_positions), total])
    if a.earlier:
        ew, et = Path(a.earlier), f"b{batch}_{a.earlier_tag}"
        ep = load(ew / "plan" / f"{et}.json")
        control["earlier_plan_hashes_identical"] = ep["hashes"] == ps["hashes"]
        control["earlier_model_identity_identical"] = ep["model_identity"] == ps["model_identity"]
        check(ep["hashes"] == ps["hashes"] and ep["model_identity"] == ps["model_identity"]
              and ep["resolved_scales_sha256"] == ps["resolved_scales_sha256"] and ep["data_base"] == ps["data_base"],
              "serial plan of this tree is the variable plan of the earlier validation: programs, weights, scales, model",
              [ep["hashes"], ps["hashes"]])
        earlier, rows = {}, []
        for f in sorted((ew / "steps" / et).glob("block_*.json")):
            blk = load(f)
            for s in blk["steps"]:
                earlier[s["position"]] = (s, blk["attempt"])
        for position in positions:
            if position not in earlier:
                check(False, f"serial control p{position}: earlier record present")
                continue
            es, attempt = earlier[position]
            ns = steps[("serial", position)]["record"]
            logits, kv, code = stored[("serial", position)]
            el = (ew / "observed" / et / f"p{position}.logits.bin").read_bytes()
            ek = zlib.decompress((ew / "observed" / et / f"p{position}.kv.z").read_bytes())
            ec = zlib.decompress((ew / "observed" / et / f"p{position}.code.z").read_bytes())
            er = load(ew / "attempts" / attempt / f"runner_p{position}.json")
            nr = steps[("serial", position)]["runner"]
            raw = differences({k: x for k, x in er.items() if k != "wall_time_s"}, {k: x for k, x in nr.items() if k != "wall_time_s"})
            rec = differences(results_only(es), results_only(ns))
            row = {"position": position, "cycles": [es["hardware"]["cycles"], ns["hardware"]["cycles"]],
                   "program_identical": es["program_sha256"] == ns["program_sha256"],
                   "instruction_stream_identical": ec == code, "logits_identical": el == logits, "cache_identical": ek == kv,
                   "data_image_identical": es["hardware"]["data_sha256"] == ns["hardware"]["data_sha256"],
                   "simulator_summary_fields_compared": len(set(er) | set(nr)) - 1,
                   "simulator_summary_differences": raw[:20], "step_record_differences": rec[:20]}
            check(row["program_identical"] and row["instruction_stream_identical"],
                  f"serial control p{position}: same program as the earlier variable run")
            check(row["logits_identical"] and row["cache_identical"] and row["data_image_identical"],
                  f"serial control p{position}: logits, cache and data image equal the earlier run byte for byte")
            check(not raw, f"serial control p{position}: every field of the simulator summary equals the earlier run", raw[:5])
            check(not rec, f"serial control p{position}: step record equals the earlier record", rec[:5])
            rows.append(row)
        control["against_earlier_variable_run"] = rows
        control["earlier_runner_sha256"] = sorted({e[0]["runner"]["sha256"] for e in earlier.values()})
        control["fields_left_out_as_host_dependent"] = sorted(HOST_FIELDS)
    result["serial_control"] = control

    # ---- totals over the decode steps compared (no prefill)
    def total(key, path):
        t = 0
        for q in decode:
            x = steps[(key, q)]["record"]["hardware"]
            for name in path:
                x = x[name]
            t += x
        return t

    if decode:
        sc, pc = total("serial", ["cycles"]), total("prefetch", ["cycles"])
        tokens = batch * len(decode)
        result["decode_totals"] = {
            "positions": decode, "steps": len(decode), "tokens": tokens,
            "serial_cycles": sc, "prefetch_cycles": pc, "cycles_saved": sc - pc,
            "speedup_serial_over_prefetch": sc / pc, "cycle_reduction_percent": 100.0 * (sc - pc) / sc,
            "serial_cycles_per_token": sc / tokens, "prefetch_cycles_per_token": pc / tokens,
            "vector_dma_overlap_cycles": sum(steps[("prefetch", q)]["overlap"] for q in decode),
            "vector_busy_cycles": [total("serial", ["busy_cycles", "vector"]), total("prefetch", ["busy_cycles", "vector"])],
            "dma_read_bytes": [total("serial", ["dma", "read_bytes"]), total("prefetch", ["dma", "read_bytes"])],
            "dma_write_bytes": [total("serial", ["dma", "write_bytes"]), total("prefetch", ["dma", "write_bytes"])],
            "dma_beats": [total("serial", ["dma", "beat_count"]), total("prefetch", ["dma", "beat_count"])],
            "dma_bursts": [total("serial", ["dma", "burst_count"]), total("prefetch", ["dma", "burst_count"])],
            "retired_instructions": [total("serial", ["retired_instructions"]), total("prefetch", ["retired_instructions"])],
            "vector_dispatches": [total("serial", ["vector_dispatches"]), total("prefetch", ["vector_dispatches"])],
            "tokens_per_second": {str(hz): {"serial": tokens * hz / sc, "prefetch": tokens * hz / pc} for hz in CLOCKS_HZ},
            "simulator_wall_seconds": {k: sum(steps[(k, q)]["record"]["hardware"]["wall_time_s"] for q in decode)
                                       for k in ("serial", "prefetch")},
            "simulator_user_seconds": {k: sum(steps[(k, q)]["observed"]["simulator"]["user_seconds"] for q in decode)
                                       for k in ("serial", "prefetch")},
            "note": "chip cycles are deterministic counters of the simulated design at one 16-byte memory beat per "
                    "cycle; tokens per second are those cycles at an assumed clock, not a timing result; wall and CPU "
                    "seconds are this host's simulator speed and say nothing about the chip",
        }
        if controls:
            check(len(decode) == 8, "eight decode steps compared", decode)

    # ---- per-step table
    waits = sorted({k for v in steps.values() for k in v["record"]["hardware"]["sync_wait_cycles"]})
    fields = ["schedule", "tag", "block_start", "position", "stream", "live_keys", "tiles", "cycles", "cycles_per_token",
              "serial_cycles", "cycles_saved", "speedup", "cycle_reduction_percent", "vector_dma_overlap_cycles",
              *[f"tokens_per_s_at_{hz}_hz" for hz in CLOCKS_HZ],
              "array_busy", "vector_busy", "sfu_busy", "helper_busy", "vector_dispatches", "retired_instructions",
              "dma_read_bytes", "dma_write_bytes", "dma_accepted_bytes", "dma_beats", "dma_bursts", "dma_sys_cobusy",
              *["sync_wait_" + k for k in waits], "fetch_ar_stall_cycles",
              "simulator_wall_seconds", "simulator_user_seconds", "simulator_peak_rss_bytes",
              "simulator_peak_rss_source", "driver_python_peak_rss_bytes_block", "software_seconds", "program_sha256",
              "logits_sha256", "kv_sha256", "data_sha256", "input_kv_sha256", "input_kv_source", "input_on_software_history",
              "hw_image_equals_plain_software", "hw_logits_equal_plain_software", "hw_cache_equals_plain_software",
              "gelu_words_differing", "gelu_max_fp16_units", "logit_words_differing", "logit_max_fp16_units",
              "top1_changed_rows", "cache_bytes_differing"]
    table_rows = []
    for key in ("serial", "prefetch"):
        for position in sorted(q for (k, q) in steps if k == key):
            v = steps[(key, position)]
            s, h, o = v["record"], v["record"]["hardware"], v["observed"]
            d = h.get("difference_from_software") or {}
            serial_cycles = steps[("serial", position)]["record"]["hardware"]["cycles"] if ("serial", position) in steps else ""
            pre = key == "prefetch" and serial_cycles != ""
            mem = memory.get(tags[key], {}).get(str(position), {})
            row = {"schedule": key, "tag": tags[key], "block_start": v["block"][0], "position": position,
                   "stream": s["stream"], "live_keys": position + 1 if position else "",
                   "tiles": tiles_for(position + 1) if position else "", "cycles": h["cycles"],
                   "cycles_per_token": round(h["cycles"] / batch, 3), "serial_cycles": serial_cycles,
                   "cycles_saved": serial_cycles - h["cycles"] if pre else "",
                   "speedup": round(serial_cycles / h["cycles"], 6) if pre else "",
                   "cycle_reduction_percent": round(100.0 * (serial_cycles - h["cycles"]) / serial_cycles, 4) if pre else "",
                   "vector_dma_overlap_cycles": v["overlap"],
                   **{f"tokens_per_s_at_{hz}_hz": round(batch * hz / h["cycles"], 4) for hz in CLOCKS_HZ},
                   "array_busy": h["busy_cycles"]["array"], "vector_busy": h["busy_cycles"]["vector"],
                   "sfu_busy": h["busy_cycles"]["sfu"], "helper_busy": h["busy_cycles"]["helper"],
                   "vector_dispatches": h["vector_dispatches"], "retired_instructions": h["retired_instructions"],
                   "dma_read_bytes": h["dma"]["read_bytes"], "dma_write_bytes": h["dma"]["write_bytes"],
                   "dma_accepted_bytes": h["dma"]["accepted_bytes"], "dma_beats": h["dma"]["beat_count"],
                   "dma_bursts": h["dma"]["burst_count"], "dma_sys_cobusy": h["port_a"]["dma_sys_cobusy"],
                   **{"sync_wait_" + k: h["sync_wait_cycles"].get(k, 0) for k in waits},
                   "fetch_ar_stall_cycles": h["fetch_ar_stall_cycles"],
                   "simulator_wall_seconds": round(h["wall_time_s"], 1),
                   "simulator_user_seconds": round(o["simulator"]["user_seconds"], 1),
                   # Not the wrapper's ru_maxrss of the child: on Linux that figure also carries the resident
                   # size of the forking driver at the exec, so it overstates the simulator several times over.
                   "simulator_peak_rss_bytes": mem.get("bytes", ""),
                   "simulator_peak_rss_source": mem.get("source", "not measured"),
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
        {"schedule": tags[k], "position": q, "comparison": v["record"]["hardware"]["reference_comparison"],
         "difference": v["record"]["hardware"].get("difference_from_software")}
        for (k, q), v in sorted(steps.items()) if not v["record"]["hardware"]["equals_software_data"]]
    result["blocks_run"] = {tags[k]: sorted(b for (kk, b) in blocks if kk == k) for k in tags}
    result["simulator_memory"] = {
        "note": "peak resident memory of the simulator process, measured outside the wrapper",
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
    for f in failures[:25]:
        print("  FAILED:", f["check"], "" if f["detail"] is None else json.dumps(f["detail"])[:300])
    if decode:
        t = result["decode_totals"]
        print(f"decode cycles over {t['steps']} steps: serial {t['serial_cycles']}, prefetch {t['prefetch_cycles']}, "
              f"speedup {t['speedup_serial_over_prefetch']:.4f}, reduction {t['cycle_reduction_percent']:.2f}%, "
              f"overlap {t['vector_dma_overlap_cycles']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
