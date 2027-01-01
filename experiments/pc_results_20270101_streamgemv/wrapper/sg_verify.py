#!/usr/bin/env python3
"""Independent comparison of the baseline schedule (linear layers on the array) and the streaming schedule
(linear layers on MATMUL.S) at batch 1, from what the runs left behind: the driver's plan and step records, the raw
simulator summaries, and the logits rows, complete caches and instruction streams saved by sg.py.  It uses neither
the archived driver nor the compiler: only the standard library and NumPy, with its own reading of the
instruction words.  Hardware outputs of the two schedules are compared byte for byte, with no tolerance.
Adapted from wrapper/kp_verify.py of the key-prefetch validation.

  sg_verify.py --work WORK --out DIR [--work-i4 WORK4] [--archived-steps CSV] [--memory FILE] [--runner-sha256 HEX]

WORK holds the runs at one core cycle per read beat, WORK4 the repeated blocks at four cycles per read beat.
Writes OUT/comparison.json (every check, with the first differing value of any output that differs) and
OUT/steps.csv (one row per step, schedule and memory speed).  Exit status 0 only if every check holds.

Streaming time is kept apart from array time throughout: the simulator counts one "systolic" busy time for the
array, the vector unit and the streaming unit together, and here
    array busy = systolic busy - vector busy - streaming busy.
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
# that compiled the programs, which sg.py stores in the site table.
ISA = {"opcode_shift": 59, "sync": 2, "config_tile": 3, "set_addr_lo": 5, "set_addr_hi": 6, "load": 7, "store": 8,
       "matmul": 10, "m_buf_id_shift": 57, "m_sram_off_shift": 41, "m_xfer_len_shift": 25, "r_src1_off_shift": 41,
       "r_src2_buf_shift": 39, "r_src2_off_shift": 23, "r_dst_off_shift": 5, "r_sreg_shift": 1, "c_n_shift": 39,
       "c_k_shift": 29, "buf_wbuf": 1, "vector_escape": [3, 15], "stream_escape": [3, 12], "sync_mask_shift": 56,
       "a_addr_reg_shift": 57, "c_m_shift": 49, "c_m_exact_shift": 16, "c_weight_int4_shift": 28, "r_src1_buf_shift": 57,
       "r_dst_buf_shift": 21, "r_flags_shift": 0, "buf_abuf": 0, "buf_accum": 2, "stream_max_n": 1024,
       "stream_max_bytes": 262144}
FIELD = {"xfer_len": (25, 0xFFFF), "N": (39, 0x3FF), "K": (29, 0x3FF)}      # resizable fields: shift, mask
BUFFERS = {0: "abuf", 1: "wbuf", 2: "accum"}
UNIT = 16
CLOCKS_HZ = (25_000_000, 33_333_000)        # 25 MHz and 33.333 MHz, taken literally as 33,333,000 Hz
GPT2 = {"positions": [0, 1, 2, 62, 63, 254, 255, 510, 511], "head_products": 144,
        "linear_weight_bytes": 12 * 12 * 768 * 768 + 50272 * 768, "repeat_positions": [63, 511]}
HOST_FIELDS = {"attempt", "peak_rss_bytes", "compile_seconds", "seconds", "wall_time_s", "companion_seconds", "runner"}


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


def read_program(code):
    """This file's own reading of one instruction stream: products by kind, every MATMUL.S with the shape of the
    CONFIG_TILE in front of it and the words around it, and the LOAD and STORE transfers by buffer."""
    import numpy as np
    w = np.frombuffer(code, ">u8")
    op = (w >> np.uint64(ISA["opcode_shift"])).astype(np.int64)
    src2 = ((w >> np.uint64(ISA["r_src2_buf_shift"])) & np.uint64(3)).astype(np.int64)
    sreg = ((w >> np.uint64(ISA["r_sreg_shift"])) & np.uint64(15)).astype(np.int64)
    matmul = op == ISA["matmul"]
    stream = matmul & (src2 == ISA["stream_escape"][0]) & (sreg == ISA["stream_escape"][1])
    vector = matmul & (src2 == ISA["vector_escape"][0]) & (sreg == ISA["vector_escape"][1])
    out = {"words": int(len(w)), "matmul": {"stream": int(stream.sum()), "vector": int(vector.sum()),
                                           "array": int((matmul & ~stream & ~vector).sum())},
           "array_pcs": np.flatnonzero(matmul & ~stream & ~vector).tolist()}
    beats, shapes, malformed = 0, {}, []
    for pc in np.flatnonzero(stream).tolist():
        # SET_ADDR_LO R0, SET_ADDR_HI R0, CONFIG_TILE (one row: M=0, m_exact=1), MATMUL.S, SYNC on the array slot
        ok = (pc >= 3 and pc + 1 < len(w) and op[pc - 3] == ISA["set_addr_lo"] and op[pc - 2] == ISA["set_addr_hi"]
              and op[pc - 1] == ISA["config_tile"] and op[pc + 1] == ISA["sync"])
        if ok:
            ok = ((int(w[pc + 1]) >> ISA["sync_mask_shift"]) & 7 == 2
                  and (int(w[pc - 3]) >> ISA["a_addr_reg_shift"]) & 3 == 0 and (int(w[pc - 2]) >> ISA["a_addr_reg_shift"]) & 3 == 0)
        c = int(w[pc - 1]) if pc else 0
        m, n, k = (c >> ISA["c_m_shift"]) & 0x3FF, (c >> ISA["c_n_shift"]) & 0x3FF, (c >> ISA["c_k_shift"]) & 0x3FF
        ok = ok and m == 0 and (c >> ISA["c_m_exact_shift"]) & 0xFFF == 1 and (c >> ISA["c_weight_int4_shift"]) & 1 == 0
        ok = ok and 16 * (n + 1) <= ISA["stream_max_n"] and 256 * (k + 1) * (n + 1) <= ISA["stream_max_bytes"]
        word = int(w[pc])
        # ABUF source, destination ACCUM at offset 0, no second operand offset, no flag
        ok = (ok and (word >> ISA["r_src1_buf_shift"]) & 3 == ISA["buf_abuf"] and (word >> ISA["r_dst_buf_shift"]) & 3 == ISA["buf_accum"]
              and (word >> ISA["r_src2_off_shift"]) & 0xFFFF == 0 and (word >> ISA["r_dst_off_shift"]) & 0xFFFF == 0
              and (word >> ISA["r_flags_shift"]) & 1 == 0)
        if not ok:
            malformed.append(pc)
        beats += (k + 1) * (n + 1) * 16
        key = f"{(k + 1) * 16}x{(n + 1) * 16}"
        shapes[key] = shapes.get(key, 0) + 1
    out["stream"] = {"products": int(stream.sum()), "beats": beats, "weight_bytes": 16 * beats, "shapes_k_x_n": shapes,
                     "malformed_pcs": malformed[:8], "malformed": len(malformed)}
    loads, stores = {}, {"count": 0, "bytes": 0}
    for name, code_ in (("load", ISA["load"]), ("store", ISA["store"])):
        idx = np.flatnonzero(op == code_)
        buf = ((w[idx] >> np.uint64(57)) & np.uint64(3)).astype(np.int64)
        length = ((w[idx] >> np.uint64(25)) & np.uint64(0xFFFF)).astype(np.int64)
        for b in sorted(set(buf.tolist())):
            sel = buf == b
            row = {"count": int(sel.sum()), "bytes": int(length[sel].sum()) * UNIT}
            if name == "load":
                loads[BUFFERS.get(b, str(b))] = row
            else:
                stores["count"] += row["count"]
                stores["bytes"] += row["bytes"]
    out["loads_by_buffer"], out["stores"] = loads, stores
    out["load_bytes"] = sum(r["bytes"] for r in loads.values())
    return out


def widths(code, table, live_keys):
    """Each resizable site of the stream that ran, by this file's own field extraction: at the width the live keys
    need, and equal to the template word outside the resized field."""
    import numpy as np
    w = np.frombuffer(code, ">u8")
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


def busy(run):
    """Unit busy cycles of one raw simulator summary, with streaming apart from the array."""
    b = run["busy_cycles"]
    vector, stream = int(run.get("vector_busy_cycles", 0)), int(run.get("stream_gemv_cycles", 0))
    return {"systolic_total": int(b["systolic"]), "array": int(b["systolic"]) - vector - stream, "vector": vector,
            "stream": stream, "helper": int(b["helper"]), "sfu": int(b["sfu"])}


def main(argv=None):
    import numpy as np
    p = argparse.ArgumentParser(prog="sg_verify.py")
    p.add_argument("--work", required=True), p.add_argument("--out", required=True)
    p.add_argument("--work-i4", help="work folder of the blocks repeated at four core cycles per read beat")
    p.add_argument("--baseline", default="baseline"), p.add_argument("--candidate", default="stream")
    p.add_argument("--stock", default="array", help="stock plan, compiled here, whose program made the software history")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--archived-steps", help="steps.csv of the first package (its batch-1 array rows are compared with the stock runs)")
    p.add_argument("--runner-sha256", help="digest of the runner as built (setup/runner.txt)")
    p.add_argument("--memory", help="simulator peak memory per step, measured outside the wrapper (JSON by interval, tag and position)")
    a = p.parse_args(argv)
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    batch = a.batch
    memory = load(a.memory) if a.memory else {}
    tags = {"baseline": f"b{batch}_{a.baseline}", "stream": f"b{batch}_{a.candidate}"}
    stock_tag = f"b{batch}_{a.stock}@on"
    plans = {k: load(work / "plan" / f"{tags[k]}.json") for k in tags}
    stock_file = work / "plan" / f"b{batch}_{a.stock}.json"
    stock_plan = load(stock_file) if stock_file.is_file() else None
    ref = load(work / f"ref_b{batch}" / "reference.json")
    bases = load(work / "plan" / "bases.json")
    tables = {k: load(work / "plan" / f"sites_{tags[k]}.json") for k in tags}
    pb_, pc_ = plans["baseline"], plans["stream"]
    gpt2 = pb_["model"] == "gpt2"
    window = pb_["window"]
    products = pb_["vector_products_expected"]
    failures, checks = [], []
    result = {"schedules": tags, "stock_tag": stock_tag, "model": pb_["model"], "batch": batch, "window": window,
              "clocks_hz": list(CLOCKS_HZ)}

    def check(ok, name, detail=None):
        checks.append({"check": name, "passed": bool(ok)})
        if not ok:
            failures.append({"check": name, "detail": detail})
        return bool(ok)

    # ---- plans: the same weights, calibration, prefill and attention schedule; only the linear layers of the
    # ---- decode stream differ
    same = ["window", "batch", "model", "prefill_bytes", "shared_data_bytes", "kv_cache_bytes", "logits_row_bytes",
            "prefill_store_rows", "resolved_scales_sha256", "resolved_scale_count", "model_identity",
            "vector_products_expected", "vector_products_in_decode", "vector_fallback", "expected", "qkt_selection", "tree"]
    plan_diff = [x for k in same for x in differences(pb_.get(k), pc_.get(k), k)]
    bo, co = pb_["wrapper"]["compiler_options"], pc_["wrapper"]["compiler_options"]
    sb, sc = pb_["wrapper"]["stream_gemv"], pc_["wrapper"]["stream_gemv"]
    wb, wc = pb_["wrapper"]["words"], pc_["wrapper"]["words"]
    kb, kc = pb_["wrapper"]["key_prefetch"], pc_["wrapper"]["key_prefetch"]
    option_diff = sorted(k for k in set(bo) | set(co) if bo.get(k) != co.get(k))
    result["plans"] = {
        "baseline_options": bo, "stream_options": co, "options_differing": option_diff,
        "variable_attention_event": {k: plans[k]["wrapper"]["variable_attention_events"]["decode"] for k in plans},
        "key_prefetch": {"baseline": kb, "stream": kc, "identical": kb == kc},
        "stream_gemv": {"baseline": sb, "stream": sc},
        "words": {"baseline": wb, "stream": wc},
        "compiler_dma_load_bytes": {k: plans[k]["wrapper"]["compiler_dma_load_bytes"] for k in plans},
        "compiler_dma_store_bytes": {k: plans[k]["wrapper"]["compiler_dma_store_bytes"] for k in plans},
        "hashes": {k: plans[k]["hashes"] for k in plans},
        "prefill_program_identical": pb_["hashes"]["prefill_instrs"] == pc_["hashes"]["prefill_instrs"],
        "decode_template_identical": pb_["hashes"]["decode_instrs"] == pc_["hashes"]["decode_instrs"],
        "weights_identical": pb_["hashes"]["shared_data"] == pc_["hashes"]["shared_data"],
        "decode_bytes": {k: plans[k]["decode_bytes"] for k in plans},
        "head_products": products, "differences_between_the_plans": plan_diff,
        "attention_sites": {k: len(tables[k]["sites"]) for k in tables},
        "data_base_default": {k: plans[k]["data_base"] for k in plans}, "data_base_used": bases[f"b{batch}"],
        "wrapper_sha256": sorted({plans[k]["wrapper"]["sha256"] for k in plans}),
        "instruction_fields_of_the_compiling_tree": tables["stream"].get("isa"),
    }
    want = {"qkt_vector": True, "variable_attention": True, "key_prefetch": True}
    check(all(bo.get(k) is v for k, v in want.items()) and bo.get("stream_gemv") is False,
          "baseline options: qkt_vector, variable_attention, key_prefetch, no stream_gemv", bo)
    check(all(co.get(k) is v for k, v in want.items()) and co.get("stream_gemv") is True,
          "stream options: qkt_vector, variable_attention, key_prefetch, stream_gemv", co)
    check(option_diff == ["stream_gemv"], "the two compiles differ in stream_gemv only", option_diff)
    check(all(len(e) == 1 and e[0].get("enabled") is True for e in result["plans"]["variable_attention_event"].values()),
          "variable attention reported enabled by the compiler in both schedules")
    check(kb == kc, "key prefetch: the compiler reports the same groups and slots in both schedules", [kb, kc])
    check(pb_["vector_products_in_decode"] == pc_["vector_products_in_decode"] == products
          and not pb_["vector_fallback"] and not pc_["vector_fallback"], "every decode head product on the vector unit")
    check(not plan_diff, "the plans are equal apart from the decode instruction stream and its length", plan_diff[:5])
    check(result["plans"]["weights_identical"] and result["plans"]["prefill_program_identical"],
          "weights and prefill program identical across the plans")
    check(not result["plans"]["decode_template_identical"], "the streaming decode program differs from the baseline's")
    # no silent fallback: what the compiler says it streamed is what the decode stream holds, and nowhere else
    check(sb["events"] == 0 and sb["events_in_prefill"] == 0 and wb["decode"]["matmul"]["stream"] == 0
          and wb["prefill"]["matmul"]["stream"] == 0, "baseline: no streaming event and no MATMUL.S word", sb)
    check(sc["events"] > 0 and sc["events_in_prefill"] == 0 and wc["decode"]["matmul"]["stream"] == sc["events"]
          and wc["prefill"]["matmul"]["stream"] == 0,
          "stream: every streaming event is one MATMUL.S word of the decode stream, none in prefill",
          [sc["events"], wc["decode"]["matmul"], wc["prefill"]["matmul"]])
    check(wb["decode"]["matmul"]["array"] - wc["decode"]["matmul"]["array"] == sc["events"]
          and wb["decode"]["matmul"]["vector"] == wc["decode"]["matmul"]["vector"] == products,
          "stream: each streamed product replaces one array product; vector products unchanged",
          [wb["decode"]["matmul"], wc["decode"]["matmul"]])
    check(sc["weight_bytes"] == sc["model_linear_weight_bytes"],
          "stream: the streamed weight bytes are all linear weights of the model (12 d^2 per layer and the padded head)",
          [sc["weight_bytes"], sc["model_linear_weight_bytes"]])
    if gpt2:
        check(sc["weight_bytes"] == GPT2["linear_weight_bytes"] and products == GPT2["head_products"],
              f"GPT-2 124M: {GPT2['linear_weight_bytes']} streamed weight bytes, {GPT2['head_products']} head products",
              [sc["weight_bytes"], products])
    lb = wb["decode"]["loads_by_buffer"].get(str(ISA["buf_wbuf"]), {"bytes": 0})["bytes"]
    lc = wc["decode"]["loads_by_buffer"].get(str(ISA["buf_wbuf"]), {"bytes": 0})["bytes"]
    result["plans"]["wbuf_load_bytes_in_decode_template"] = {"baseline": lb, "stream": lc, "difference": lb - lc}
    check(lb - lc == sc["weight_bytes"],
          "stream: the WBUF loads of the decode template shrink by exactly the streamed weight bytes", [lb, lc, sc["weight_bytes"]])
    check(result["plans"]["compiler_dma_load_bytes"]["baseline"] == result["plans"]["compiler_dma_load_bytes"]["stream"]
          and result["plans"]["compiler_dma_store_bytes"]["baseline"] == result["plans"]["compiler_dma_store_bytes"]["stream"],
          "the compiler's own DMA load and store byte totals are the same for both schedules",
          [result["plans"]["compiler_dma_load_bytes"], result["plans"]["compiler_dma_store_bytes"]])
    for k in tables:
        check(tables[k]["decode_instrs_sha256"] == plans[k]["hashes"]["decode_instrs"] and tables[k]["decode_window"] == window,
              f"{tags[k]}: table of resizable instructions belongs to this plan")
        isa = tables[k].get("isa") or {}
        check(all(isa.get(n) == ISA[n] for n in ISA),
              f"{tags[k]}: instruction fields read here are those of the compiling tree", isa)
    check(ref["hashes"]["shared_data"] == pb_["hashes"]["shared_data"] and ref.get("complete") is True
          and ref.get("negative_control_changed_logits") is True and ref["model_identity"] == pb_["model_identity"]
          and ref["window"] == window and ref["kv_cache_bytes"] == pb_["kv_cache_bytes"] and ref["batch"] == batch,
          "software history: complete, negative control, same model, weights, batch and cache size")
    if check(stock_plan is not None, "stock plan compiled in this tree"):
        check(ref["hashes"] == stock_plan["hashes"] and stock_plan["wrapper"]["compiler_options"] is None,
              "software history made with the stock program as compiled by this tree", [ref["hashes"], stock_plan["hashes"]])
        check(stock_plan["wrapper"]["words"]["decode"]["matmul"]["stream"] == 0
              and stock_plan["wrapper"]["words"]["decode"]["matmul"]["vector"] == 0, "stock plan: array products only")
    result["software_history"] = {"stock_program_identical_to_this_tree": bool(stock_plan and ref["hashes"] == stock_plan["hashes"]),
                                  "complete": ref.get("complete"), "negative_control_changed_logits":
                                  ref.get("negative_control_changed_logits"), "model_identity": ref["model_identity"],
                                  "checkpoints": {k: v["kv_sha256"] for k, v in ref["checkpoints"].items()}}
    defaults = bases.get("defaults", {}).get(f"b{batch}", {})
    base = bases[f"b{batch}"]
    names = {a.baseline, a.candidate, a.stock}
    check(base == max(defaults.values()) and names <= set(defaults)
          and all(defaults[plans[k]["variant"]] == plans[k]["data_base"] for k in plans),
          "one data address for every schedule: the largest default of the plans compiled here",
          {"bases": bases, "plans": result["plans"]["data_base_default"]})

    # ---- step records of one work folder (one memory speed)
    def read_steps(folder, interval, which):
        steps, blocks = {}, {}
        for key, tag in which.items():
            for f in sorted((folder / "steps" / tag).glob("block_*.json")):
                blk = load(f)
                check(blk["passed"] is True and blk["driver_sha256"] == DRIVER_SHA256,
                      f"interval {interval} {tag} {f.name}: passed flag set, written by the archived driver")
                blocks[(key, blk["block"][0])] = blk
                for i, s in enumerate(blk["steps"]):
                    q = s["position"]
                    steps[(key, q)] = {"record": s, "observed": load(folder / "observed" / tag / f"p{q}.json"),
                                       "runner": load(folder / "attempts" / blk["attempt"] / f"runner_p{q}.json"),
                                       "command": load(folder / "attempts" / blk["attempt"] / f"command_p{q}.json"),
                                       "block": blk["block"], "index": i, "python_peak_rss_bytes": blk["peak_rss_bytes"],
                                       "tag": tag, "folder": folder, "interval": interval}
        return steps, blocks

    stored = {}

    def own_checks(steps, interval):
        """Every step on its own: halt, no fault, no assertion message, finite logits, records agree with outputs."""
        for (key, position), v in sorted(steps.items()):
            s, o, r, h, tag, folder = v["record"], v["observed"], v["runner"], v["record"]["hardware"], v["tag"], v["folder"]
            name = f"interval {interval} {tag} p{position}"
            check(s["passed"] is True, f"{name} passed flag")
            check(r["status"] == "halted" and r["done"] is True and r["fault"] is False and r["fault_code"] == 0
                  and r["timeout"] is False and not r["violations"] and not r["forbidden_overlap_violation"]
                  and r["parse_error"] is None, f"{name} halted without fault or violation")
            so_ = o["simulator_output"]
            check(so_["assertion_failed_lines"] == 0 and so_["error_lines"] == 0 and o["simulator"]["exit_status"] == 0,
                  f"{name}: no assertion or error message from the simulator, exit status 0", so_)
            c = v["command"]
            check("--fast-beats" in c and c[c.index("--beat-interval") + 1] == str(interval)
                  and o["memory_model"]["beat_interval"] == interval,
                  f"{name}: the simulator ran with --fast-beats --beat-interval {interval}", [x for x in c if str(x).startswith("--")])
            logits = (folder / "observed" / tag / f"p{position}.logits.bin").read_bytes()
            kv = zlib.decompress((folder / "observed" / tag / f"p{position}.kv.z").read_bytes())
            code = zlib.decompress((folder / "observed" / tag / f"p{position}.code.z").read_bytes())
            rows = s["stored_rows"]
            check(sha(logits) == h["logits_sha256"] == o["logits_sha256"] and sha(kv) == h["kv_sha256"] == o["kv_sha256"]
                  and o["data_sha256"] == h["data_sha256"] and o["program_sha256"] == s["program_sha256"] == r["program_sha256"]
                  and sha(code) == o["instruction_sha256"] and len(code) == s["instruction_bytes"],
                  f"{name}: stored outputs are the ones the driver recorded")
            words = np.frombuffer(logits, "<f2")
            check(len(kv) == pb_["kv_cache_bytes"] and words.size * 2 == len(logits) and words.size % rows == 0
                  and rows == (batch if position else pb_["prefill_store_rows"]),
                  f"{name}: output sizes", [len(kv), len(logits), rows])
            check(bool(np.isfinite(words).all()) and o["logits_all_finite"], f"{name}: finite logits")
            check(o["weights_region_equals_compiled_weights"] and o["weights_region_sha256"] == s["weights_sha256"]
                  == pb_["hashes"]["shared_data"], f"{name}: weights unchanged by the run")
            check(s["data_base"] == base == o["data_base"], f"{name}: data address {base}", [s["data_base"], o["data_base"]])
            check(s["tokens"] == ref["targets"][str(position)]["tokens"] and len(s["tokens"]) == batch, f"{name}: tokens")
            # the simulator's own counters, read from its raw summary (it leaves out fields whose count is zero)
            b = busy(r)
            sg = {"dispatches": int(r.get("stream_gemv_dispatches", 0)), "beats": int(r.get("stream_gemv_beats", 0)),
                  "busy_cycles": int(r.get("stream_gemv_cycles", 0))}
            ov = int(r.get("vector_dma_overlap_cycles", 0))
            check(o["streaming"]["dispatches"] == sg["dispatches"] and o["streaming"]["beats"] == sg["beats"]
                  and o["streaming"]["busy_cycles"] == sg["busy_cycles"] and o["busy_cycles"] == b
                  and o["overlap"]["vector_dma_overlap_cycles"] == ov and r["cycles"] == h["cycles"]
                  and h["busy_cycles"]["vector"] == b["vector"] and h["busy_cycles"]["array"] == b["array"] + b["stream"],
                  f"{name}: streaming, busy and cycle counters read from the raw simulator summary",
                  [o["streaming"], sg, o["busy_cycles"], b])
            check(b["array"] >= 0 and sg["beats"] <= sg["busy_cycles"] and 16 * sg["dispatches"] <= sg["beats"]
                  and sg["beats"] <= r["dma"]["read_beat_count"] and ov <= b["vector"],
                  f"{name}: streaming beats within streaming busy cycles and DMA read beats; array busy not negative", [sg, b])
            prog = read_program(code)
            want_stream = sc["events"] if (key == "stream" and position > 0) else 0
            want_beats = sc["beats"] if (key == "stream" and position > 0) else 0
            check(prog["stream"]["products"] == want_stream == sg["dispatches"] and prog["stream"]["malformed"] == 0,
                  f"{name}: {want_stream} MATMUL.S words in the stream that ran, each dispatched once",
                  [prog["stream"]["products"], sg["dispatches"], prog["stream"]["malformed_pcs"]])
            check(prog["stream"]["beats"] == want_beats == sg["beats"],
                  f"{name}: {want_beats} streaming beats, as the shapes of the MATMUL.S words give",
                  [prog["stream"]["beats"], sg["beats"]])
            check(("stream_gemv_dispatches" in r) == (want_stream > 0),
                  f"{name}: streaming fields in the simulator summary only where a stream ran",
                  sorted(k for k in r if k.startswith("stream_gemv_")))
            # traffic of the program that ran against the simulator's DMA counters
            want_read = prog["load_bytes"] + prog["stream"]["weight_bytes"]
            check(r["dma"]["read_bytes"] == want_read and r["dma"]["write_bytes"] == prog["stores"]["bytes"]
                  and r["dma"]["accepted_bytes"] == r["dma"]["read_bytes"] + r["dma"]["write_bytes"],
                  f"{name}: DMA bytes are the LOAD, MATMUL.S and STORE bytes of the program that ran",
                  [r["dma"]["read_bytes"], want_read, r["dma"]["write_bytes"], prog["stores"]["bytes"]])
            # WBUF is written by the WBUF loads and, in array attention, by buffer copies of the keys: the writes
            # that are not load beats are compared between the schedules below.
            wbuf_beats = prog["loads_by_buffer"].get("wbuf", {"bytes": 0})["bytes"] // UNIT
            other = r["sram_accesses"]["wbuf"]["writes"] - wbuf_beats
            check(other >= 0, f"{name}: every WBUF load beat of the program that ran is a WBUF write",
                  [r["sram_accesses"]["wbuf"]["writes"], wbuf_beats])
            want_vector = products if (position and key != "stock") else 0
            check(int(r["vector_dispatches"]) == prog["matmul"]["vector"] == want_vector,
                  f"{name}: {want_vector} vector dispatches", [r["vector_dispatches"], prog["matmul"]["vector"]])
            stored[(interval, key, position)] = (logits, kv, code)
            v.update(logit_rows=rows, vocab=words.size // rows, overlap=ov, busy=b, streaming=sg, program=prog,
                     wbuf_load_beats=wbuf_beats, wbuf_writes_not_from_loads=other)

    def continuity(steps, blocks, interval):
        rows = []
        for (key, start), blk in sorted(blocks.items()):
            prev = None
            for s in blk["steps"]:
                if prev is None:
                    want_ = "empty" if start == 0 else ref["checkpoints"][str(start)]["kv_sha256"]
                    source = "empty" if start == 0 else f"software checkpoint after {start} tokens"
                else:
                    want_, source = prev["hardware"]["kv_sha256"], f"this schedule's own hardware output of position {prev['position']}"
                ok = s["input_kv_sha256"] == want_ and s["input_kv_source"] == source
                tag = steps[(key, s["position"])]["tag"]
                rows.append({"interval": interval, "schedule": tag, "position": s["position"],
                             "input_kv_sha256": s["input_kv_sha256"], "source": s["input_kv_source"], "as_required": ok})
                check(ok, f"interval {interval} {tag} p{s['position']}: input cache", [s["input_kv_sha256"], want_])
                prev = s
        return rows

    def compare(steps, interval):
        """Baseline against stream, byte for byte, at every position of one memory speed."""
        rows = []
        positions = sorted({q for (k, q) in steps if k == "baseline"})
        check(positions and sorted(q for (k, q) in steps if k == "stream") == positions,
              f"interval {interval}: the two schedules cover the same positions", positions)
        for position in [q for q in positions if ("stream", q) in steps]:
            f, v = steps[("baseline", position)], steps[("stream", position)]
            (fl, fk, fc), (vl, vk, vc) = stored[(interval, "baseline", position)], stored[(interval, "stream", position)]
            fs, vs, fh, vh, fr, vr = f["record"], v["record"], f["record"]["hardware"], v["record"]["hardware"], f["runner"], v["runner"]
            live = position + 1
            name = f"interval {interval} p{position}"
            row = {"interval": interval, "position": position, "stream": fs["stream"], "live_keys": live if position else None,
                   "tiles": tiles_for(live) if position else None,
                   "logit_rows_compared": f["logit_rows"], "logit_words_compared": len(fl) // 2, "cache_bytes_compared": len(fk),
                   "logits_identical": fl == vl, "cache_identical": fk == vk,
                   "logits_sha256": [fh["logits_sha256"], vh["logits_sha256"]], "kv_sha256": [fh["kv_sha256"], vh["kv_sha256"]],
                   "whole_data_image_identical": fh["data_sha256"] == vh["data_sha256"],
                   "input_cache_identical": fs["input_kv_sha256"] == vs["input_kv_sha256"],
                   "input_source_identical": fs["input_kv_source"] == vs["input_kv_source"],
                   "tokens_identical": fs["tokens"] == vs["tokens"],
                   "weights_identical": fs["weights_sha256"] == vs["weights_sha256"],
                   "data_address_identical": fs["data_base"] == vs["data_base"],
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
            for key in ("logits_identical", "cache_identical", "input_cache_identical", "input_source_identical",
                        "tokens_identical", "weights_identical", "data_address_identical", "software_outputs_identical"):
                check(row[key], f"{name}: {key}", {k: row[k] for k in row if k.startswith("first_")} or None)
            check(row["whole_data_image_identical"] and row["software_image_identical"],
                  f"{name}: the whole data image (scratch included) is identical in hardware and in software",
                  [fh["data_sha256"], vh["data_sha256"]])
            row["cycles"] = [fh["cycles"], vh["cycles"]]
            row["cycles_saved"] = fh["cycles"] - vh["cycles"]
            row["speedup"] = fh["cycles"] / vh["cycles"]
            row["cycle_reduction_percent"] = 100.0 * (fh["cycles"] - vh["cycles"]) / fh["cycles"]
            row["regression"] = vh["cycles"] > fh["cycles"]
            row["tokens_per_second"] = {str(hz): [batch * hz / fh["cycles"], batch * hz / vh["cycles"]] for hz in CLOCKS_HZ}
            row["busy_cycles"] = {k: [f["busy"][k], v["busy"][k]] for k in f["busy"]}
            row["array_utilization"] = [f["busy"]["array"] / fh["cycles"], v["busy"]["array"] / vh["cycles"]]
            row["array_steps"] = [fr["array_steps"], vr["array_steps"]]
            row["systolic_phases"] = {k: [fr["systolic_phases"].get(k), vr["systolic_phases"].get(k)] for k in sorted(fr["systolic_phases"])}
            row["streaming"] = v["streaming"]
            row["streaming_busy_cycles_per_beat"] = v["streaming"]["busy_cycles"] / v["streaming"]["beats"] if v["streaming"]["beats"] else None
            row["vector_dispatches"] = [fr["vector_dispatches"], vr["vector_dispatches"]]
            row["vector_dma_overlap_cycles"] = [f["overlap"], v["overlap"]]
            row["retired_instructions"] = [fr["retired_instructions"], vr["retired_instructions"]]
            row["dma"] = {k: [fr["dma"][k], vr["dma"].get(k)] for k in sorted(fr["dma"])}
            row["dma_fields_differing"] = sorted(k for k in fr["dma"] if fr["dma"][k] != vr["dma"].get(k))
            row["sram_accesses"] = {b_: {k: [fr["sram_accesses"][b_][k], vr["sram_accesses"][b_][k]] for k in ("reads", "writes")}
                                    for b_ in ("abuf", "wbuf", "accum")}
            row["dma_sys_cobusy"] = [fr["port_a"]["dma_sys_cobusy"], vr["port_a"]["dma_sys_cobusy"]]
            row["sync_wait_cycles"] = {k: [fr["sync_wait_cycles"].get(k), vr["sync_wait_cycles"].get(k)]
                                       for k in sorted(set(fr["sync_wait_cycles"]) | set(vr["sync_wait_cycles"]))}
            row["fetch_ar_stall_cycles"] = [fr["fetch_ar_stall_cycles"], vr["fetch_ar_stall_cycles"]]
            row["program_words"] = [f["program"]["words"], v["program"]["words"]]
            row["program_loads_by_buffer"] = [f["program"]["loads_by_buffer"], v["program"]["loads_by_buffer"]]
            row["array_products_in_program"] = [f["program"]["matmul"]["array"], v["program"]["matmul"]["array"]]
            host = {"wall_time_s", "program_sha256"}
            every = differences({k: x for k, x in fr.items() if k not in host}, {k: x for k, x in vr.items() if k not in host})
            row["summary_fields_differing"] = sorted({d[0].split("/")[1] for d in every})
            if position:
                beats = sc["beats"]                 # the plan's: what the compiler says it streamed
                check(not row["program_identical"], f"{name}: the two schedules ran different programs")
                check(fr["dma"]["read_bytes"] == vr["dma"]["read_bytes"] and fr["dma"]["write_bytes"] == vr["dma"]["write_bytes"]
                      and fr["dma"]["accepted_bytes"] == vr["dma"]["accepted_bytes"]
                      and fr["dma"]["read_beat_count"] == vr["dma"]["read_beat_count"]
                      and fr["dma"]["write_beat_count"] == vr["dma"]["write_beat_count"],
                      f"{name}: DMA bytes and beats identical (streaming keeps the DRAM traffic)", row["dma"])
                check(fr["sram_accesses"]["wbuf"]["writes"] - vr["sram_accesses"]["wbuf"]["writes"] == beats,
                      f"{name}: WBUF writes fall by one per streaming beat ({beats})", row["sram_accesses"]["wbuf"])
                row["wbuf_load_beats"] = [f["wbuf_load_beats"], v["wbuf_load_beats"]]
                row["wbuf_writes_not_from_loads"] = [f["wbuf_writes_not_from_loads"], v["wbuf_writes_not_from_loads"]]
                check(f["wbuf_writes_not_from_loads"] == v["wbuf_writes_not_from_loads"]
                      and f["wbuf_load_beats"] - v["wbuf_load_beats"] == beats,
                      f"{name}: the WBUF load beats fall by the streaming beats; the other WBUF writes are unchanged",
                      [row["wbuf_load_beats"], row["wbuf_writes_not_from_loads"]])
                check(fr["sram_accesses"]["wbuf"]["reads"] > vr["sram_accesses"]["wbuf"]["reads"],
                      f"{name}: fewer WBUF reads in the streaming schedule", row["sram_accesses"]["wbuf"])
                check(f["program"]["matmul"]["array"] - v["program"]["matmul"]["array"] == sc["events"] == v["streaming"]["dispatches"],
                      f"{name}: every streaming dispatch stands for one array product of the baseline",
                      row["array_products_in_program"])
                # what is left on the array in the streaming program: the attention-times-value product of each head
                # (its second operand is cache data, not a weight), the word after each "av" site of the site table
                av = sorted(site[0] + 1 for site in tables["stream"]["sites"] if site[1] == "av")
                row["array_products_left_in_stream_program"] = {
                    "count": len(v["program"]["array_pcs"]), "attention_times_value_sites": len(av),
                    "all_are_attention_times_value": v["program"]["array_pcs"] == av}
                check(v["program"]["array_pcs"] == av and len(av) == products,
                      f"{name}: the only products left on the array in the streaming program are the {products} attention-times-value products",
                      row["array_products_left_in_stream_program"])
                check(fr["vector_dispatches"] == vr["vector_dispatches"] == products and f["busy"]["vector"] == v["busy"]["vector"]
                      and f["overlap"] == v["overlap"],
                      f"{name}: attention on the vector unit unchanged (dispatches, busy cycles, key-prefetch overlap)",
                      [row["vector_dispatches"], row["busy_cycles"]["vector"], row["vector_dma_overlap_cycles"]])
                check(f["busy"]["sfu"] == v["busy"]["sfu"] and f["busy"]["helper"] == v["busy"]["helper"],
                      f"{name}: SFU and helper busy cycles unchanged", [row["busy_cycles"]["sfu"], row["busy_cycles"]["helper"]])
                check(f["streaming"]["dispatches"] == 0 and f["busy"]["stream"] == 0, f"{name}: no streaming in the baseline")
                wf, wv = widths(fc, tables["baseline"], live), widths(vc, tables["stream"], live)
                row["widths"] = {"baseline": {k: wf[k] for k in ("sites", "sites_at_width_for_live_keys", "sites_differing_from_template", "load_bytes")},
                                 "stream": {k: wv[k] for k in ("sites", "sites_at_width_for_live_keys", "sites_differing_from_template", "load_bytes")},
                                 "runtime_values": {r_: x["runtime_values"] for r_, x in wv["by_role"].items()}}
                check(wf["all_at_width"] and wf["all_template_outside_field"] and wv["all_at_width"] and wv["all_template_outside_field"]
                      and wf["sites"] == wv["sites"] and wf["by_role"] == wv["by_role"],
                      f"{name}: every resizable attention instruction of both streams at the width for {live} live keys", row["widths"])
                for key, w_, o_ in (("baseline", wf, f["observed"]), ("stream", wv, v["observed"])):
                    ow = o_.get("widths") or {}
                    check(ow.get("every_site_at_width_for_live_keys") is True and ow.get("sites") == w_["sites"]
                          and ow.get("load_bytes_runtime") == w_["load_bytes"]["runtime"],
                          f"{name}: {tags[key]} widths as read by the wrapper with the compiler's decoder agree")
            else:
                check(row["instruction_stream_identical"] and row["program_identical"], f"{name}: prefill, identical program in both schedules")
                check(not every and v["streaming"]["dispatches"] == 0 and fr["vector_dispatches"] == 0,
                      f"{name}: prefill, no streaming, no vector work, every counter identical", every[:5])
            rows.append(row)
        return rows

    work_sets = [(1, work)] + ([(4, Path(a.work_i4))] if a.work_i4 else [])
    all_steps, result["cache_continuity"], result["baseline_against_stream"] = {}, [], {}
    for interval, folder in work_sets:
        steps, blocks = read_steps(folder, interval, tags)
        own_checks(steps, interval)
        result["cache_continuity"] += continuity(steps, blocks, interval)
        result["baseline_against_stream"][str(interval)] = compare(steps, interval)
        all_steps[interval] = steps
    steps1 = all_steps[1]
    positions = sorted({q for (k, q) in steps1 if k == "baseline"})
    decode = [q for q in positions if q > 0 and ("stream", q) in steps1]
    result["positions"] = positions
    if gpt2:
        check(positions == GPT2["positions"], "nine positions per schedule at one cycle per read beat", positions)
        if a.work_i4:
            got = sorted({q for (k, q) in all_steps[4] if k == "baseline"})
            check(set(GPT2["repeat_positions"]) <= set(got), "positions 63 and 511 repeated at four cycles per read beat", got)
    every_step = [v for s in all_steps.values() for v in s.values()]
    runners = {v["record"]["runner"]["sha256"] for v in every_step}
    result["runner"] = {"sha256": sorted(runners),
                        "parameters": every_step[0]["record"]["runner"]["parameters"] if every_step else None}
    check(len(runners) == 1, "one simulator for every step of both schedules and both memory speeds", sorted(runners))
    if a.runner_sha256:
        check(runners == {a.runner_sha256}, "the simulator is the one built from the commit under test", sorted(runners))
    check(all(v["record"]["runner"]["parameters"].get("GEMV_ENABLE") == "1'b1"
              and v["record"]["runner"]["parameters"].get("STREAM_GEMV_ENABLE") == "1'b1"
              and (v["record"]["runner"]["parameters"].get("DRAM_SIZE") == "1073741824" or not gpt2)
              and v["runner"]["configuration"] == {"sfu_synth_mode": 1, "helper_synth_mode": 1, "fetch_buffer_enabled": True}
              for v in every_step),
          "simulator configuration: vector and streaming units explicit, 1 GiB memory, synthesizable helper and SFU, fetch buffer")

    # ---- the same step at the two memory speeds: the results must not depend on the memory speed
    cross = []
    if a.work_i4:
        for (key, q), v4 in sorted(all_steps[4].items()):
            if (key, q) not in steps1:
                check(False, f"{tags[key]} p{q}: run at one cycle per beat present")
                continue
            v1 = steps1[(key, q)]
            (l1, k1, c1), (l4, k4, c4) = stored[(1, key, q)], stored[(4, key, q)]
            r1, r4 = v1["runner"], v4["runner"]
            row = {"schedule": tags[key], "position": q, "logits_identical": l1 == l4, "cache_identical": k1 == k4,
                   "program_identical": v1["record"]["program_sha256"] == v4["record"]["program_sha256"],
                   "input_cache_identical": v1["record"]["input_kv_sha256"] == v4["record"]["input_kv_sha256"],
                   "whole_data_image_identical": v1["record"]["hardware"]["data_sha256"] == v4["record"]["hardware"]["data_sha256"],
                   "cycles": [r1["cycles"], r4["cycles"]], "cycles_ratio": r4["cycles"] / r1["cycles"],
                   "dma_bytes_identical": all(r1["dma"][k] == r4["dma"][k] for k in ("read_bytes", "write_bytes", "accepted_bytes",
                                                                                   "read_beat_count", "write_beat_count")),
                   "retired_instructions_identical": r1["retired_instructions"] == r4["retired_instructions"],
                   "sram_accesses_identical": r1["sram_accesses"] == r4["sram_accesses"],
                   "streaming": [v1["streaming"], v4["streaming"]], "busy_cycles": {k: [v1["busy"][k], v4["busy"][k]] for k in v1["busy"]}}
            for name in ("logits_identical", "cache_identical", "program_identical", "input_cache_identical",
                         "whole_data_image_identical", "dma_bytes_identical", "retired_instructions_identical"):
                check(row[name], f"{tags[key]} p{q}, four against one cycle per read beat: {name}")
            check(v1["streaming"]["dispatches"] == v4["streaming"]["dispatches"] and v1["streaming"]["beats"] == v4["streaming"]["beats"],
                  f"{tags[key]} p{q}, four against one cycle per read beat: streaming dispatches and beats", row["streaming"])
            cross.append(row)
    result["memory_speeds"] = cross

    # ---- the stock program on the same simulator (its program made the software history)
    stock_steps, stock_blocks = read_steps(work, 1, {"stock": stock_tag})
    own_checks(stock_steps, 1)
    result["cache_continuity"] += continuity(stock_steps, stock_blocks, 1)
    off = [q for q in positions if not all(steps1[(k, q)]["record"]["input_equals_reference_history"]
                                           for k in ("baseline", "stream") if (k, q) in steps1)]
    result["positions_off_software_history"] = off
    archived = {}
    if a.archived_steps:
        with open(a.archived_steps, newline="") as handle:
            archived = {int(r["position"]): r for r in csv.DictReader(handle) if r["tag"] == f"b{batch}_{a.stock}"}
    stock_rows = []
    for (_, q), v in sorted(stock_steps.items()):
        s, h, r = v["record"], v["record"]["hardware"], v["runner"]
        sl, sk, _ = stored[(1, "stock", q)]
        row = {"position": q, "cycles": h["cycles"], "vector_dispatches": r["vector_dispatches"],
               "streaming_dispatches": v["streaming"]["dispatches"], "runner_sha256": s["runner"]["sha256"],
               "array_busy": v["busy"]["array"], "input_on_software_history": s["input_equals_reference_history"],
               "hardware_against_plain_software": h["reference_comparison"]}
        for key in ("baseline", "stream"):
            if (key, q) not in steps1:
                continue
            x = steps1[(key, q)]["record"]
            row[f"logits_identical_to_{key}"] = sl == stored[(1, key, q)][0]
            row[f"cache_identical_to_{key}"] = sk == stored[(1, key, q)][1]
            row[f"input_cache_identical_to_{key}"] = s["input_kv_sha256"] == x["input_kv_sha256"]
            row[f"software_outputs_identical_to_{key}"] = (s["software"]["logits_sha256"], s["software"]["kv_sha256"]) == (
                x["software"]["logits_sha256"], x["software"]["kv_sha256"])
        for name, value in row.items():
            if name.startswith(("logits_identical", "cache_identical", "input_cache_identical", "software_outputs_identical")):
                check(value, f"stock p{q}: {name}")
        check(row["vector_dispatches"] == 0 and row["streaming_dispatches"] == 0 and row["runner_sha256"] in runners,
              f"stock p{q}: no vector or streaming work, same simulator")
        if q in archived:
            e = archived[q]
            row["archive"] = {"cycles": int(e["cycles"]), "program_identical": e["program_sha256"] == s["program_sha256"],
                              "logits_identical": e["logits_sha256"] == h["logits_sha256"],
                              "cache_identical": e["kv_sha256"] == h["kv_sha256"],
                              "cycles_identical": int(e["cycles"]) == h["cycles"],
                              "dma_bytes_identical": int(e["dma_accepted_bytes"]) == r["dma"]["accepted_bytes"],
                              "retired_instructions_identical": int(e["retired_instructions"]) == r["retired_instructions"],
                              "array_busy_identical": int(e["array_busy"]) == v["busy"]["array"],
                              "runner_role_in_archive": e["runner_role"]}
        stock_rows.append(row)
    result["stock_program"] = stock_rows
    check(set(off) <= {r["position"] for r in stock_rows}, "a stock record for every position off the software history", off)
    if archived and stock_rows:
        same_program = [r["position"] for r in stock_rows if r.get("archive", {}).get("program_identical")]
        result["stock_against_archive"] = {
            "positions_compared": [r["position"] for r in stock_rows if "archive" in r],
            "positions_with_identical_program": same_program,
            "cycles_identical_at": [r["position"] for r in stock_rows if r.get("archive", {}).get("cycles_identical")],
            "outputs_identical_at": [r["position"] for r in stock_rows if r.get("archive", {}).get("logits_identical")
                                     and r.get("archive", {}).get("cache_identical")],
            "note": "the archived batch-1 array runs of the first package used a simulator without the vector unit, "
                    "built from an earlier commit; an identical program that takes another number of cycles here "
                    "would be a regression of the hardware for stock programs"}
        for r in stock_rows:
            e = r.get("archive")
            if e and e["program_identical"]:
                check(e["cycles_identical"] and e["logits_identical"] and e["cache_identical"] and e["dma_bytes_identical"]
                      and e["retired_instructions_identical"] and e["array_busy_identical"],
                      f"stock p{r['position']}: the archived run of the identical program gave the same cycles, traffic and outputs", e)

    # ---- totals over the decode steps compared (no prefill), one cycle per read beat
    def total(key, fn):
        return sum(fn(steps1[(key, q)]) for q in decode)

    if decode:
        bc, cc = total("baseline", lambda v: v["runner"]["cycles"]), total("stream", lambda v: v["runner"]["cycles"])
        tokens = batch * len(decode)
        result["decode_totals"] = {
            "positions": decode, "steps": len(decode), "tokens": tokens, "memory": "one core cycle per 16-byte read beat",
            "baseline_cycles": bc, "stream_cycles": cc, "cycles_saved": bc - cc,
            "speedup_baseline_over_stream": bc / cc, "cycle_reduction_percent": 100.0 * (bc - cc) / bc,
            "baseline_cycles_per_token": bc / tokens, "stream_cycles_per_token": cc / tokens,
            "busy_cycles": {k: [total("baseline", lambda v, k=k: v["busy"][k]), total("stream", lambda v, k=k: v["busy"][k])]
                            for k in ("systolic_total", "array", "stream", "vector", "sfu", "helper")},
            "streaming": {k: total("stream", lambda v, k=k: v["streaming"][k]) for k in ("dispatches", "beats", "busy_cycles")},
            "array_steps": [total("baseline", lambda v: v["runner"]["array_steps"]), total("stream", lambda v: v["runner"]["array_steps"])],
            "dma": {k: [total("baseline", lambda v, k=k: v["runner"]["dma"][k]), total("stream", lambda v, k=k: v["runner"]["dma"][k])]
                    for k in sorted(steps1[("baseline", decode[0])]["runner"]["dma"])},
            "sram_accesses": {b_: {k: [total("baseline", lambda v, b_=b_, k=k: v["runner"]["sram_accesses"][b_][k]),
                                       total("stream", lambda v, b_=b_, k=k: v["runner"]["sram_accesses"][b_][k])]
                                   for k in ("reads", "writes")} for b_ in ("abuf", "wbuf", "accum")},
            "retired_instructions": [total("baseline", lambda v: v["runner"]["retired_instructions"]),
                                     total("stream", lambda v: v["runner"]["retired_instructions"])],
            "vector_dispatches": [total("baseline", lambda v: v["runner"]["vector_dispatches"]),
                                  total("stream", lambda v: v["runner"]["vector_dispatches"])],
            "vector_dma_overlap_cycles": [total("baseline", lambda v: v["overlap"]), total("stream", lambda v: v["overlap"])],
            "tokens_per_second": {str(hz): {"baseline": tokens * hz / bc, "stream": tokens * hz / cc} for hz in CLOCKS_HZ},
            "simulator_wall_seconds": {k: total(k, lambda v: v["record"]["hardware"]["wall_time_s"]) for k in ("baseline", "stream")},
            "simulator_user_seconds": {k: total(k, lambda v: v["observed"]["simulator"]["user_seconds"]) for k in ("baseline", "stream")},
            "positions_where_stream_is_slower": [r["position"] for r in result["baseline_against_stream"]["1"] if r["regression"]],
            "note": "chip cycles are deterministic counters of the simulated design with an ideal memory of one "
                    "16-byte beat per cycle; tokens per second are those cycles at an assumed clock, not a timing "
                    "result; wall and CPU seconds are this host's simulator speed and say nothing about the chip",
        }
        if gpt2:
            check(len(decode) == 8, "eight decode steps compared", decode)
    result["regressions"] = {str(i): [r["position"] for r in rows if r["regression"]]
                             for i, rows in result["baseline_against_stream"].items()}

    # ---- per-step table
    rows_all = [(i, k, q, v) for i, s in all_steps.items() for (k, q), v in s.items()] + [(1, "stock", q, v) for (_, q), v in stock_steps.items()]
    waits = sorted({k for _, _, _, v in rows_all for k in v["runner"]["sync_wait_cycles"]})
    fields = ["beat_interval", "schedule", "tag", "block_start", "position", "stream", "live_keys", "tiles", "cycles",
              "baseline_cycles", "cycles_saved", "speedup", "cycle_reduction_percent",
              *[f"tokens_per_s_at_{hz}_hz" for hz in CLOCKS_HZ],
              "systolic_busy_total", "array_busy", "stream_busy", "vector_busy", "sfu_busy", "helper_busy", "array_utilization",
              "array_steps", "stream_dispatches", "stream_beats", "stream_busy_per_beat", "vector_dispatches",
              "vector_dma_overlap_cycles", "retired_instructions",
              "dma_read_bytes", "dma_write_bytes", "dma_accepted_bytes", "dma_read_beats", "dma_write_beats", "dma_read_bursts",
              "dma_write_bursts", "dma_bytes_per_cycle", "dma_sys_cobusy",
              "wbuf_reads", "wbuf_writes", "abuf_reads", "abuf_writes", "accum_reads", "accum_writes",
              *["sync_wait_" + k for k in waits], "fetch_ar_stall_cycles", "instruction_words",
              "simulator_wall_seconds", "simulator_user_seconds", "simulator_peak_rss_bytes",
              "simulator_peak_rss_source", "driver_python_peak_rss_bytes_block", "software_seconds", "program_sha256",
              "logits_sha256", "kv_sha256", "data_sha256", "input_kv_sha256", "input_kv_source", "input_on_software_history",
              "hw_image_equals_plain_software", "hw_logits_equal_plain_software", "hw_cache_equals_plain_software",
              "gelu_words_differing", "gelu_max_fp16_units", "logit_words_differing", "logit_max_fp16_units",
              "top1_changed_rows", "cache_bytes_differing"]
    order = {"baseline": 0, "stream": 1, "stock": 2}
    table_rows = []
    for interval, key, position, v in sorted(rows_all, key=lambda t: (t[0], order[t[1]], t[2])):
        s, h, o, r = v["record"], v["record"]["hardware"], v["observed"], v["runner"]
        d = h.get("difference_from_software") or {}
        base_step = all_steps[interval].get(("baseline", position))
        base_cycles = base_step["runner"]["cycles"] if base_step else ""
        cand = key == "stream" and base_cycles != ""
        mem = memory.get(str(interval), {}).get(v["tag"], {}).get(str(position), {})
        sg, b = v["streaming"], v["busy"]
        table_rows.append({
            "beat_interval": interval, "schedule": key, "tag": v["tag"], "block_start": v["block"][0], "position": position,
            "stream": s["stream"], "live_keys": position + 1 if position else "",
            "tiles": tiles_for(position + 1) if position else "", "cycles": r["cycles"], "baseline_cycles": base_cycles,
            "cycles_saved": base_cycles - r["cycles"] if cand else "",
            "speedup": round(base_cycles / r["cycles"], 6) if cand else "",
            "cycle_reduction_percent": round(100.0 * (base_cycles - r["cycles"]) / base_cycles, 4) if cand else "",
            **{f"tokens_per_s_at_{hz}_hz": round(batch * hz / r["cycles"], 4) for hz in CLOCKS_HZ},
            "systolic_busy_total": b["systolic_total"], "array_busy": b["array"], "stream_busy": b["stream"],
            "vector_busy": b["vector"], "sfu_busy": b["sfu"], "helper_busy": b["helper"],
            "array_utilization": round(b["array"] / r["cycles"], 6), "array_steps": r["array_steps"],
            "stream_dispatches": sg["dispatches"], "stream_beats": sg["beats"],
            "stream_busy_per_beat": round(sg["busy_cycles"] / sg["beats"], 6) if sg["beats"] else "",
            "vector_dispatches": r["vector_dispatches"], "vector_dma_overlap_cycles": v["overlap"],
            "retired_instructions": r["retired_instructions"],
            "dma_read_bytes": r["dma"]["read_bytes"], "dma_write_bytes": r["dma"]["write_bytes"],
            "dma_accepted_bytes": r["dma"]["accepted_bytes"], "dma_read_beats": r["dma"]["read_beat_count"],
            "dma_write_beats": r["dma"]["write_beat_count"], "dma_read_bursts": r["dma"]["read_burst_count"],
            "dma_write_bursts": r["dma"]["write_burst_count"],
            "dma_bytes_per_cycle": round(r["dma"]["accepted_bytes"] / r["cycles"], 6),
            "dma_sys_cobusy": r["port_a"]["dma_sys_cobusy"],
            "wbuf_reads": r["sram_accesses"]["wbuf"]["reads"], "wbuf_writes": r["sram_accesses"]["wbuf"]["writes"],
            "abuf_reads": r["sram_accesses"]["abuf"]["reads"], "abuf_writes": r["sram_accesses"]["abuf"]["writes"],
            "accum_reads": r["sram_accesses"]["accum"]["reads"], "accum_writes": r["sram_accesses"]["accum"]["writes"],
            **{"sync_wait_" + k: r["sync_wait_cycles"].get(k, 0) for k in waits},
            "fetch_ar_stall_cycles": r["fetch_ar_stall_cycles"], "instruction_words": v["program"]["words"],
            "simulator_wall_seconds": round(h["wall_time_s"], 1),
            "simulator_user_seconds": round(o["simulator"]["user_seconds"], 1),
            # Not the wrapper's ru_maxrss of the child: on Linux that figure also carries the resident size of
            # the forking driver at the exec, so it overstates the simulator several times over.
            "simulator_peak_rss_bytes": mem.get("bytes", ""), "simulator_peak_rss_source": mem.get("source", "not measured"),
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
            "cache_bytes_differing": d.get("cache", {}).get("differing_bytes", 0)})
    with open(out / "steps.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)
    # The GELU-band diagnostic of each hardware run against the plain software run of its own program, kept apart
    # from the schedule comparison: no band applies between the two hardware schedules.
    result["plain_software_differences"] = [
        {"interval": i, "schedule": v["tag"], "position": q, "comparison": v["record"]["hardware"]["reference_comparison"],
         "difference": v["record"]["hardware"].get("difference_from_software")}
        for i, k, q, v in sorted(rows_all, key=lambda t: (t[0], order[t[1]], t[2])) if not v["record"]["hardware"]["equals_software_data"]]
    result["software_equivalence"] = {
        "steps": len(rows_all),
        "hardware_image_equals_plain_software": sum(1 for *_, v in rows_all if v["record"]["hardware"]["equals_software_data"]),
        "scratch_differences_only": sum(1 for *_, v in rows_all if not v["record"]["hardware"]["equals_software_data"]
                                        and v["record"]["hardware"]["equals_software_logits"] and v["record"]["hardware"]["equals_software_cache"]),
        "logits_or_cache_differ": sum(1 for *_, v in rows_all if not (v["record"]["hardware"]["equals_software_logits"]
                                                                      and v["record"]["hardware"]["equals_software_cache"])),
        "largest_gelu_difference_fp16_units": max([(v["record"]["hardware"].get("difference_from_software") or {}).get("gelu", {}).get("max_fp16_units", 0)
                                                   for *_, v in rows_all] or [0]),
        "gelu_band_fp16_units": sorted({(v["record"]["hardware"].get("difference_from_software") or {}).get("gelu_band_fp16_units")
                                        for *_, v in rows_all} - {None}),
        "software_run_on_history_equals_history": all(v["record"]["software_equals_reference_history"] for *_, v in rows_all
                                                      if v["record"]["input_equals_reference_history"]),
        "note": "every hardware step is compared by the driver with the software model's run of the identical "
                "program image; an image that differs is accepted only if the software model reproduces it bit "
                "for bit once the hardware's GELU outputs are substituted, and no GELU output is further than the "
                "band from the model's"}
    for *_, v in rows_all:
        h = v["record"]["hardware"]
        if not h["equals_software_data"]:
            d = h.get("difference_from_software") or {}
            check(d.get("companion_equals_hardware_data") is True
                  and d.get("gelu", {}).get("max_fp16_units", 99) <= d.get("gelu_band_fp16_units", 0),
                  f"interval {v['interval']} {v['tag']} p{v['record']['position']}: difference from plain software is the GELU band "
                  f"(companion run reproduces the hardware image)", d.get("gelu"))
    result["blocks_run"] = {str(i): {tags[k]: sorted({v["block"][0] for (kk, _), v in s.items() if kk == k}) for k in tags}
                            for i, s in all_steps.items()}
    result["simulator_memory"] = {"note": "peak resident memory of the simulator process, measured outside the wrapper",
                                  "by_interval_schedule_and_position": memory}
    result["checks_run"] = len(checks)
    result["checks_failed"] = len(failures)
    result["checks"] = checks
    result["failures"] = failures
    compared = [r for rows in result["baseline_against_stream"].values() for r in rows]
    result["schedules_match"] = bool(compared) and all(r["logits_identical"] and r["cache_identical"] for r in compared)
    result["passed"] = not failures
    save(out / "comparison.json", result)
    print(f"verify: {len(rows_all)} step records, {len(compared)} comparisons between the schedules, "
          f"{len(checks)} checks, {len(failures)} failed")
    for f in failures[:25]:
        print("  FAILED:", f["check"], "" if f["detail"] is None else json.dumps(f["detail"])[:300])
    if decode:
        t = result["decode_totals"]
        print(f"decode cycles over {t['steps']} steps: baseline {t['baseline_cycles']}, stream {t['stream_cycles']}, "
              f"speedup {t['speedup_baseline_over_stream']:.4f}, reduction {t['cycle_reduction_percent']:.2f}%, "
              f"streaming busy {t['streaming']['busy_cycles']} for {t['streaming']['beats']} beats")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
