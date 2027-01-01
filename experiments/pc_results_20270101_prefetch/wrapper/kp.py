#!/usr/bin/env python3
"""External wrapper around the archived section 4 driver for the matched comparison of the serial and the
key-prefetch vector attention schedule on trained GPT-2 124M.  Adapted from wrapper/va.py of the
variable-attention validation (experiments/pc_results_20261231_varattn).

The archived driver (experiments/pc_results_20261230/section4/driver/s4.py, version 3) is loaded unchanged from
its archived path, so the digest it writes into every record stays its own.  This file only

  * registers two schedules with the stock tree and runner settings of the driver's "vector" schedule:
      "variable"  CompilerOptions(qkt_vector=True, variable_attention=True, key_prefetch=False)   (serial control)
      "prefetch"  CompilerOptions(qkt_vector=True, variable_attention=True, key_prefetch=True)
    and compiles both through the driver's compile_logged;
  * checks, at every compile, the compiler's variable_attention and key_prefetch events: variable attention is
    enabled, every head product of the decode stream is a vector product, the serial schedule has no key
    prefetch, and in the prefetch schedule every packed group has a second key slot (no silent fallback);
  * writes, per schedule, the table of resizable instructions of its own decode stream;
  * observes each hardware run without changing it: reads the instruction widths out of the image that ran,
    saves the logical logits rows, the complete cache and the instruction stream, reads the simulator's
    vector/DMA overlap counter from the raw summary (the driver's own record drops fields it does not know),
    counts assertion messages in the simulator's output and measures the simulator process's CPU time.

None of the driver's own checks (software run of the same image, software history, cache hand-over between the
steps of a block, GELU companion, summary) is removed or relaxed.  "array" is the driver's stock compile, untouched.

  kp.py -- <s4.py arguments>

Run it as the archived scripts ran the driver: from the root of the source tree, with
PYTHONPATH=<tree>/software:<tree>/experiments/attention.  The stored records and outputs are compared afterwards by
kp_verify.py, which uses neither the driver nor the compiler.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

DRIVER_REL = "experiments/pc_results_20261230/section4/driver/s4.py"
DRIVER_SHA256 = "09d3f7bcb743109fb6f5cff23ad2e68af12a85dfef99a24a88b8c2631b3f2ae6"
# The two schedules compared here.  Any other schedule is compiled by the driver itself.
SCHEDULES = {"variable": {"qkt_vector": True, "variable_attention": True, "key_prefetch": False},
             "prefetch": {"qkt_vector": True, "variable_attention": True, "key_prefetch": True}}
STATE = {}


class Failed(RuntimeError):
    pass


def need(condition, message):
    if not condition:
        raise Failed("CHECK FAILED: " + str(message))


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
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def tiles_for(live_keys: int) -> int:
    """16-key tiles covering the live keys: taccel.compiler.tiler pad_dim(live) // TILE."""
    return (live_keys + 15) // 16


def run_length(values):
    out = []
    for x in values:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


# ---------------------------------------------------------------------------------------------------------------
# driver: the archived driver with the two explicit schedules and an observer on each hardware run
class Child:
    """Stands in for the `subprocess` module inside tools.optimization_matrix while one simulator runs: the same
    command, files and timeout, but reaped with wait4 so that this child's own CPU time is known.  (Its ru_maxrss
    is not recorded: on Linux it also carries the memory of the forking driver.  The simulator's peak memory is
    measured from outside, scripts/35_simulator_memory.py.)"""

    def __init__(self, out):
        self.out = out

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, command, *, stdout=None, stderr=None, timeout=None):
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        expired = threading.Event()

        def stop():
            expired.set()
            process.kill()

        timer = threading.Timer(timeout, stop) if timeout else None
        if timer:
            timer.start()
        try:
            _, status, usage = os.wait4(process.pid, 0)
        finally:
            if timer:
                timer.cancel()
        process.returncode = os.waitstatus_to_exitcode(status)
        if expired.is_set():
            raise subprocess.TimeoutExpired(command, timeout)
        self.out.update(user_seconds=usage.ru_utime, system_seconds=usage.ru_stime, exit_status=process.returncode)
        return process


def compile_check(s4, tiny, name, batch, options, window):
    """The compiler's own account of this compile, and the checks the comparison rests on."""
    from dataclasses import asdict
    from taccel.assembler.assembler import ProgramBundle
    from taccel.compiler.variable_attention import VariableAttentionBundle
    b, c = tiny.build.bundle, tiny.config
    products = int(c.n_layer) * int(c.n_head) * batch

    def events(kind):
        return {s: [e for e in getattr(tiny.build, s + "_codegen").compilation_metrics().get("optimization_events", [])
                    if e.get("kind") == kind] for s in ("prefill", "decode")}

    variable, prefetch = events("variable_attention"), events("key_prefetch")
    vectors = s4.scan(b.decode_instrs)["vector_matmul"]
    groups = prefetch["decode"]
    summary = {"groups": len(groups), "groups_with_second_slot": sum(1 for e in groups if e.get("enabled") is True),
               "prefetched_heads": sum(int(e.get("prefetched_heads", 0)) for e in groups),
               "prefetched_heads_per_group": run_length([int(e.get("prefetched_heads", 0)) for e in groups]),
               "slot_bytes": sorted({int(e["slot_bytes"]) for e in groups}),
               "first_event": groups[0] if groups else None, "events_in_prefill": len(prefetch["prefill"])}
    out = {"schedule": name, "compiler_options": None if options is None else asdict(options),
           "variable_attention_events": variable, "key_prefetch": summary, "bundle_class": type(b).__name__,
           "head_products": products, "vector_products_in_decode": vectors, "decode_instrs_sha256": sha(b.decode_instrs)}
    need(not variable["prefill"] and not prefetch["prefill"], f"{name}: an attention event in the prefill stream")
    if name in SCHEDULES:
        need(len(variable["decode"]) == 1 and variable["decode"][0].get("enabled") is True,
             f"{name}: the compiler did not report variable attention as enabled: {variable['decode']}")
        event = variable["decode"][0]
        need(isinstance(b, VariableAttentionBundle) and b.decode_window == window == event["keys"],
             f"{name}: decode window {getattr(b, 'decode_window', None)}, event {event}, expected {window}")
        need(event["heads"] == products and event["sites"] == len(b.attention_sites),
             f"{name}: event {event}, {products} head products, {len(b.attention_sites)} sites")
        need(vectors == products, f"{name}: {vectors} of {products} decode products on the vector unit")
        out["attention_sites"] = len(b.attention_sites)
        if SCHEDULES[name]["key_prefetch"]:
            # No silent fallback: a group without room for a second key slot keeps the serial order.  Each group
            # with a second slot prefetches all of its heads but the first, so over all groups the prefetched
            # heads and the groups together are the head products.
            need(groups and summary["groups_with_second_slot"] == len(groups),
                 f"{name}: {summary['groups_with_second_slot']} of {len(groups)} packed groups have a second key slot")
            need(summary["prefetched_heads"] + len(groups) == products and summary["prefetched_heads"] > 0,
                 f"{name}: {summary['prefetched_heads']} prefetched heads in {len(groups)} groups, {products} products")
            need(len(summary["slot_bytes"]) == 1, f"{name}: key slot sizes {summary['slot_bytes']}")
        else:
            need(not groups, f"{name}: key_prefetch events in the serial schedule: {groups[:2]}")
    else:
        need(not variable["decode"] and not groups, f"{name}: unexpected attention events")
        need(type(b) is ProgramBundle, f"{name}: bundle class {type(b).__name__}")
        need(vectors == 0, f"{name}: {vectors} vector products in a stock program")
    return out


def site_table(tiny):
    """Every resizable instruction of this schedule's decode stream: PC, role, field, units per tile and the
    full-width word.  Roles come from the code generator, the rest from the bundle.  The instruction field
    positions of this tree are recorded so that the verifier's own constants can be checked against them."""
    from taccel.isa import opcodes
    from taccel.isa.encoding import encode
    b, cg = tiny.build.bundle, tiny.build.decode_codegen
    roles = {}
    for role, pc, _ in cg.attention_sites:
        need(pc not in roles, f"two roles at decode PC {pc}")
        roles[int(pc)] = str(role)
    need(sorted(roles) == sorted(int(s.pc) for s in b.attention_sites), "site PCs of bundle and code generator differ")
    rows = []
    for s in b.attention_sites:
        word = encode(s.template)
        need(bytes(b.decode_instrs[8 * s.pc:8 * s.pc + 8]) == word, f"template word at decode PC {s.pc}")
        rows.append([int(s.pc), roles[int(s.pc)], s.field, int(s.units_per_tile), word.hex(),
                     int(getattr(s.template, s.field))])
    isa = {"opcode_shift": int(opcodes.OPCODE_SHIFT), "load": int(opcodes.Opcode.LOAD), "matmul": int(opcodes.Opcode.MATMUL),
           "config_tile": int(opcodes.Opcode.CONFIG_TILE), "m_sram_off_shift": int(opcodes.M_SRAM_OFF_SHIFT),
           "m_buf_id_shift": int(opcodes.M_BUF_ID_SHIFT), "r_src2_off_shift": int(opcodes.R_SRC2_OFF_SHIFT),
           "buf_wbuf": int(opcodes.BUF_WBUF), "wbuf_bytes": int(opcodes.WBUF_SIZE), "sync": int(opcodes.Opcode.SYNC),
           "m_xfer_len_shift": int(opcodes.M_XFER_LEN_SHIFT), "r_src2_buf_shift": int(opcodes.R_SRC2_BUF_SHIFT),
           "r_sreg_shift": int(opcodes.R_SREG_SHIFT), "c_n_shift": int(opcodes.C_N_SHIFT), "c_k_shift": int(opcodes.C_K_SHIFT),
           "vector_escape": [int(x) for x in opcodes.MATMUL_VECTOR_ESCAPE]}
    return {"decode_instrs_sha256": sha(b.decode_instrs), "decode_window": int(b.decode_window), "isa": isa,
            "columns": ["pc", "role", "field", "units_per_tile", "template_word", "template_value"], "sites": rows}


def read_widths(code, table, live_keys):
    """What the attention sites of the instruction stream that ran hold, per role, against the full-width template
    and against the width the live keys need.  One transfer unit of a LOAD is 16 bytes."""
    from taccel.isa.encoding import decode
    tiles, out, changed = tiles_for(live_keys), {}, 0
    load_units = {"template": 0, "runtime": 0}
    for pc, role, field, units, template_word, template_value in table["sites"]:
        word = code[8 * pc:8 * pc + 8]
        value = int(getattr(decode(word), field))
        needed = min(tiles * units, template_value) if field == "xfer_len" else tiles - 1
        r = out.setdefault(role, {"field": field, "sites": 0, "runtime_values": {}, "template_values": {},
                                  "values_for_live_keys": {}, "sites_at_width_for_live_keys": 0,
                                  "sites_equal_to_template": 0})
        r["sites"] += 1
        for key, x in (("runtime_values", value), ("template_values", template_value), ("values_for_live_keys", needed)):
            r[key][str(x)] = r[key].get(str(x), 0) + 1
        r["sites_at_width_for_live_keys"] += value == needed
        r["sites_equal_to_template"] += word.hex() == template_word
        changed += word.hex() != template_word
        if field == "xfer_len":
            load_units["template"] += template_value
            load_units["runtime"] += value
    sites = len(table["sites"])
    return {"live_keys": live_keys, "tiles": tiles, "full_tiles": tiles_for(table["decode_window"]), "sites": sites,
            "by_role": out, "sites_differing_from_template": changed,
            "every_site_at_width_for_live_keys": all(r["sites_at_width_for_live_keys"] == r["sites"] for r in out.values()),
            "every_site_equals_template": changed == 0,
            "load_bytes_template": 16 * load_units["template"], "load_bytes_runtime": 16 * load_units["runtime"],
            "load_bytes_saved_against_template": 16 * (load_units["template"] - load_units["runtime"])}


def install(s4):
    import numpy as np
    import tools.optimization_matrix as matrix
    from taccel.compiler.options import CompilerOptions
    plain_build, plain_record, plain_run = s4.build_variant, s4.compile_record, matrix.run_preserved
    for name, flags in SCHEDULES.items():
        need(name not in s4.VARIANTS, f"the driver already has a schedule named {name}")
        s4.VARIANTS[name] = dict(s4.VARIANTS["vector"], variable_attention=flags["variable_attention"],
                                 key_prefetch=flags["key_prefetch"])
    options_of = {}

    def build_variant(args, model, name, batch):
        if name in SCHEDULES:
            v = s4.VARIANTS[name]
            s4.require_tree(args, v["tree"])
            s4.set_pilot_env(v)
            options = CompilerOptions(**SCHEDULES[name])
            started = time.monotonic()
            tiny = s4.compile_logged(model, batch, options=options)
            seconds = time.monotonic() - started
        else:
            options = None
            tiny, seconds = plain_build(args, model, name, batch)
        check = compile_check(s4, tiny, name, batch, options, model.window)
        options_of[id(tiny)] = check
        STATE.update(tiny=tiny, name=name, check=check, work=Path(args.work))
        return tiny, seconds

    def compile_record(args, model, name, batch, tiny, seconds):
        record, scans = plain_record(args, model, name, batch, tiny, seconds)
        record["wrapper"] = {"sha256": sha_file(__file__), **options_of[id(tiny)]}
        if name in SCHEDULES:
            save(Path(args.work) / "plan" / f"sites_b{batch}_{name}.json", site_table(tiny))
        return record, scans

    def run_preserved(rtl, pb, layout, out, **options):
        child = {}
        matrix.subprocess = Child(child)
        try:
            stats, raw = plain_run(rtl, pb, layout, out, **options)
        finally:
            matrix.subprocess = subprocess
        tiny, work, tag = STATE["tiny"], STATE["work"], STATE["tag"]
        position = int(layout["positions"][0])
        stream = "prefill" if position == 0 else "decode"
        need(stream == "decode" or layout["positions"] == [0] * len(layout["positions"]), "prefill positions")
        folder = work / "observed" / tag
        folder.mkdir(parents=True, exist_ok=True)
        view = memoryview(raw)
        start, stride, vocab = layout["logits_offset"], layout["logits_row_bytes"], layout["vocab_size"]
        logits = b"".join(bytes(view[start + r * stride:start + r * stride + 2 * vocab]) for r in range(layout["rows"]))
        kv = view[layout["kv_offset"]:layout["kv_offset"] + layout["kv_bytes"]]
        weights = tiny.build.bundle.shared_data
        code = bytes(pb.instructions)
        (folder / f"p{position}.logits.bin").write_bytes(logits)
        (folder / f"p{position}.kv.z").write_bytes(zlib.compress(kv, 1))
        (folder / f"p{position}.code.z").write_bytes(zlib.compress(code, 6))
        # The simulator's own output: an assertion that fails prints "%Error: ... Assertion failed in ..." and the
        # run exits non-zero (the driver then stops).  Count such lines anyway, and keep any output there was.
        text = {}
        for name in ("stdout.log", "stderr.log"):
            data = (Path(out) / name).read_bytes() if (Path(out) / name).is_file() else b""
            text[name] = data
            if data:
                (folder / f"p{position}.{name}").write_bytes(data[:1 << 20])
        joined = b"\n".join(text.values())
        record = {
            "tag": tag, "schedule": STATE["name"], "position": position, "stream": stream,
            "live_keys": position + 1, "tiles": tiles_for(position + 1),
            "wrapper_sha256": sha_file(__file__), "compile": STATE["check"],
            "program_sha256": stats["program_sha256"], "instruction_sha256": sha(code),
            "instruction_words": len(code) // 8, "data_base": int(pb.data_base),
            "data_sha256": sha(view), "logits_sha256": sha(logits), "logits_bytes": len(logits),
            "logits_rows": int(layout["rows"]), "kv_sha256": sha(kv), "kv_bytes": len(kv),
            "logits_all_finite": bool(np.isfinite(np.frombuffer(logits, "<f2")).all()),
            "weights_bytes": len(weights), "weights_region_sha256": sha(view[:len(weights)]),
            "weights_region_equals_compiled_weights": view[:len(weights)] == weights,
            "runner": {k: stats.get(k) for k in ("status", "done", "fault", "fault_code", "timeout", "parse_error",
                                                 "violations", "forbidden_overlap_violation")},
            "overlap": {"vector_dma_overlap_cycles": int(stats.get("vector_dma_overlap_cycles", 0)),
                        "field_in_summary": "vector_dma_overlap_cycles" in stats,
                        "dma_sys_cobusy": int(stats["port_a"]["dma_sys_cobusy"]),
                        "vector_busy_cycles": int(stats["vector_busy_cycles"])},
            "simulator_output": {"stdout_bytes": len(text["stdout.log"]), "stderr_bytes": len(text["stderr.log"]),
                                 "assertion_failed_lines": joined.count(b"Assertion failed"),
                                 "error_lines": joined.count(b"%Error")},
            "simulator": {"wall_seconds": stats["wall_time_s"], **child},
            "python_peak_rss_bytes_so_far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        sites = work / "plan" / f"sites_b{STATE['batch']}_{STATE['name']}.json"
        if stream == "decode" and STATE["name"] in SCHEDULES and sites.is_file():
            table = load(sites)
            if table["decode_instrs_sha256"] == STATE["check"]["decode_instrs_sha256"]:
                record["widths"] = read_widths(code, table, position + 1)
            else:
                record["widths_not_read"] = "the table of resizable instructions is not of this compile"
        save(folder / f"p{position}.json", record)
        del view, kv
        return stats, raw

    s4.build_variant, s4.compile_record, matrix.run_preserved = build_variant, compile_record, run_preserved


def run(argv):
    need(argv[:1] == ["--"], "usage: kp.py -- <s4.py arguments>")
    rest = argv[1:]

    def value(flag):
        return rest[rest.index(flag) + 1] if flag in rest else None

    src = Path(value("--stock-src")).resolve()
    need(Path.cwd().resolve() == src, "run from the root of the source tree")
    path = src / DRIVER_REL
    need(sha_file(path) == DRIVER_SHA256, "the section 4 driver is not the archived version 3")
    spec = importlib.util.spec_from_file_location("s4", path)
    s4 = importlib.util.module_from_spec(spec)
    sys.modules["s4"] = s4
    spec.loader.exec_module(s4)
    need(s4.DRIVER_SHA256 == DRIVER_SHA256 and s4.DRIVER_VERSION == 3, "driver identity")
    role = value("--runner-role")
    STATE.update(batch=int(value("--batch") or 0),
                 tag=f"b{value('--batch')}_{value('--variant')}" + (f"@{role}" if role else ""))
    install(s4)
    sys.argv = [str(path), *rest]
    s4.main()
    return 0


def main():
    if "--" not in sys.argv:
        sys.exit(__doc__)
    try:
        return run(sys.argv[1:])
    except Failed as failure:
        print(failure, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
