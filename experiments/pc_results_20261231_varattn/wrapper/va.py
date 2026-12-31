#!/usr/bin/env python3
"""External wrapper around the archived section 4 driver for the matched comparison of the fixed and the
variable-length vector attention schedule on trained GPT-2 124M.

The archived driver (experiments/pc_results_20261230/section4/driver/s4.py, version 3) is loaded unchanged from
its archived path, so the digest it writes into every record stays its own.  This file only

  * registers a schedule "variable" with the stock tree and runner settings of the driver's "vector" schedule;
  * compiles "vector" with CompilerOptions(qkt_vector=True, variable_attention=False) and "variable" with
    CompilerOptions(qkt_vector=True, variable_attention=True), both through the driver's compile_logged;
  * checks, at every compile, the compiler's variable_attention event and that every head product of the decode
    stream is a vector product;
  * observes each hardware run without changing it: reads the instruction widths out of the image that ran,
    saves the logical logits rows and the complete cache, measures the simulator process's own peak memory and
    CPU time, and can keep one run's program and dump.

None of the driver's own checks (software run of the same image, software history, cache hand-over between the
steps of a block, GELU companion, summary) is removed or relaxed.  "array" is the driver's stock compile, untouched.

  va.py [--keep DIR --keep-tag TAG --keep-position P] -- <s4.py arguments>

Run it as the archived scripts ran the driver: from the root of the source tree, with
PYTHONPATH=<tree>/software:<tree>/experiments/attention.  The stored records and outputs are compared afterwards by
va_verify.py, which uses neither the driver nor the compiler.
"""
from __future__ import annotations

import argparse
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
# variable_attention for the two vector schedules.  Any other schedule is compiled by the driver itself.
SCHEDULES = {"vector": False, "variable": True}
KEPT_FILES = ("program.bin", "dram.raw", "runner.json", "layout.json", "command.json", "storage.json",
              "stdout.log", "stderr.log")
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


# ---------------------------------------------------------------------------------------------------------------
# driver: the archived driver with the two explicit vector schedules and an observer on each hardware run
class Child:
    """Stands in for the `subprocess` module inside tools.optimization_matrix while one simulator runs: the same
    command, files and timeout, but reaped with wait4 so that this child's own peak resident memory and CPU time
    are known (resource.RUSAGE_CHILDREN would only give the largest of all children so far)."""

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
        self.out.update(peak_rss_bytes=usage.ru_maxrss * 1024, user_seconds=usage.ru_utime,
                        system_seconds=usage.ru_stime)
        return process


def compile_check(s4, tiny, name, batch, options, window):
    """The compiler's own account of this compile, and the checks the comparison rests on."""
    from dataclasses import asdict
    from taccel.assembler.assembler import ProgramBundle
    from taccel.compiler.variable_attention import VariableAttentionBundle
    b, c = tiny.build.bundle, tiny.config
    products = int(c.n_layer) * int(c.n_head) * batch
    events = {s: [e for e in getattr(tiny.build, s + "_codegen").compilation_metrics().get("optimization_events", [])
                  if e.get("kind") == "variable_attention"] for s in ("prefill", "decode")}
    vectors = s4.scan(b.decode_instrs)["vector_matmul"]
    out = {"schedule": name, "compiler_options": None if options is None else asdict(options),
           "variable_attention_events": events, "bundle_class": type(b).__name__, "head_products": products,
           "vector_products_in_decode": vectors, "decode_instrs_sha256": sha(b.decode_instrs)}
    need(not events["prefill"], f"{name}: a variable_attention event in the prefill stream")
    if name == "variable":
        need(len(events["decode"]) == 1 and events["decode"][0].get("enabled") is True,
             f"variable: the compiler did not report variable attention as enabled: {events['decode']}")
        event = events["decode"][0]
        need(isinstance(b, VariableAttentionBundle) and b.decode_window == window == event["keys"],
             f"variable: decode window {getattr(b, 'decode_window', None)}, event {event}, expected {window}")
        need(event["heads"] == products and event["sites"] == len(b.attention_sites),
             f"variable: event {event}, {products} head products, {len(b.attention_sites)} sites")
        need(vectors == products, f"variable: {vectors} of {products} decode products on the vector unit")
        out["attention_sites"] = len(b.attention_sites)
    else:
        need(not events["decode"], f"{name}: unexpected variable_attention event {events['decode']}")
        need(type(b) is ProgramBundle, f"{name}: bundle class {type(b).__name__}")
        if name == "vector":
            need(vectors == products, f"vector: {vectors} of {products} decode products on the vector unit")
        else:
            need(vectors == 0, f"{name}: {vectors} vector products in a stock program")
    return out


def site_table(tiny):
    """Every resizable instruction of the variable schedule's decode stream: PC, role, field, units per tile and
    the full-width word.  Roles come from the code generator, the rest from the bundle."""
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
    return {"decode_instrs_sha256": sha(b.decode_instrs), "decode_window": int(b.decode_window),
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


def install(s4, keep):
    import numpy as np
    import tools.optimization_matrix as matrix
    from taccel.compiler.options import CompilerOptions
    plain_build, plain_record, plain_run = s4.build_variant, s4.compile_record, matrix.run_preserved
    need("variable" not in s4.VARIANTS, "the driver already has a schedule named variable")
    s4.VARIANTS["variable"] = dict(s4.VARIANTS["vector"], variable_attention=True)
    options_of = {}

    def build_variant(args, model, name, batch):
        if name in SCHEDULES:
            v = s4.VARIANTS[name]
            s4.require_tree(args, v["tree"])
            s4.set_pilot_env(v)
            options = CompilerOptions(qkt_vector=True, variable_attention=SCHEDULES[name])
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
        if name == "variable":
            save(Path(args.work) / "plan" / f"sites_b{batch}_variable.json", site_table(tiny))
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
            "simulator": {"wall_seconds": stats["wall_time_s"], **child},
            "python_peak_rss_bytes_so_far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        sites = work / "plan" / f"sites_b{STATE['batch']}_variable.json"
        if stream == "decode" and STATE["name"] in SCHEDULES and sites.is_file():
            table = load(sites)
            if table["decode_instrs_sha256"] == STATE["check"]["decode_instrs_sha256"]:
                record["widths"] = read_widths(code, table, position + 1)
            else:
                record["widths_not_read"] = "this schedule's decode stream is not the variable schedule's template"
        if keep and keep["tag"] == tag and keep["position"] == position:
            keep["dir"].mkdir(parents=True)                     # must be new: one kept run
            for name in KEPT_FILES:
                if (out / name).is_file():
                    os.link(out / name, keep["dir"] / name)
            record["kept"] = sorted(p.name for p in keep["dir"].iterdir())
        save(folder / f"p{position}.json", record)
        del view, kv
        return stats, raw

    s4.build_variant, s4.compile_record, matrix.run_preserved = build_variant, compile_record, run_preserved


def run(argv):
    need("--" in argv, "usage: va.py [--keep DIR --keep-tag TAG --keep-position P] -- <s4.py arguments>")
    own, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    p = argparse.ArgumentParser(prog="va.py")
    p.add_argument("--keep"), p.add_argument("--keep-tag"), p.add_argument("--keep-position", type=int)
    a = p.parse_args(own)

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
    keep = None
    if a.keep:
        need(a.keep_tag and a.keep_position is not None, "--keep needs --keep-tag and --keep-position")
        keep = {"dir": Path(a.keep).resolve(), "tag": a.keep_tag, "position": a.keep_position}
        need(not keep["dir"].exists(), f"{keep['dir']} exists")
    role = value("--runner-role")
    STATE.update(batch=int(value("--batch") or 0),
                 tag=f"b{value('--batch')}_{value('--variant')}" + (f"@{role}" if role else ""))
    install(s4, keep)
    sys.argv = [str(path), *rest]
    s4.main()
    if keep and rest[0] == "run":
        need(keep["dir"].is_dir(), "the run to keep was not part of this block")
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
