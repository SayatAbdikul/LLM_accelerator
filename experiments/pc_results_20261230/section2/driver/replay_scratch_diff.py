#!/usr/bin/env python3
"""Diagnostic for the three replay steps: whole data image of the RTL run versus the golden simulator's.

The replay tool (software/tools/w8a16_rtl_quality_gate.py) compares logits and the complete cache, and checks that
nothing outside the program's STORE ranges changed.  It does not compare the DRAM scratch tensors (intermediate
values the program spills to memory).  This script
  1. runs the unmodified golden simulator on the replay's own step programs and compares every byte of the data
     image with the retained hardware dump, naming the scratch tensors that differ (compiler allocation records);
  2. runs the "GELU companion" of the section 4 driver (s4.py golden_run(inject=...)): the same golden simulator,
     with the live output words of every GELU instruction replaced by the hardware's, and requires it to reproduce
     the hardware image bit for bit with every substituted value inside the repository's GELU band;
  3. negative controls for that check: a hardware image with one changed value in a tensor computed from the GELU
     output, and one with a GELU value moved outside the band, must both be rejected.
Nothing in the repository is modified.

usage (stock tree on PYTHONPATH):  replay_scratch_diff.py S4_DRIVER WORK QUALITY_DIR REPLAY_DIR OUT.json  (+ s4 paths)
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("driver"), p.add_argument("work"), p.add_argument("quality"), p.add_argument("replay"), p.add_argument("out")
p.add_argument("--stock-src", required=True), p.add_argument("--pilot-src", required=True), p.add_argument("--streams", required=True)
a = p.parse_args()
spec = importlib.util.spec_from_file_location("s4", a.driver)
s4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s4)

from taccel.assembler.assembler import ProgramBinary
from taccel.isa.opcodes import Opcode
from tools.rtl_cosim import _OPCODE_ULP_BAND

band = int(_OPCODE_ULP_BAND[int(Opcode.GELU_FP32)])
args = argparse.Namespace(model="gpt2", work=a.work, stock_src=a.stock_src, pilot_src=a.pilot_src, fixtures=None,
                          streams=a.streams, batch=1, variant="array")
s4.require_tree(args, "stock")
model = s4.Model(args)
quality = Path(a.quality)
report = json.loads((quality / "report.json").read_text())
manifest = json.loads((quality / "rtl_export/manifest.json").read_text())
tiny = s4.compile_logged(model, 1, window=int(report["compiled"]["attention_window"]))
hashes = s4.program_hashes(tiny)
s4.need(hashes == report["compiled"]["program_sha256"], "this compile is not the quality gate's program")
b = tiny.build.bundle
base, end = int(manifest["data_base"]), int(manifest["required_dram_bytes"])
shared, kv_off, kv_size = (int(manifest[k]) for k in ("shared_data_bytes", "kv_offset_in_static_data", "kv_cache_size"))
s4.need(base == int(b.data_base) and shared == len(b.shared_data), "layout")
out = {"driver_version": s4.DRIVER_VERSION, "program_sha256": hashes, "window": int(report["compiled"]["attention_window"]),
       "gelu_band_fp16_units": band, "steps": []}
for position in range(3):
    item = manifest["steps"][position]
    stream = item["stream"]
    logits_off = int(item["logits_offset"]) - base
    layout = {"data_base": base, "data_bytes": end - base, "weights_bytes": shared, "logits_offset": logits_off,
              "kv_offset": kv_off, "kv_bytes": kv_size}
    tensors = s4.scratch_tensors(tiny, stream, layout)
    pb = ProgramBinary.from_bytes((Path(a.replay) / f"step_{position:03d}.program.bin").read_bytes())
    s4.need(hashlib.sha256(pb.instructions).hexdigest() == item["instructions_sha256"], "step instructions")
    soft, _ = s4.golden_run(pb, layout)
    hard = (Path(a.replay) / f"step_{position:03d}.data.raw").read_bytes()
    s4.need(len(soft) == len(hard) == end - base, "image size")
    step = {"position": position, "stream": stream, **s4.diff_report(hard, soft, layout)}
    step.pop("sample", None)
    step["scratch"] = s4.tensor_differences(tensors, soft, hard)
    s4.need(step["scratch"]["bytes_in_named_tensors"] == step["by_region"]["scratch"],
            "a differing scratch byte lies outside every recorded tensor")
    gelu = [t for t in tensors if s4.GELU_OUT.match(t[2])]
    s4.need(len(gelu) == int(tiny.config.n_layer), "GELU output tensors")
    companion, info = s4.golden_run(pb, layout, inject=(gelu, hard))
    step["companion"] = {**info, "equals_hardware_data": companion == hard}
    print(f"position {position} ({stream}): {step['differing_bytes']} differing bytes {step['by_region']}; first differing "
          f"tensor {step['scratch']['first_differing_tensor']}; by kind {step['scratch']['by_kind']}", flush=True)
    g = info["gelu"]
    print(f"    companion equals hardware image: {step['companion']['equals_hardware_data']}; {g['operations']} GELU "
          f"instructions, live output words differing {g['differing_words']} of {g['live_words']}, max "
          f"{g['max_fp16_units']} units (band {band}), histogram {g['units_histogram']}, stored twice "
          f"{g['words_stored_more_than_once']}", flush=True)
    if not step["companion"]["equals_hardware_data"]:
        print("    companion against hardware:", s4.diff_report(hard, companion, layout)["by_region"],
              s4.tensor_differences(tensors, companion, hard)["by_kind"], flush=True)
    s4.need(step["companion"]["equals_hardware_data"] and g["max_fp16_units"] <= band, "companion check")
    # Negative controls.
    controls = {}
    later = [t for t in step["scratch"]["tensors"] if not s4.GELU_OUT.match(t["name"])]
    if later:
        lo = next(t[0] for t in tensors if t[2] == later[0]["name"])
        at = lo + 2 * later[0]["first"]["word"]
        altered = bytearray(hard)
        altered[at] ^= 1                                    # one bit of one value computed from the GELU output
        altered = bytes(altered)
        c, i = s4.golden_run(pb, layout, inject=(gelu, altered))
        controls["changed_downstream_value"] = {"tensor": later[0]["name"], "rejected": c != altered}
        del c
    first = next(t for t in step["scratch"]["tensors"] if s4.GELU_OUT.match(t["name"]))
    lo = next(t[0] for t in tensors if t[2] == first["name"])
    at = lo + 2 * first["first"]["word"]
    altered = bytearray(hard)
    word = int.from_bytes(altered[at:at + 2], "little")
    altered[at:at + 2] = ((word & 0x8000) | (((word & 0x7FFF) + 8) & 0x7FFF)).to_bytes(2, "little")   # 8 units away
    altered = bytes(altered)
    c, i = s4.golden_run(pb, layout, inject=(gelu, altered))
    controls["gelu_value_outside_band"] = {"tensor": first["name"], "max_fp16_units_seen": i["gelu"]["max_fp16_units"],
                                           "rejected": i["gelu"]["max_fp16_units"] > band or c != altered}
    del c, altered
    step["negative_controls"] = controls
    print("    negative controls:", json.dumps(controls), flush=True)
    s4.need(all(v["rejected"] for v in controls.values()), "a negative control was accepted")
    out["steps"].append(step)
Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
print("replay scratch diagnostic complete")
