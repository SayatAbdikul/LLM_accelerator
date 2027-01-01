#!/usr/bin/env python3
"""Replay of the kept pair: the baseline's and the streaming schedule's complete program images of one position,
run again directly on the kept simulator, outside the driver and the wrapper, from the kept folder alone.

For each image: the recorded options, with the three file arguments pointed at the kept program and at scratch
files; every field of the simulator summary except the host's wall time is compared with the kept summary, and the
whole data dump with the kept dump.  Then the two kept dumps are compared with each other where the layout record
places the logits row and the cache, byte for byte.

usage: 60_replay_kept.py KEEP_DIR SCRATCH_DIR
Writes KEEP_DIR/replay_record.json.  Exit status 0 only if both replays reproduce their kept run and the two
schedules' logits and caches are identical.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

keep, scratch = Path(sys.argv[1]), Path(sys.argv[2])
runner = keep / "Vtaccel_top"
HOST = {"wall_time_s"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def outputs(folder):
    layout = json.loads((folder / "layout.json").read_text())
    raw = memoryview((folder / "dram.raw").read_bytes())
    start, stride, vocab = layout["logits_offset"], layout["logits_row_bytes"], layout["vocab_size"]
    logits = b"".join(bytes(raw[start + r * stride:start + r * stride + 2 * vocab]) for r in range(layout["rows"]))
    kv = bytes(raw[layout["kv_offset"]:layout["kv_offset"] + layout["kv_bytes"]])
    return layout, logits, kv, len(raw)


scratch.mkdir(parents=True, exist_ok=True)
record = {"runner_sha256": sha(runner), "runs": {}}
folders = sorted(p for p in keep.iterdir() if p.is_dir() and (p / "program.bin").is_file())
assert len(folders) == 2, folders
for folder in folders:
    first = json.loads((folder / "runner.json").read_text())
    command = json.loads((folder / "command.json").read_text())
    args, i = [str(runner)], 1
    while i < len(command):
        flag = command[i]
        if flag == "--program":
            args += [flag, str(folder / "program.bin")]; i += 2
        elif flag == "--json-out":
            args += [flag, str(scratch / "runner.json")]; i += 2
        elif flag == "--dram-dump-out":
            args += [flag, str(scratch / "dram.raw")]; i += 2
        else:
            args.append(flag); i += 1
    start = time.perf_counter()
    proc = subprocess.Popen(args, stdout=open(scratch / "stdout.log", "wb"), stderr=open(scratch / "stderr.log", "wb"))
    _, status, usage = os.wait4(proc.pid, 0)
    wall = time.perf_counter() - start
    second = json.loads((scratch / "runner.json").read_text())
    differing = sorted(k for k in set(first) | set(second) if k not in HOST and first.get(k) != second.get(k))
    d1, d2 = sha(folder / "dram.raw"), sha(scratch / "dram.raw")
    out = (scratch / "stdout.log").read_bytes() + (scratch / "stderr.log").read_bytes()
    row = {"program_sha256": sha(folder / "program.bin"), "program_bytes": (folder / "program.bin").stat().st_size,
           "options": [a for a in args[1:] if not a.startswith("/")],
           "kept_run": {"cycles": first["cycles"], "status": first["status"], "dump_sha256": d1,
                        "dump_bytes": (folder / "dram.raw").stat().st_size},
           "replay": {"cycles": second["cycles"], "status": second["status"], "fault": second["fault"], "dump_sha256": d2,
                      "exit_status": os.waitstatus_to_exitcode(status), "wall_seconds": round(wall, 1),
                      "user_seconds": round(usage.ru_utime, 1), "peak_rss_bytes": usage.ru_maxrss * 1024,
                      "stream_gemv_dispatches": second.get("stream_gemv_dispatches", 0),
                      "stream_gemv_beats": second.get("stream_gemv_beats", 0),
                      "stream_gemv_cycles": second.get("stream_gemv_cycles", 0),
                      "vector_dispatches": second["vector_dispatches"], "vector_busy_cycles": second["vector_busy_cycles"],
                      "systolic_busy_cycles": second["busy_cycles"]["systolic"],
                      "dma_read_bytes": second["dma"]["read_bytes"], "dma_write_bytes": second["dma"]["write_bytes"],
                      "wbuf": second["sram_accesses"]["wbuf"], "output_bytes": len(out),
                      "assertion_failed_lines": out.count(b"Assertion failed"), "error_lines": out.count(b"%Error")},
           "summary_fields_compared": len((set(first) | set(second)) - HOST), "summary_fields_differing": differing,
           "dump_identical": d1 == d2}
    row["reproduced"] = (not differing and d1 == d2 and second["status"] == "halted" and second["fault"] is False
                         and row["replay"]["exit_status"] == 0 and row["replay"]["assertion_failed_lines"] == 0)
    record["runs"][folder.name] = row
    for name in ("dram.raw", "runner.json", "stdout.log", "stderr.log"):
        (scratch / name).unlink()
(la, ga, ka, na), (lb, gb, kb, nb) = outputs(folders[0]), outputs(folders[1])
record["pair"] = {"folders": [f.name for f in folders], "positions": [la["positions"], lb["positions"]],
                  "tokens_identical": la["tokens"] == lb["tokens"], "dump_bytes": [na, nb],
                  "logits_bytes_compared": len(ga), "cache_bytes_compared": len(ka),
                  "logits_identical": ga == gb, "cache_identical": ka == kb,
                  "logits_sha256": hashlib.sha256(ga).hexdigest(), "cache_sha256": hashlib.sha256(ka).hexdigest(),
                  "whole_dump_identical": record["runs"][folders[0].name]["kept_run"]["dump_sha256"]
                                          == record["runs"][folders[1].name]["kept_run"]["dump_sha256"],
                  "programs_differ": record["runs"][folders[0].name]["program_sha256"] != record["runs"][folders[1].name]["program_sha256"]}
record["passed"] = (all(r["reproduced"] for r in record["runs"].values()) and record["pair"]["logits_identical"]
                    and record["pair"]["cache_identical"] and record["pair"]["tokens_identical"] and record["pair"]["programs_differ"])
(keep / "replay_record.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
for name, r in record["runs"].items():
    print(name, "cycles", r["kept_run"]["cycles"], "->", r["replay"]["cycles"], "| fields differing", r["summary_fields_differing"],
          "| dump identical", r["dump_identical"], "| streaming", r["replay"]["stream_gemv_dispatches"], r["replay"]["stream_gemv_beats"],
          r["replay"]["stream_gemv_cycles"], "| wall", r["replay"]["wall_seconds"], "s | peak RSS", r["replay"]["peak_rss_bytes"])
print("pair:", json.dumps(record["pair"]))
print("passed:", record["passed"])
sys.exit(0 if record["passed"] else 1)
