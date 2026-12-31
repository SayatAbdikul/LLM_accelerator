#!/usr/bin/env python3
"""Runs the one kept program image again, directly on the runner and outside the driver and the wrapper, and
compares the second run with the first: every counter of the runner summary (total cycles included) and the
whole data dump.  This is a second, separate measurement of the total cycle count of that step.

usage: 50_replay_kept.py KEEP_DIR RUNNER OUT_JSON
"""
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

keep, runner, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HOST = {"wall_time_s", "sim_wall_time_s", "host", "elapsed_s"}          # host timing fields, if the summary has any


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


first = json.loads((keep / "runner.json").read_text())
command = json.loads((keep / "command.json").read_text())
work = keep.parent / (keep.name + "_again")
work.mkdir()
args, i = [str(runner)], 1
while i < len(command):                     # the recorded options, with the three file arguments pointed here
    flag = command[i]
    if flag == "--program":
        args += [flag, str(keep / "program.bin")]; i += 2
    elif flag == "--json-out":
        args += [flag, str(work / "runner.json")]; i += 2
    elif flag == "--dram-dump-out":
        args += [flag, str(work / "dram.raw")]; i += 2
    else:
        args.append(flag); i += 1
assert "--fast-beats" in args and args[args.index("--beat-interval") + 1] == "1", args
start = time.perf_counter()
proc = subprocess.Popen(args, stdout=open(work / "stdout.log", "wb"), stderr=open(work / "stderr.log", "wb"))
_, status, usage = os.wait4(proc.pid, 0)
wall = time.perf_counter() - start
second = json.loads((work / "runner.json").read_text())
strip = lambda d: {k: v for k, v in d.items() if k not in HOST}
differing = sorted(k for k in set(first) | set(second) if k not in HOST and first.get(k) != second.get(k))
d1, d2 = sha(keep / "dram.raw"), sha(work / "dram.raw")
record = {
    "kept": "variable schedule, position 63 (64 live keys): program image, data dump, runner summary, layout, command",
    "program_sha256": sha(keep / "program.bin"), "program_bytes": (keep / "program.bin").stat().st_size,
    "runner_sha256": sha(runner), "options": [a for a in args[1:] if not a.startswith("/")],
    "first_run": {"cycles": first["cycles"], "status": first["status"], "dump_sha256": d1,
                  "dump_bytes": (keep / "dram.raw").stat().st_size, "vector_busy_cycles": first["vector_busy_cycles"],
                  "vector_dispatches": first["vector_dispatches"], "dma_read_bytes": first["dma"]["read_bytes"]},
    "second_run": {"cycles": second["cycles"], "status": second["status"], "dump_sha256": d2,
                   "exit_status": os.waitstatus_to_exitcode(status), "wall_seconds": round(wall, 1),
                   "user_seconds": round(usage.ru_utime, 1), "peak_rss_bytes": usage.ru_maxrss * 1024,
                   "vector_busy_cycles": second["vector_busy_cycles"], "vector_dispatches": second["vector_dispatches"],
                   "dma_read_bytes": second["dma"]["read_bytes"]},
    "summary_fields_compared": len(set(first) | set(second)) - len(HOST & (set(first) | set(second))),
    "summary_fields_differing": differing, "dump_identical": d1 == d2,
}
record["passed"] = (not differing and d1 == d2 and second["status"] == "halted" and second["fault"] is False
                    and record["second_run"]["exit_status"] == 0)
record["report_lines"] = [
    f"The program image of the variable schedule at position 63 was kept ({record['program_bytes']:,} bytes, SHA-256",
    f"`{record['program_sha256']}`) with its data dump, runner summary, layout and command. It was run a second",
    "time directly on the runner, outside the driver and the wrapper: "
    f"{second['cycles']:,} cycles (first run {first['cycles']:,}), {second['vector_busy_cycles']:,} vector busy cycles,",
    f"{len(differing)} of {record['summary_fields_compared']} summary fields differing, data dump "
    f"{'identical' if d1 == d2 else 'DIFFERENT'} ({record['second_run']['wall_seconds']:,.0f} s, "
    f"{record['second_run']['peak_rss_bytes'] / 2**20:,.0f} MiB).",
]
(work / "dram.raw").unlink()                 # reproducible; the first run's dump is the one kept
out.write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({k: record[k] for k in ("first_run", "second_run", "summary_fields_differing", "dump_identical", "passed")}))
sys.exit(0 if record["passed"] else 1)
