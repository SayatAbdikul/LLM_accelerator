#!/usr/bin/env python3
"""First hardware run on the new simulator: the one program image kept by the earlier validation (the serial
variable schedule at position 63, 64 live keys), run directly on the runner built from the commit under test,
outside the driver and the wrapper.  The earlier run's folder is only read.  Compared with the earlier run: every
field of the runner summary (total cycles included) and the whole data dump.

usage: 04_replay_earlier.py EARLIER_KEEP_DIR RUNNER OUT_DIR SCRATCH_DIR
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

keep, runner, out, scratch = (Path(a) for a in sys.argv[1:5])
HOST = {"wall_time_s", "sim_wall_time_s", "host", "elapsed_s"}          # host timing fields, if the summary has any
EXPECT_CYCLES = 26_273_095                                              # the task's control for 64 live keys


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


first = json.loads((keep / "runner.json").read_text())
command = json.loads((keep / "command.json").read_text())
out.mkdir(parents=True)
scratch.mkdir(parents=True)
args, i = [str(runner)], 1
while i < len(command):                     # the recorded options, with the three file arguments pointed here
    flag = command[i]
    if flag == "--program":
        args += [flag, str(keep / "program.bin")]; i += 2
    elif flag == "--json-out":
        args += [flag, str(out / "runner.json")]; i += 2
    elif flag == "--dram-dump-out":
        args += [flag, str(scratch / "dram.raw")]; i += 2
    else:
        args.append(flag); i += 1
assert "--fast-beats" in args and args[args.index("--beat-interval") + 1] == "1", args
start = time.perf_counter()
proc = subprocess.Popen(args, stdout=open(out / "stdout.log", "wb"), stderr=open(out / "stderr.log", "wb"))
_, status, usage = os.wait4(proc.pid, 0)
wall = time.perf_counter() - start
second = json.loads((out / "runner.json").read_text())
differing = sorted(k for k in set(first) | set(second) if k not in HOST and first.get(k) != second.get(k))
d1, d2 = sha(keep / "dram.raw"), sha(scratch / "dram.raw")
record = {
    "what": "the serial variable schedule's program image of position 63 (64 live keys) kept by the earlier "
            "validation, run directly on the simulator built from the commit under test",
    "program_sha256": sha(keep / "program.bin"), "program_bytes": (keep / "program.bin").stat().st_size,
    "runner_sha256": sha(runner), "options": [a for a in args[1:] if not a.startswith("/")],
    "earlier_run": {"cycles": first["cycles"], "status": first["status"], "dump_sha256": d1,
                    "dump_bytes": (keep / "dram.raw").stat().st_size, "vector_busy_cycles": first["vector_busy_cycles"],
                    "vector_dispatches": first["vector_dispatches"], "dma_read_bytes": first["dma"]["read_bytes"]},
    "this_run": {"cycles": second["cycles"], "status": second["status"], "dump_sha256": d2,
                 "exit_status": os.waitstatus_to_exitcode(status), "wall_seconds": round(wall, 1),
                 "user_seconds": round(usage.ru_utime, 1),
                 "vector_busy_cycles": second["vector_busy_cycles"], "vector_dispatches": second["vector_dispatches"],
                 "dma_read_bytes": second["dma"]["read_bytes"],
                 "vector_dma_overlap_cycles": second.get("vector_dma_overlap_cycles", 0),
                 "overlap_field_in_summary": "vector_dma_overlap_cycles" in second,
                 "dma_sys_cobusy": second["port_a"]["dma_sys_cobusy"],
                 "stdout_bytes": (out / "stdout.log").stat().st_size, "stderr_bytes": (out / "stderr.log").stat().st_size},
    "expected_cycles": EXPECT_CYCLES,
    "summary_fields_compared": len(set(first) | set(second)) - len(HOST & (set(first) | set(second))),
    "summary_fields_differing": differing, "dump_identical": d1 == d2,
}
record["passed"] = (not differing and d1 == d2 and second["status"] == "halted" and second["fault"] is False
                    and record["this_run"]["exit_status"] == 0 and second["cycles"] == EXPECT_CYCLES
                    and record["this_run"]["vector_dma_overlap_cycles"] == 0)
(scratch / "dram.raw").unlink()              # reproducible; the earlier run's dump is the one kept
(out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({k: record[k] for k in ("earlier_run", "this_run", "summary_fields_differing", "dump_identical", "passed")}))
sys.exit(0 if record["passed"] else 1)
