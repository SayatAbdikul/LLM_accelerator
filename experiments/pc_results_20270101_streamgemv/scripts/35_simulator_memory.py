#!/usr/bin/env python3
"""Peak memory of every simulator run, measured from outside the wrapper.

The wrapper's own figure (ru_maxrss of the child it waited for) turned out to be unusable: on Linux a child's
ru_maxrss also carries the resident size of the forking process at the moment of the exec, here the driver's
several GiB of Python.  This sampler reads /proc/<pid>/status of each simulator process twice a second.  VmHWM
there is the kernel's own high-water mark of the process image that is running (it starts afresh at exec), so
the last sample before the process ends is its peak.  One JSON line per simulator run, keyed by the program
path, which the driver's command record of each step also holds.

usage: 35_simulator_memory.py RUNNER OUT_JSONL STOP_FILE
"""
import json
import os
import re
import sys
import time
from pathlib import Path

runner, out, stop = os.path.realpath(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
uid, seen = os.getuid(), {}


def scan(now):
    alive = set()
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != uid or (p / "comm").read_text().strip() != "Vtaccel_top":
                continue
            cmd = [x.decode() for x in (p / "cmdline").read_bytes().split(b"\0") if x]
            status = (p / "status").read_text()
        except OSError:
            continue
        if not cmd or os.path.realpath(cmd[0]) != runner or "--program" not in cmd:
            continue
        hwm = re.search(r"VmHWM:\s+(\d+) kB", status)
        rss = re.search(r"VmRSS:\s+(\d+) kB", status)
        if not hwm or not rss:
            continue
        pid = int(p.name)
        alive.add(pid)
        e = seen.setdefault(pid, {"pid": pid, "program": cmd[cmd.index("--program") + 1], "first_seen": now,
                                  "vm_hwm_bytes": 0, "max_vm_rss_bytes": 0, "samples": 0})
        e["vm_hwm_bytes"] = max(e["vm_hwm_bytes"], int(hwm.group(1)) * 1024)
        e["max_vm_rss_bytes"] = max(e["max_vm_rss_bytes"], int(rss.group(1)) * 1024)
        e["last_seen"], e["samples"] = now, e["samples"] + 1
    for pid in [pid for pid in seen if pid not in alive]:
        with open(out, "a") as f:
            f.write(json.dumps(seen.pop(pid)) + "\n")


while not stop.exists():
    scan(time.time())
    time.sleep(0.5)
scan(time.time())
for e in seen.values():                     # still running when asked to stop: recorded as such
    with open(out, "a") as f:
        f.write(json.dumps({**e, "still_running_at_stop": True}) + "\n")
