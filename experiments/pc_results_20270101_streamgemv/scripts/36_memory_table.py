#!/usr/bin/env python3
"""Simulator peak memory per step, for the verifier's table.

Per step where the outside sampler saw the run (scripts/35_simulator_memory.py: the kernel's VmHWM of the
simulator process, matched to the step by the program path in the driver's command record).  For a step the sampler
did not see, the supervisor's figure for the whole job is used: the largest resident size it sampled for the
simulator while that block ran (one value for the block's steps).

usage: 36_memory_table.py OUT_JSON SAMPLES_JSONL RUNS_DIR INTERVAL=WORK [INTERVAL=WORK ...]
Output: {interval: {tag: {position: {bytes, source, ...}}}}.
"""
import json
import re
import sys
from pathlib import Path

out, samples, runs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
works = [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in sys.argv[4:]]
seen = {}
for line in (samples.read_text().splitlines() if samples.is_file() else []):
    e = json.loads(line)
    seen[e["program"]] = e
jobs = {}                                   # (work folder, variant[@role], block index) -> supervisor record of that job
for f in sorted(f for f in runs.glob("*.json") if re.match(r"\d+[a-z]?_block\d", f.name)):
    r = json.loads(f.read_text())
    a = r["argv"]
    key = a[a.index("--variant") + 1] + ("@" + a[a.index("--runner-role") + 1] if "--runner-role" in a else "")
    jobs[(a[a.index("--work") + 1], key, int(a[a.index("--block") + 1]))] = r
BLOCKS = [[0, 1, 2], [62, 63], [254, 255], [510, 511]]
table, counts = {}, {"per run": 0, "per job": 0, "not measured": 0}
for interval, work in works:
    for f in sorted(work.glob("steps/*/block_*.json")):
        blk = json.loads(f.read_text())
        tag = f.parent.name
        variant = tag.split("_", 1)[1]
        for s in blk["steps"]:
            command = json.loads((work / "attempts" / blk["attempt"] / f"command_p{s['position']}.json").read_text())
            program = command[command.index("--program") + 1]
            e = seen.get(program)
            if e and not e.get("still_running_at_stop"):
                row = {"bytes": e["vm_hwm_bytes"], "samples": e["samples"],
                       "source": "per run: VmHWM of the simulator process, sampled twice a second"}
                counts["per run"] += 1
            else:
                job = jobs.get((str(work), variant, BLOCKS.index(blk["block"])))
                if job is None:
                    row = {"bytes": "", "source": "not measured"}
                    counts["not measured"] += 1
                else:
                    row = {"bytes": job["peak_rss_by_name"]["Vtaccel_top"],
                           "source": f"per job: largest sampled resident size of the simulator in job {job['name']} "
                                     "(covers the steps of the block)"}
                    counts["per job"] += 1
            table.setdefault(interval, {}).setdefault(tag, {})[str(s["position"])] = row
out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
print("simulator memory:", json.dumps(counts))
