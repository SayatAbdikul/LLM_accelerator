#!/usr/bin/env python3
"""Write a pool job list for section 4 hardware blocks.

usage: 04i_make_queue.py OUT.json [--after NAME ...] [--core P|E] SPEC ...
SPEC: "<batch>:<variant>:<block>[,<block>...]"   e.g. 16:packed_full:0  or  16:array:1,2,3
One job per (schedule, block); jobs of one schedule share a group, so a failed block stops that schedule's
blocks that have not started while other schedules continue. Blocks are independent (each starts from the
software checkpoint), so they may run side by side.
"""
import argparse
import json
import os
from pathlib import Path

PKG = Path(os.environ["PKG"])
p = argparse.ArgumentParser()
p.add_argument("out"), p.add_argument("--after", nargs="*", default=[]), p.add_argument("--core")
p.add_argument("specs", nargs="+")
a = p.parse_args()
jobs = []
for spec in a.specs:
    batch, variant, blocks = spec.split(":")
    for blk in blocks.split(","):
        name = f"04g_b{batch}_{variant}_blk{blk}"
        n = 1
        while (PKG / "runs" / f"{name}.json").exists() or (PKG / "logs" / f"{name}.log").exists():
            n += 1
            name = f"04g_b{batch}_{variant}_blk{blk}_try{n}"
        big = batch == "16"
        job = {"name": name, "cmd": [str(PKG / "scripts" / "04g_gpt2_run.sh"), batch, variant, blk],
               "timeout": 43200, "disk": 1_450_000_000 if big else 800_000_000,
               "ram": 12_000_000_000 if big else 8_000_000_000, "after": list(a.after), "group": f"b{batch}_{variant}"}
        if a.core:
            job["core"] = a.core
        jobs.append(job)
Path(a.out).write_text(json.dumps(jobs, indent=1) + "\n")
print(len(jobs), "jobs written to", a.out)
