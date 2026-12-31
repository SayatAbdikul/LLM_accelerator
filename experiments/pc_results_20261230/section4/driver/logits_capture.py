#!/usr/bin/env python3
"""Side diagnostic for section 4: keep the logits of one block of the unmodified driver (s4.py).

The driver records digests and difference statistics of every step but keeps full logits only when a step fails.
At batch 16 the hardware's logits can differ from the plain software run's (the documented GELU band reaches the
outputs), so this harness runs one block exactly as "s4.py run" does and keeps both sets of logits, to show what
the difference does to the predictions.  s4.py is loaded unchanged; only its logical() function is wrapped, to
write a copy of the logits it returns, one file per call, as soon as they exist.

  capture OUTDIR -- <the arguments of "s4.py run ...">     run the block; OUTDIR/call_NNN.npz per logical() call
  analyse OUTDIR POSITION[,POSITION...] BATCH [STREAMS.json]   group the calls by position and compare

Per position the driver calls logical() for the software run first and for the hardware run last.  Run capture in
a work folder of its own (plan, model and reference linked from the main one): the main results are not touched.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def capture(outdir, arguments):
    outdir.mkdir(parents=True, exist_ok=False)
    driver = Path(__file__).with_name("s4.py")
    spec = importlib.util.spec_from_file_location("s4", driver)
    s4 = importlib.util.module_from_spec(spec)
    sys.modules["s4"] = s4
    spec.loader.exec_module(s4)
    plain, count = s4.logical, [0]

    def logical(tiny, layout, raw):
        result = plain(tiny, layout, raw)
        rows = int(layout["rows"])
        np.savez_compressed(outdir / f"call_{count[0]:03d}.npz",
                            logits=np.frombuffer(result[0], "<f2").reshape(rows, -1),
                            tokens=np.array([int(t) for t in layout["tokens"]], np.int64))
        count[0] += 1
        return result

    s4.logical = logical
    (outdir / "capture.json").write_text(json.dumps({"driver_sha256": s4.DRIVER_SHA256, "arguments": arguments}, indent=1) + "\n")
    sys.argv = [str(driver), *arguments]
    s4.main()
    print("logits capture:", count[0], "calls kept in", outdir)


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def analyse(outdir, positions, batch, streams_file):
    calls = [np.load(f) for f in sorted(outdir.glob("call_*.npz"))]
    calls = [{"logits": c["logits"], "tokens": [int(t) for t in c["tokens"]]} for c in calls]
    streams = json.loads(Path(streams_file).read_text())["token_id_by_stream"] if streams_file else None
    groups, i = [], 0
    for position in positions:               # consecutive calls with the same input tokens belong to one position
        j = i
        while j < len(calls) and calls[j]["tokens"] == calls[i]["tokens"]:
            j += 1
        if j - i < 2:
            raise SystemExit(f"position {position}: {j - i} calls, expected at least a software and a hardware one")
        groups.append((position, calls[i:j]))
        i = j
    if i != len(calls):
        raise SystemExit(f"{len(calls) - i} calls left over after {len(positions)} positions")
    report = {"capture": json.loads((outdir / "capture.json").read_text()), "positions": []}
    for position, g in groups:
        soft, hard = g[0]["logits"], g[-1]["logits"]
        rows = soft.shape[0]
        ids = list(range(batch)) if rows == batch else [batch - 1]    # batched prefill stores the last stream's row
        if streams is not None and [streams[s][position] for s in range(batch)] != g[0]["tokens"]:
            raise SystemExit(f"position {position}: the input tokens are not the streams'")
        ls, lh = log_softmax(soft), log_softmax(hard)
        per_row = []
        for r, s in enumerate(ids):
            target = None
            if streams is not None and position + 1 < len(streams[s]):
                target = int(streams[s][position + 1])
            order = np.argsort(soft[r])[::-1]
            d = hard[r].astype(np.float64) - soft[r].astype(np.float64)
            row = {"stream": s, "target": target,
                   "software_top1": int(soft[r].argmax()), "hardware_top1": int(hard[r].argmax()),
                   "software_top1_margin": float(np.float64(soft[r][order[0]]) - np.float64(soft[r][order[1]])),
                   "differing_logits": int(np.count_nonzero(d)),
                   "max_abs_logit_difference": float(np.abs(d).max()), "mean_logit_difference": float(d.mean()),
                   "max_abs_log_probability_difference": float(np.abs(ls[r] - lh[r]).max())}
            if target is not None:
                row.update(software_target_nll=float(-ls[r][target]), hardware_target_nll=float(-lh[r][target]))
            per_row.append(row)
        report["positions"].append({"position": position, "stored_rows": rows, "calls": len(g), "rows": per_row})
    flat = [r for p in report["positions"] for r in p["rows"]]
    changed = [r for r in flat if r["software_top1"] != r["hardware_top1"]]
    scored = [r for r in flat if r["target"] is not None]
    report["summary"] = {
        "rows": len(flat), "rows_with_differing_logits": sum(r["differing_logits"] > 0 for r in flat),
        "top1_changed_rows": len(changed),
        "largest_software_top1_margin_among_changed": max((r["software_top1_margin"] for r in changed), default=None),
        "max_abs_logit_difference": max(r["max_abs_logit_difference"] for r in flat),
        "max_abs_log_probability_difference": max(r["max_abs_log_probability_difference"] for r in flat),
        "rows_with_target": len(scored),
        "mean_target_nll_software": float(np.mean([r["software_target_nll"] for r in scored])) if scored else None,
        "mean_target_nll_hardware": float(np.mean([r["hardware_target_nll"] for r in scored])) if scored else None,
        "max_abs_target_nll_difference": max((abs(r["software_target_nll"] - r["hardware_target_nll"]) for r in scored), default=None),
        "software_top1_equals_target": sum(r["software_top1"] == r["target"] for r in scored),
        "hardware_top1_equals_target": sum(r["hardware_top1"] == r["target"] for r in scored)}
    (outdir / "analysis.json").write_text(json.dumps(report, indent=1) + "\n")
    print("logits analysis:", json.dumps(report["summary"]))


if __name__ == "__main__":
    if sys.argv[1] == "capture" and sys.argv[3] == "--":
        capture(Path(sys.argv[2]), sys.argv[4:])
    elif sys.argv[1] == "analyse":
        analyse(Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]),
                sys.argv[5] if len(sys.argv) > 5 else None)
    else:
        raise SystemExit(__doc__)
