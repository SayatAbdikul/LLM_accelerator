"""Section 1 companion: repeat the 124M co-simulation call of
test_rtl_cosim_gpt2_124m_logits_metric and keep what that test computes but does not print.

The test prints the first tensor beyond its band and the logit metrics. It asserts, without printing, that the
capture counts match. This script makes the same call (same token IDs, same payload, same excluded node, same
runner) and writes: capture and event counts, runner summaries (cycles), each step's first divergence, the logit
metrics, and a survey of every captured tensor (largest FP16-unit distance and how many elements exceed the band).
The survey reuses the repository's own band table and comparison helpers; nothing in the repository is changed.

Usage: detail_124m.py OUT.json        (run from the worktree's software/ directory with PYTHONPATH=.)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TOKENS = [464, 3290, 318]


def survey(cosim, golden_tensors, rtl_entries, rtl_data, trace_manifest):
    by_key = {(int(e["pc"]), int(e["event_index"])): e for e in rtl_entries}
    rows = []
    for pc in sorted(trace_manifest):
        for ei, ev in enumerate(trace_manifest[pc]):
            node = ev["node_name"]
            if str(ev.get("source", "architectural")) == "virtual":
                continue
            opclass, band = cosim._freeze7_band(node)
            rs, lr, lc = int(ev.get("row_start", 0)), int(ev["logical_rows"]), int(ev["logical_cols"])
            row = {"pc": pc, "event_index": ei, "node": node, "op_class": opclass, "band": band,
                   "dtype": ev["dtype"], "row_start": rs, "rows": lr, "cols": lc}
            g_full, rk = golden_tensors.get(node), by_key.get((pc, ei))
            if g_full is None or rk is None or rk.get("status") != "captured":
                row["status"] = "golden node missing" if g_full is None else f"capture {rk and rk.get('status')}"
                rows.append(row)
                continue
            g = np.asarray(g_full)[rs:rs + lr, :lc].astype(np.float32)
            off, sz = int(rk["byte_offset"]), int(rk["byte_size"])
            r, r_bits = cosim._dequant_fragment(ev["dtype"], float(ev["scale"]), rtl_data[off:off + sz],
                                                lr, lc, int(ev["mem_rows"]), int(ev["mem_cols"]))
            row["elements"] = int(g.size)
            row["golden_nonfinite"] = int(np.count_nonzero(~np.isfinite(g)))
            if ev["dtype"] == "fp32":
                with np.errstate(over="ignore"):
                    g16 = g.astype(np.float16)
                ulp = np.asarray(cosim._fp16_ulp(g16.view(np.uint16), r_bits)).astype(np.int64)
                row.update(max_fp16_units=int(ulp.max()), elements_differing=int(np.count_nonzero(ulp)),
                           elements_over_band=int(np.count_nonzero(ulp > band)),
                           golden_saturated_fp16=int(np.count_nonzero(~np.isfinite(g16) & np.isfinite(g))),
                           golden_fp16_subnormal=int(np.count_nonzero((np.abs(g) < 6.103515625e-05) & (g != 0))))
                if ulp.max() > 0:
                    # Every differing element (at most 128 kept): where it is, how far apart, both values, and the
                    # capture's memory geometry, so that the position inside the captured buffer can be read off.
                    where = np.argwhere(ulp > 0)
                    row["capture"] = {k: (ev[k] if isinstance(ev[k], (int, float, str, bool)) else str(ev[k]))
                                      for k in ev if k not in ("node_name",)}
                    row["differing_elements"] = [
                        {"row": rs + int(i), "col": int(j), "fp16_units": int(ulp[i, j]),
                         "golden": float(g[i, j]), "rtl": float(np.asarray(r)[i, j])} for i, j in where[:128]]
                    row["differing_cols_min_max"] = [int(where[:, 1].min()), int(where[:, 1].max())]
                    row["differing_negative_in_both"] = int(sum(
                        1 for i, j in where if g[i, j] < 0 and np.asarray(r)[i, j] < 0))
                if ulp.max() > band:
                    i, j = (int(x) for x in np.argwhere(ulp > band)[0])
                    row["first_over_band"] = {"row": rs + i, "col": j, "fp16_units": int(ulp[i, j]),
                                              "golden": float(g[i, j]), "rtl": float(np.asarray(r)[i, j])}
            else:
                diff = np.asarray(g) != np.asarray(r)
                row.update(elements_differing=int(np.count_nonzero(diff)), exact=not bool(diff.any()))
            row["status"] = "compared"
            rows.append(row)
    return rows


def main(out):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from tools import rtl_cosim as cosim
    fixture = Path.cwd() / "tests" / "fixtures" / "generated" / "gpt2_converted_nanogpt.pt"
    payload = torch.load(fixture, map_location="cpu")
    surveys, original = [], cosim.compare

    def recording(golden_tensors, rtl_entries, rtl_data, instr_image, trace_manifest):
        first = original(golden_tensors, rtl_entries, rtl_data, instr_image, trace_manifest)
        surveys.append({"first_divergence": first,
                        "tensors": survey(cosim, golden_tensors, rtl_entries, rtl_data, trace_manifest)})
        return first

    cosim.compare = recording
    # The test's logits metric works in float32 (its cosine of two identical rows can print 1 - 2**-23), so the
    # rows themselves are compared here: same bits or not, and how far apart in FP16 units.
    bits, metric = [], cosim.logits_metric

    def recording_metric(golden_logits, rtl_logits, targets, vocab_size):
        import hashlib
        for i, (g, r) in enumerate(zip(golden_logits, rtl_logits)):
            g = np.asarray(g, dtype=np.float32)[: int(vocab_size)]
            r = np.asarray(r, dtype=np.float32)[: int(vocab_size)]
            g16, r16 = g.astype(np.float16), r.astype(np.float16)
            exact16 = bool(np.array_equal(g16.astype(np.float32), g, equal_nan=True)
                           and np.array_equal(r16.astype(np.float32), r, equal_nan=True))

            def units(x):
                w = x.view(np.uint16).astype(np.int64)
                return np.where(w & 0x8000, -(w & 0x7FFF), w & 0x7FFF)

            d = np.flatnonzero(g.view(np.uint32) != r.view(np.uint32))
            bits.append({"step": i, "words": int(g.size), "rows_are_fp16_values": exact16,
                         "bit_identical": d.size == 0, "differing_words": int(d.size),
                         "max_fp16_units": int(np.abs(units(g16[d]) - units(r16[d])).max()) if d.size else 0,
                         "golden_sha256": hashlib.sha256(g.tobytes()).hexdigest(),
                         "rtl_sha256": hashlib.sha256(r.tobytes()).hexdigest()})
        return metric(golden_logits, rtl_logits, targets, vocab_size)

    cosim.logits_metric = recording_metric
    started = time.monotonic()
    res = cosim.run_cosim_sequence_logits(token_ids=TOKENS, payload=payload, exclude_nodes={"lm_head"})
    seconds = time.monotonic() - started
    steps = [{"program": "prefill", "events": res["n_events_prefill"], "rtl_captures": res["n_rtl_captures_prefill"],
              "summary": res["summary_prefill"]}]
    for s in res["step_results"]:
        steps.append({"program": f"decode step {s['step']}", "token": s["token"], "rtl_captures": s["n_rtl_captures"],
                      "divergence": s["divergence"], "summary": s["summary"]})
    for step, sv in zip(steps, surveys):
        t = sv["tensors"]
        step["survey"] = {
            "tensors": len(t), "compared": sum(x["status"] == "compared" for x in t),
            "not_compared": [x for x in t if x["status"] != "compared"],
            "tensors_with_any_difference": sum(bool(x.get("elements_differing")) for x in t),
            "tensors_over_band": sum(bool(x.get("elements_over_band")) or x.get("exact") is False for x in t),
            "first_differing_tensor": next((x for x in t if x.get("elements_differing")), None),
            "by_class": {},
        }
        for x in t:
            c = step["survey"]["by_class"].setdefault(f'{x["op_class"]} (band {x["band"]})', {
                "tensors": 0, "with_difference": 0, "over_band": 0, "max_fp16_units": 0})
            c["tensors"] += 1
            c["with_difference"] += bool(x.get("elements_differing"))
            c["over_band"] += bool(x.get("elements_over_band")) or x.get("exact") is False
            c["max_fp16_units"] = max(c["max_fp16_units"], int(x.get("max_fp16_units", 0)))
        step["tensor_rows"] = t
    report = {"token_ids": TOKENS, "fixture": str(fixture), "runner": str(cosim.RTL_BINARY),
              "numpy": np.__version__, "torch": torch.__version__, "seconds": seconds,
              "first_divergence": res["divergence"], "logits": res["logits"], "logits_rows": bits, "programs": steps}
    out.write_text(json.dumps(report, indent=1, default=str))
    for s in steps:
        sm = s["summary"]
        print(s["program"], "| events", s.get("events"), "| captures", s["rtl_captures"], "| cycles", sm.get("cycles"),
              "| status", sm.get("status"), "| tensors differing", s["survey"]["tensors_with_any_difference"],
              "of", s["survey"]["compared"], "| over band", s["survey"]["tensors_over_band"])
        f = s["survey"]["first_differing_tensor"]
        if f:
            print("   first tensor with any difference:", f["node"], "pc", f["pc"], f["op_class"], "band", f["band"],
                  "max units", f.get("max_fp16_units"), "elements differing", f["elements_differing"], "of", f["elements"])
        print("   by class:", json.dumps(s["survey"]["by_class"]))
    print("first divergence beyond band:", json.dumps(res["divergence"], default=str))
    print("logits:", json.dumps({k: v for k, v in res["logits"].items() if k != "per_step"}, default=str))
    print("logits rows, golden against RTL:", json.dumps(bits))
    print(f"seconds: {seconds:.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
