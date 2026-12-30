"""Audit software decode coverage independently of measured RTL performance."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import time

import numpy as np

from history import CAPACITY, FAMILIES, decoder_for, hash_bytes, prefix_tokens
from modern import BATCHES, ROOT, workloads
from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.modern_decoder import ModernDecoder
from taccel.runtime.modern_reference import reference_logits
from tools.benchmark_support import source_identity

KEYS = (128, 256, 512, 1024)


def fp32_check(family, n, logits):
    """A diagnostic on synthetic tokens. This is not a language quality metric."""
    m = tiny_modern_model(family)
    m = replace(m, config=replace(m.config, max_seq_len=CAPACITY))
    expected = reference_logits(m, prefix_tokens()[:, :n])[0, -1]
    got = logits.reshape(-1).astype(np.float32)
    delta = got - expected
    return dict(max_abs=float(abs(delta).max()), rmse=float(np.sqrt((delta**2).mean())),
                top1_equal=bool(got.argmax() == expected.argmax()))


def point(decoder, history, family, n, batch):
    programs, refs, audit = workloads(decoder, history / family, n, batch, False, compare_row=True)
    a, v = programs
    if audit[0] != audit[1]:
        raise ValueError("Stock memory or companion deltas differ across schedules")
    logits, kv = a.outputs(refs[0])
    row = dict(family=family, batch=batch, live_keys=n, capacity=CAPACITY,
               data_bytes=len(a.binary.data), data_base=a.binary.data_base,
               vector_dispatches=v.vector_ops, model_id=a.model_id,
               programs=[hash_bytes(p.binary.to_bytes()) for p in programs],
               input_data_sha256=hash_bytes(a.binary.data), output_data_sha256=hash_bytes(refs[0]),
               kv_sha256=hash_bytes(kv.data), logits_sha256=hash_bytes(logits.tobytes()), **audit[0])
    if batch == 1:
        row["dense_fp32"] = fp32_check(family, n, logits)
    return row


def run(history, out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(passed=False, source=source_identity(ROOT), rows=[], unsupported=[])
    for family in FAMILIES:
        decoder = decoder_for(family)
        for n in (2048, 4096):
            model = tiny_modern_model(family)
            try:
                ModernDecoder(replace(model, config=replace(model.config, max_seq_len=n)))
            except ValueError as exc:
                if "1024" not in str(exc):
                    raise
                report["unsupported"].append(dict(family=family, live_keys=n, reason=str(exc)))
            else:
                raise ValueError("Revisit coverage for the new capacity")
        for n in KEYS:
            for batch in BATCHES:
                row = point(decoder, history, family, n, batch)
                report["rows"].append(row)
                print(family, n, batch, row["reference_bytes_different"], flush=True)
                (out / "partial.json").write_text(json.dumps(report) + "\n")
    report.update(passed=True, wall_seconds=time.monotonic()-start,
                  host_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "partial.json").unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.history, args.out)
