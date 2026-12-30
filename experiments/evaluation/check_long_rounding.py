"""Isolate Llama cache and logit differences at 1024 keys and replay selected streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_rounding import replay, single_stream, stream_data, write_report
from history import CAPACITY, branch, decoder_for, hash_bytes
from row_reference import evaluate
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.compiler.options import CompilerOptions
from tools.verify_modern_decoder import golden


def locate(decoder, history, row):
    batch = row["batch"]
    cache, ids = branch(decoder, history / "llama", 1024, batch)
    program = decoder.compile(ids, cache=cache, options=CompilerOptions(qkt_vector=False))
    stock, serial = golden(program), evaluate(program)
    hashes = dict(program_sha256=hash_bytes(program.binary.to_bytes()),
                  stock_data_sha256=hash_bytes(stock), output_data_sha256=hash_bytes(serial))
    if (hashes["program_sha256"] != row["programs"][0]
            or hashes["stock_data_sha256"] != row["stock_data_sha256"]
            or hashes["output_data_sha256"] != row["output_data_sha256"]):
        raise ValueError(f"Batch {batch} does not reproduce the software matrix")
    outputs = program.outputs(stock), program.outputs(serial)
    a, b = [np.frombuffer(kv.data, "i1") for _, kv in outputs]
    layout = build_kv_cache_layout(decoder.packed.config, CAPACITY, n_streams=batch, pad_streams=True)
    changes = []
    for entry in layout.entries:
        span = slice(entry.byte_offset, entry.byte_offset + layout.stream_span)
        for offset in np.flatnonzero(a[span] != b[span]):
            position, lane = divmod(int(offset), layout.d_head)
            changes.append(dict(stream=entry.stream, layer=entry.layer, kind=entry.kind,
                                head=entry.head, position=position, lane=lane,
                                stock=int(a[span][offset]), row_reference=int(b[span][offset])))
    streams = sorted({c["stream"] for c in changes})
    if len(changes) != row["reference_kv_bytes_different"] or len(streams) != 1:
        raise ValueError(f"Revisit isolated replay for batch {batch} with affected streams {streams}")
    logits = outputs[0][0].view("<u2") != outputs[1][0].view("<u2")
    if np.count_nonzero(logits) != row["reference_logit_words_different"]:
        raise ValueError("Logit difference count disagrees with the software matrix")
    isolated = {}
    for stream in sorted(set(streams) | set(np.flatnonzero(logits.reshape(batch, -1).any(axis=1)).tolist())):
        one = single_stream(decoder, cache, ids, stream)
        expected = [(x[stream].tobytes(), stream_data(decoder, kv, stream)) for x, kv in outputs]
        isolated[stream] = one, expected
    source = dict(batch=batch, kv_bytes_different=len(changes), affected_streams=streams, **hashes)
    return source, changes, isolated


def run(runner, history, matrix, out, include_logits=False):
    raw = matrix.read_bytes()
    audit = json.loads(raw)
    rows = sorted((r for r in audit["rows"] if r["family"] == "llama" and r["live_keys"] == 1024
                   and r["batch"] in (16, 32)), key=lambda r: r["batch"])
    if not audit["passed"] or [r["batch"] for r in rows] != [16, 32]:
        raise ValueError("Expected both 1024-key Llama rows from a completed software matrix")
    decoder = decoder_for("llama")
    a, changes, small = locate(decoder, history, rows[0])
    b, other_changes, large = locate(decoder, history, rows[1])
    # A single replay covers the common stream only if both inputs and both
    # references are byte-identical after extraction.
    if changes != other_changes or small.keys() != {s for s in large if s < a["batch"]}:
        raise ValueError("Affected streams disagree between batches")
    for stream, (program, expected) in small.items():
        other, other_expected = large[stream]
        if program.binary.to_bytes() != other.binary.to_bytes() or expected != other_expected:
            raise ValueError("These two streams need separate replays")
    out.parent.mkdir(parents=True, exist_ok=True)
    shared = changes[0]["stream"]
    program, expected = large[shared]
    report = dict(family="llama", keys=1024, matrix_sha256=hash_bytes(raw),
                  software_batches=[a, b], stream_index=shared,
                  shared_kv_differences=changes, **replay(runner, program, out.parent, expected))
    if include_logits:
        a["all_affected_streams"] = list(small)
        b["all_affected_streams"] = list(large)
        extra = report["logit_only_replays"] = []
        for stream, (program, expected) in large.items():
            if stream == shared:
                continue
            result = replay(runner, program, out.parent, expected)
            extra.append(dict(stream_index=stream, source_batches=[16, 32] if stream in small else [32],
                              **result))
    write_report(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--all", action="store_true", help="also replay streams with logit-only differences")
    args = parser.parse_args()
    run(args.runner, args.history, args.matrix, args.out, args.all)
