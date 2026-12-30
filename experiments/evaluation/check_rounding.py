"""Replay Llama stream 5 at 128 keys and locate the first ABUF rounding difference."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from history import CAPACITY, branch, decoder_for, hash_bytes
from row_reference import RowReference, differences
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.isa.encoding import decode
from taccel.isa.instructions import ConfigTileInsn, MaxAbsReduceFp32Insn, QuantFp32Int8Insn, SyncInsn
from taccel.isa.opcodes import BUF_ABUF
from tools.benchmark_support import check_runner_freshness, sha256_file, validate_runner_summary


def stream_data(decoder, cache, stream):
    layout = build_kv_cache_layout(decoder.packed.config, CAPACITY, n_streams=cache.batch, pad_streams=True)
    spans = np.frombuffer(cache.data, "u1").reshape(-1, cache.batch, layout.stream_span)
    return spans[:, stream].tobytes()


def single_stream(decoder, cache, ids, stream):
    one = replace(cache, batch=1, data=stream_data(decoder, cache, stream))
    return decoder.compile(ids[stream:stream + 1], cache=one, options=CompilerOptions(qkt_vector=False))


def trace(binary, sim):
    """Capture the first ABUF row at each selected SYNC in this straight-line program."""
    sim.load_program(binary)
    snapshots = []
    previous, width = None, 0
    for pc in range(len(binary.instructions) // 8):
        insn = decode(binary.instructions[pc * 8:(pc + 1) * 8])
        sim.step()
        if isinstance(insn, ConfigTileInsn):
            width = (insn.N + 1) * 16
        if isinstance(insn, SyncInsn) and getattr(previous, "dst_buf", None) == BUF_ABUF:
            # MAX_ABS_REDUCE writes scale registers. Its ABUF window is a
            # control sample only and does not check those registers.
            size = width if isinstance(previous, QuantFp32Int8Insn) else 2 * width
            start = previous.dst_off * 16
            row = bytes(sim.state.abuf[start:start + size])
            if not size or len(row) != size:
                raise ValueError("Invalid ABUF window")
            snapshots.append((pc, previous, row))
        previous = insn
    if not sim.state.halted or len(snapshots) != 132:
        raise ValueError("Unexpected instruction trace")
    start = binary.data_base
    return snapshots, bytes(sim.state.dram[start:start + len(binary.data)])


def capture(runner, binary, snapshots, directory):
    # The runner captures raw bytes. Interpret FP16 and INT8 only during comparison.
    requests = []
    for index, (pc, op, row) in enumerate(snapshots):
        n = len(row)
        requests.append(f"{pc},{index},row,{BUF_ABUF},{op.dst_off},1,{n},1,{n},1,{n},0,"
                        "int8,1,physical,retire_cycle")
    (directory / "requests.csv").write_text("\n".join(requests) + "\n")
    (directory / "program.bin").write_bytes(binary.to_bytes())
    subprocess.run([
        str(runner), "--program", "program.bin", "--json-out", "summary.json",
        "--fast-beats", "--beat-interval", "1", "--dram-dump-offset", str(binary.data_base),
        "--dram-dump-size", str(len(binary.data)), "--dram-dump-out", "raw",
        "--snapshot-request", "requests.csv", "--snapshot-manifest-out", "events.json",
        "--snapshot-data-out", "events.bin",
    ], cwd=directory, check=True, timeout=100)
    summary = json.loads((directory / "summary.json").read_text())
    validate_runner_summary(summary)
    events = json.loads((directory / "events.json").read_text())["entries"]
    raw = (directory / "events.bin").read_bytes()
    output = (directory / "raw").read_bytes()
    offset = 0
    for i, (event, (pc, op, row)) in enumerate(zip(events, snapshots, strict=True)):
        expected = dict(pc=pc, event_index=i, buf_id=BUF_ABUF, offset_units=op.dst_off,
                        byte_offset=offset, byte_size=len(row), status="captured",
                        source="physical", capture_phase="retire_cycle")
        if any(event.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unexpected snapshot metadata at index {i}")
        offset += len(row)
    if len(raw) != offset or len(output) != len(binary.data):
        raise ValueError("Incorrect snapshot or output length")
    return raw, output, summary


def compare(program, reference, raw, output):
    snapshots, data = reference
    count, first, offset = 0, None, 0
    for i, (pc, op, row) in enumerate(snapshots):
        observed = raw[offset:offset + len(row)]
        offset += len(row)
        if observed == row:
            continue
        count += 1
        if first is None:
            dtype = np.dtype("i1" if isinstance(op, QuantFp32Int8Insn) else "<f2")
            lane = next(j for j, (a, b) in enumerate(zip(row, observed)) if a != b) // dtype.itemsize
            first = dict(event_index=i, sync_pc=pc, instruction_pc=pc - 1,
                         instruction=type(op).__name__, lane=lane,
                         reference=np.frombuffer(row, dtype)[lane].item(),
                         hardware=np.frombuffer(observed, dtype)[lane].item())
    return dict(snapshots_different=count, first_difference=first, data_sha256=hash_bytes(data),
                **differences(program, data, output))


def replay(runner, program, directory, expected=None):
    runner = runner.resolve()
    check_runner_freshness(Path(__file__).resolve().parents[2], runner)
    binary = program.binary
    stock = trace(binary, Simulator())
    serial = trace(binary, RowReference())
    if expected is not None:
        for (_, data), outputs in zip((stock, serial), expected, strict=True):
            logits, cache = program.outputs(data)
            if (logits.tobytes(), cache.data) != outputs:
                raise ValueError("Isolated software output differs from the original stream")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        raw, output, stats = capture(runner, binary, stock[0], Path(tmp))
    return dict(
        replay_batch=1, numpy_version=np.__version__, runner_sha256=sha256_file(runner),
        program_sha256=hash_bytes(binary.to_bytes()), configuration=stats["configuration"],
        cycles=stats["cycles"], hardware_data_sha256=hash_bytes(output),
        hardware_snapshots_sha256=hash_bytes(raw), snapshots=len(stock[0]),
        reduction_control_windows=sum(isinstance(op, MaxAbsReduceFp32Insn) for _, op, _ in stock[0]),
        stock_vs_hardware=compare(program, stock, raw, output),
        row_reference_vs_hardware=compare(program, serial, raw, output))


def write_report(out, report):
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for result in [report, *report.get("logit_only_replays", [])]:
        check = result["row_reference_vs_hardware"]
        if check["snapshots_different"] or check["reference_bytes_different"]:
            raise ValueError("Row reference disagrees with hardware")


def run(runner, history, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    decoder = decoder_for("llama")
    cache, ids = branch(decoder, history / "llama", 128, 8)
    program = single_stream(decoder, cache, ids, 5)
    report = dict(family="llama", keys=128, source_batch=8, stream_index=5,
                  **replay(runner, program, out.parent))
    write_report(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.runner, args.history, args.out)
