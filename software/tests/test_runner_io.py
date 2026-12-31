"""Check the binary loader and DRAM dump through the synthesizable runner."""
import json
from pathlib import Path
import struct
import subprocess

import pytest

from taccel.assembler.assembler import LEGACY_HEADER_FMT, LEGACY_HEADER_SIZE, MAGIC, ProgramBinary
from taccel.isa.encoding import encode
from taccel.isa.instructions import HaltInsn, StoreInsn, SyncInsn
from taccel.isa.opcodes import BUF_ABUF
from tools.benchmark_support import validate_runner_summary
from .test_vector_integration import runner


pytestmark = pytest.mark.rtl
HALT = encode(HaltInsn())
DRAM_SIZE = 16 * 1024**2


def run(runner, work, payload, *, offset=0, size=128, extra=(), pipe=False, error=None):
    if not pipe:
        (work / "program.bin").write_bytes(payload)
    cmd = [str(runner), "--program", "/dev/stdin" if pipe else "program.bin",
           "--json-out", "summary.json", "--max-cycles", "1000",
           "--dram-dump-offset", str(offset), "--dram-dump-size", str(size),
           "--dram-dump-out", "output.bin", *extra]
    result = subprocess.run(cmd, cwd=work, input=payload if pipe else None, timeout=30)
    summary = json.loads((work / "summary.json").read_text())
    output = work / "output.bin"
    if error:
        assert result.returncode == 2 and summary["status"] == "parse_error"
        assert error in summary["parse_error"]
        assert not output.exists()
        return
    assert result.returncode == 0
    validate_runner_summary(summary)
    return output.read_bytes()


@pytest.mark.parametrize("version,base", [(1, 16), (2, 16), (3, 64)])
def test_program_layout(runner, tmp_path, version, base):
    data = b"payload"
    if version == 1:
        header = struct.pack(LEGACY_HEADER_FMT, MAGIC, 1, 0, 1,
                             LEGACY_HEADER_SIZE + len(HALT), len(data), 0, 0)
        payload = header + HALT + data
    elif version == 2:
        payload = bytearray(ProgramBinary(HALT, data, insn_count=1).to_bytes())
        struct.pack_into(">H", payload, 4, 2)
    else:
        payload = ProgramBinary(HALT, data, insn_count=1, data_base=base,
                                compiler_manifest={"test": True}).to_bytes()
    assert run(runner, tmp_path, payload) == (HALT.ljust(base, b"\0") + data).ljust(128, b"\0")


@pytest.mark.skipif(not Path("/dev/stdin").exists(), reason="requires /dev/stdin")
def test_nonseekable_program(runner, tmp_path):
    payload = ProgramBinary(HALT, b"data", insn_count=1).to_bytes()
    assert run(runner, tmp_path, payload, offset=16, size=4, pipe=True) == b"data"


@pytest.mark.parametrize("via_abuf,folded", [(False, False), (False, True), (True, True)])
def test_runtime_inputs(runner, tmp_path, via_abuf, folded):
    # Copy ABUF patches back to the same location used by direct DRAM loading.
    ops = [StoreInsn(buf_id=BUF_ABUF, sram_off=0, dram_off=4, xfer_len=2),
           SyncInsn(resource_mask=1)] if via_abuf else []
    code = b"".join(map(encode, ops)) + HALT
    program = ProgramBinary(code, b"X" * 96, insn_count=len(ops) + 1, data_base=64,
                            input_offset=0 if via_abuf else 64, cls_token_dram_offset=96,
                            pos_embed_patch_dram_offset=112, pos_embed_cls_dram_offset=144)
    (tmp_path / "patch").write_bytes(b"abcdef")
    (tmp_path / "cls").write_bytes(b"CLS")
    args = ["--patches-raw", "patch", "--patch-rows", "2", "--patch-cols", "3", "--cls-raw", "cls"]
    if folded:
        args.append("--folded-pos-embed")
    expected = b"abc" + bytes(13) + b"def" + bytes(13) + b"CLS" + b"X" * 13
    expected += (bytes(35) if folded else b"X" * 35) + b"X" * 13
    assert run(runner, tmp_path, program.to_bytes(), offset=64, size=96, extra=args) == expected


@pytest.mark.parametrize("offset,value,error", [
    (12, 63, "overlaps header"),
    (16, 0xffffffff, "range exceeds file size"),
    (24, 7, "smaller than instruction payload"),
    (44, 72, "Invalid metadata range"),
    (48, 0xffffffff, "Invalid metadata range"),
])
def test_bad_program_ranges(runner, tmp_path, offset, value, error):
    payload = bytearray(ProgramBinary(HALT, b"data", insn_count=1).to_bytes())
    struct.pack_into(">I", payload, offset, value)
    run(runner, tmp_path, payload, error=error)


@pytest.mark.parametrize("length", [31, 63])
def test_truncated_header(runner, tmp_path, length):
    payload = ProgramBinary(HALT, insn_count=1).to_bytes()[:length]
    run(runner, tmp_path, payload, error="Program too short")


def test_dump_last_chunk(runner, tmp_path):
    data = bytes(range(256)) * 4096 + b"end"
    payload = ProgramBinary(HALT, data, insn_count=1, data_base=64).to_bytes()
    assert run(runner, tmp_path, payload, offset=64, size=len(data)) == data


def test_dump_overrun(runner, tmp_path):
    payload = ProgramBinary(HALT, insn_count=1).to_bytes()
    run(runner, tmp_path, payload, offset=DRAM_SIZE - 1, size=2, error="DRAM dump range exceeds")


def test_snapshot_offsets_and_trace(runner, tmp_path):
    patch = bytes(range(16))
    (tmp_path / "patch").write_bytes(patch)
    requests = [(3, "int8", "sram"), (2, "fp32", "sram"), (2, "int32", "sram"),
                (2, "fp32", "virtual")]
    (tmp_path / "snap.csv").write_text("".join(
        f"0,{i},node{i},0,0,1,16,1,{cols},1,{cols},0,{dtype},1,{source}\n"
        for i, (cols, dtype, source) in enumerate(requests)))
    args = ["--patches-raw", "patch", "--patch-rows", "1", "--patch-cols", "16",
            "--trace-json-out", "trace.json", "--snapshot-request", "snap.csv",
            "--snapshot-manifest-out", "manifest.json", "--snapshot-data-out", "snap.bin"]
    run(runner, tmp_path, ProgramBinary(HALT, insn_count=1).to_bytes(), extra=args)
    # The fp32 tag uses two-byte storage. A virtual tensor writes no payload.
    assert (tmp_path / "snap.bin").read_bytes() == patch[:3] + patch[:4] + patch[:8]
    entries = json.loads((tmp_path / "manifest.json").read_text())["entries"]
    assert [(e["byte_offset"], e["byte_size"]) for e in entries[:3]] == [(0, 3), (3, 4), (7, 8)]
    assert entries[3]["status"] == "skipped_virtual"
    events = json.loads((tmp_path / "trace.json").read_text())["retire_events"]
    assert [(e["pc"], e["opcode"]) for e in events] == [(0, 1)]
