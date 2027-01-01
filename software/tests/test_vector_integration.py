"""Exercise the optional MATMUL.V through real fetch, dispatch, SRAM and DMA."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from taccel.assembler.assembler import ProgramBinary
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.isa.encoding import encode
from taccel.isa.instructions import (
    ConfigTileInsn, HaltInsn, LoadInsn, MatmulInsn, StoreInsn, SyncInsn,
)
from taccel.isa.opcodes import BUF_ABUF, BUF_ACCUM, BUF_WBUF
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.benchmark_support import check_runner_freshness, validate_runner_summary
from tools.optimization_matrix import Step, build_program, inspect_output, run_preserved
from tools.train_tiny_fixture import _make_checkpoint_payload


ROOT = Path(__file__).resolve().parents[2]
BASE = 4096
VECTOR = MatmulInsn(src1_buf=BUF_ABUF, src2_buf=BUF_WBUF, dst_buf=BUF_ACCUM, vector=True)
CONFIG = ConfigTileInsn(M=0, N=0, K=3, m_exact=1)


@pytest.fixture(scope="module")
def runner():
    default = ROOT / "rtl/verilator/build/run_program_synth/Vtaccel_top"
    binary = Path(os.environ.get("TACCEL_VECTOR_RUNNER", default)).resolve()
    if not binary.is_file():
        pytest.skip("Build run_program_synth or set TACCEL_VECTOR_RUNNER")
    check_runner_freshness(ROOT, binary)
    return binary


def run(runner, work, ops, data=b"", *, interval=1, expected_fault=0, fault_opcode=0x0A,
        stream_fault=False):
    words = [op if isinstance(op, bytes) else encode(op) for op in [*ops, HaltInsn()]]
    program = ProgramBinary(instructions=b"".join(words), insn_count=len(words),
                            data=bytes(data), data_base=BASE)
    (work / "program.bin").write_bytes(program.to_bytes())
    cmd = [str(runner), "--program", "program.bin", "--fast-beats",
           "--beat-interval", str(interval), "--json-out", "summary.json",
           "--max-cycles", "200000"]
    if data:
        cmd += ["--dram-dump-offset", str(BASE), "--dram-dump-size", str(len(data)),
                "--dram-dump-out", "output.bin"]
    subprocess.run(cmd, check=True, cwd=work, timeout=60)
    result = json.loads((work / "summary.json").read_text())
    if expected_fault:
        assert result["status"] == "fault" and result["fault_code"] == expected_fault
        assert result["fault_context"]["opcode"] == fault_opcode
        assert not result["vector_dispatches"]
        if stream_fault:  # DMA checks the DRAM range after MATMUL.S dispatch.
            assert result["stream_gemv_dispatches"] == 1 and not result["stream_gemv_beats"]
            assert not result["dma"]["accepted_bytes"]
            assert not result["sram_accesses"]["accum"]["writes"]
        else:
            assert not result["busy_cycles"]["systolic"]
        return
    validate_runner_summary(result)
    # Independently execute the same instruction bytes in the software model.
    sim = Simulator()
    sim.load_program(program)
    sim.run()
    assert sim.state.halted
    output = (work / "output.bin").read_bytes()
    assert output == sim.state.dram[BASE:BASE + len(data)]
    return result, output


@pytest.mark.rtl
@pytest.mark.parametrize("width,live,interval", [
    (16, 1, 1), (32, 16, 2), (64, 17, 4), (16, 63, 1),
    (32, 257, 2), (64, 512, 1), (64, 959, 4), (64, 960, 1),
])
def test_vector_dma_interlocks_and_exact_writes(runner, tmp_path, width, live, interval):
    # Use the highest legal query and key addresses. Overwrite only the
    # selected score row, preserving nonzero adjacent accumulator contents.
    n = (live + 15) // 16 * 16
    rng = np.random.default_rng(live)
    q = np.full(width, -128, dtype=np.int8)
    k = rng.integers(-128, 128, (n, width), dtype=np.int8)
    k[0] = -128
    k[1] = 127
    k[live:] = 0
    expected = k.astype(np.int32) @ q.astype(np.int32)
    qoff, koff = 8192 - width // 16, 16384 - k.size // 16
    tail = 0 if live == 960 else 16
    dst = 4096 - n // 4 - tail
    guard = bytes([0xa5]) * 16
    initial = guard * (1 + n // 4 + tail)
    data = q.tobytes() + k.tobytes() + initial
    base = BASE // 16
    key = base + width // 16
    scores = key + k.size // 16
    ops = [
        LoadInsn(buf_id=BUF_ACCUM, sram_off=dst-1, dram_off=scores, xfer_len=len(initial)//16),
        LoadInsn(buf_id=BUF_ABUF, sram_off=qoff, dram_off=base, xfer_len=width//16),
        ConfigTileInsn(M=0, N=n//16-1, K=width//16-1, m_exact=1),
        # Deliberately omit both fences. The controller must wait for the
        # key LOAD and then hold off the dependent STORE until the last write.
        LoadInsn(buf_id=BUF_WBUF, sram_off=koff, dram_off=key, xfer_len=k.size//16),
        MatmulInsn(src1_buf=BUF_ABUF, src1_off=qoff, src2_buf=BUF_WBUF,
                   src2_off=koff, dst_buf=BUF_ACCUM, dst_off=dst, vector=True),
        ConfigTileInsn(M=1, N=2, K=2),  # must not change the in-flight shape
        StoreInsn(buf_id=BUF_ACCUM, sram_off=dst-1, dram_off=scores,
                  xfer_len=len(initial)//16),
        SyncInsn(resource_mask=3),
    ]
    res, raw = run(runner, tmp_path, ops, data, interval=interval)
    assert raw[-len(initial):] == guard + expected.astype("<i4").tobytes() + guard * tail
    assert res["vector_dispatches"] == 1
    assert res["port_a"]["dma_sys_cobusy"] == 0
    assert res["busy_cycles"]["systolic"] == res["vector_busy_cycles"] == (width+13)*(n//16)
    # Count enabled 128-bit ports, including repeated query reads, DMA
    # initialization and the store of all guard words.
    assert res["array_steps"] == 0
    assert res["sram_accesses"] == {
        "abuf": {"reads": k.size // 16, "writes": width // 16},
        "wbuf": {"reads": k.size // 16, "writes": k.size // 16},
        "accum": {"reads": len(initial) // 16, "writes": len(initial) // 16 + n // 4},
    }


@pytest.mark.rtl
@pytest.mark.parametrize("buf,offset,transpose,interval,can_overlap", [
    (BUF_WBUF, 0, False, 1, True),       # ends at the first active key
    (BUF_WBUF, 1024, False, 4, True),    # begins immediately after the last
    (BUF_WBUF, 1, False, 1, False),      # overlaps the first row only
    (BUF_WBUF, 1023, False, 1, False),   # overlaps the last row only
    (BUF_WBUF, 512, False, 1, False),    # entire active slot
    (BUF_WBUF, 1024, True, 1, False),
    (BUF_ABUF, 1024, False, 1, False),
    (BUF_ACCUM, 1024, False, 1, False),
])
def test_vector_prefetch_interlocks(runner, tmp_path, buf, offset, transpose,
                                    interval, can_overlap):
    # Each matrix spans 512 WBUF rows. Reconfigure the next instruction
    # during scoring to ensure the hazard check uses the saved range.
    rng = np.random.default_rng(22)
    base, rows = BASE // 16, 512
    data = rng.bytes(64 + 2 * rows * 16) + bytes(2 * 128 * 4)
    shape = ConfigTileInsn(N=7, K=3, m_exact=1)
    next_slot = offset if buf == BUF_WBUF else rows
    ops = [
        LoadInsn(buf_id=BUF_ABUF, dram_off=base, xfer_len=4),
        LoadInsn(buf_id=BUF_WBUF, sram_off=rows, dram_off=base + 4, xfer_len=rows),
        shape,
        MatmulInsn(src1_buf=BUF_ABUF, src2_buf=BUF_WBUF, src2_off=rows,
                   dst_buf=BUF_ACCUM, vector=True),
        ConfigTileInsn(m_exact=1),
        LoadInsn(buf_id=buf, sram_off=offset, dram_off=base + 4 + rows,
                 xfer_len=rows, transpose=int(transpose), cols_log2=2 if transpose else 0),
        shape,
        # No SYNC. The second vector must wait even if slow DMA outlives
        # the first vector. The final store observes both complete scores.
        MatmulInsn(src1_buf=BUF_ABUF, src2_buf=BUF_WBUF, src2_off=next_slot,
                   dst_buf=BUF_ACCUM, dst_off=32, vector=True),
        StoreInsn(buf_id=BUF_ACCUM, dram_off=base + 4 + 2 * rows, xfer_len=64),
        SyncInsn(resource_mask=3),
    ]
    stats, _ = run(runner, tmp_path, ops, data, interval=interval)
    overlap = stats.get("vector_dma_overlap_cycles", 0)
    assert stats["vector_dispatches"] == 2
    assert stats["vector_busy_cycles"] == 2 * 8 * 77
    assert overlap == stats["port_a"]["dma_sys_cobusy"]
    assert (overlap > 0) == can_overlap
    if can_overlap:
        assert overlap <= 8 * 77


@pytest.mark.rtl
def test_shared_slot_retries_array_and_vector(runner, tmp_path):
    rng = np.random.default_rng(42)
    a, b = (rng.integers(-128, 128, (16, 16), dtype=np.int8) for _ in range(2))
    data = a.tobytes() + b.tobytes() + bytes(72 * 16)
    base = BASE // 16
    ops = [
        LoadInsn(buf_id=BUF_ABUF, dram_off=base, xfer_len=16),
        LoadInsn(buf_id=BUF_WBUF, dram_off=base+16, xfer_len=16),
        SyncInsn(resource_mask=1),
        ConfigTileInsn(M=0, N=0, K=0, m_exact=1),
        VECTOR,
        MatmulInsn(src1_buf=0, src2_buf=1, dst_buf=2, dst_off=4, sreg=15),
        MatmulInsn(src1_buf=0, src1_off=1, src2_buf=1, dst_buf=2, dst_off=68, vector=True),
        SyncInsn(resource_mask=2),
        StoreInsn(buf_id=BUF_ACCUM, dram_off=base+32, xfer_len=72),
        SyncInsn(resource_mask=1),
    ]
    res, raw = run(runner, tmp_path, ops, data)
    a, b = a.astype(np.int32), b.astype(np.int32)
    expected = np.concatenate([a[0] @ b.T, (a @ b).ravel(), a[1] @ b.T])
    assert raw[512:] == expected.astype("<i4").tobytes()
    assert res["vector_dispatches"] == 2 and res["vector_busy_cycles"] == 58
    assert res["sync_wait_cycles"]["systolic"] > 0


@pytest.mark.rtl
@pytest.mark.parametrize("config,change,code", [
    (None, 0, 4),
    (ConfigTileInsn(M=1, m_exact=1), 0, 6),
    (ConfigTileInsn(m_exact=0), 0, 6),
    (ConfigTileInsn(m_exact=2), 0, 6),
    (ConfigTileInsn(K=2, m_exact=1), 0, 6),
    (ConfigTileInsn(N=60, m_exact=1), 0, 6),
    (ConfigTileInsn(weight_int4=True, m_exact=1), 0, 6),
    (CONFIG, 1, 6),                    # accumulate
    (CONFIG, 1 << 57, 6),              # WBUF query
    (CONFIG, 2 << 21, 6),              # ABUF result
    (CONFIG, 3 << 57, 5),              # reserved source
    (CONFIG, 1 << 21, 5),              # reserved destination
    (CONFIG, 1 << 1, 5),               # not the escape
    (CONFIG, 8189 << 41, 6),           # last query read outside ABUF
    (CONFIG, 16321 << 23, 6),          # last key read outside WBUF
    (CONFIG, 4093 << 5, 6),            # last score write outside ACCUM
    (CONFIG, 65535 << 23, 6),          # malformed offset must not wrap
])
def test_vector_rejected_before_issue(runner, tmp_path, config, change, code):
    word = int.from_bytes(encode(VECTOR), "big") ^ change
    ops = [] if config is None else [config]
    run(runner, tmp_path, [*ops, word.to_bytes(8, "big")], expected_fault=code)


@pytest.mark.rtl
@pytest.mark.parametrize("batch", [1, 16])
def test_compiled_decoder_with_short_cache_tail(runner, tmp_path, batch):
    # 17 allocated positions in a 32-key tile force an explicit zero fill.
    # A batch of one uses the per-head emitter. Sixteen uses grouped heads.
    payload = _make_checkpoint_payload(n_layer=1, n_head=4, d_model=64,
                                       block_size=17, weight_scale=.08)
    plain, vector = [
        build_stage3_tiny_decoder_bundle(
            payload, batch=batch, smoke_decode_steps=16, calibration_scales={},
            compiler_options=CompilerOptions(qkt_vector=enabled),
        ) for enabled in (False, True)
    ]

    def reference(step, kv=None):
        program, layout = build_program(plain, step, kv)
        sim = Simulator()
        sim.load_program(program)
        sim.run()
        assert sim.state.halted
        i = layout["data_base"]
        data = bytes(sim.state.dram[i:i + layout["data_bytes"]])
        return inspect_output(data, layout, plain.build.bundle.shared_data)

    _, history = reference(Step("start", "prefill", 0, batch, True))
    assert any(history)
    step = Step("next", "decode", 1, batch, True)
    expected, kv = reference(step, history)
    program, layout = build_program(vector, step, history)
    result, data = run_preserved(runner, program, layout, tmp_path / "run",
                                 max_cycles=1000000, beat_interval=1, expected_fetch=True)
    actual, output_kv = inspect_output(data, layout, vector.build.bundle.shared_data)
    assert result["vector_dispatches"] == 4 * batch
    assert result["vector_busy_cycles"] == 4 * batch * 2 * (16 + 13)
    assert actual["logits"]["sha256"] == expected["logits"]["sha256"]
    assert output_kv == kv and output_kv != history


@pytest.mark.rtl
@pytest.mark.parametrize("batch", [1, 16])
def test_variable_attention_reduces_decode_work(runner, tmp_path, batch):
    # Two live tiles out of five. Give the masked suffix nonzero data too.
    capacity, live = 65, 17
    payload = _make_checkpoint_payload(n_layer=1, n_head=4, d_model=64,
                                       block_size=capacity, weight_scale=.08)
    step = Step("next", "decode", live - 1, batch, True)
    results = []
    for variable, prefetch in ((False, False), (True, False), (True, True)):
        tiny = build_stage3_tiny_decoder_bundle(
            payload, batch=batch, smoke_decode_steps=capacity - 1, calibration_scales={},
            compiler_options=CompilerOptions(qkt_vector=True, variable_attention=variable,
                                             key_prefetch=prefetch),
        )
        size = tiny.build.kv_layout.kv_cache_size
        history = np.random.default_rng(48).integers(-24, 25, size, dtype=np.int8).tobytes()
        program, layout = build_program(tiny, step, history)
        stats, data = run_preserved(runner, program, layout, tmp_path / f"{variable}-{prefetch}",
                                    max_cycles=1000000, beat_interval=1, expected_fetch=True)
        actual, kv = inspect_output(data, layout, tiny.build.bundle.shared_data)
        assert stats["vector_dispatches"] == 4 * batch
        assert stats["vector_busy_cycles"] == 4 * batch * (2 if variable else 5) * (16 + 13)
        assert kv != history
        results.append((stats, actual["logits"]["sha256"], kv))

    fixed, shorter, prefetched = results
    assert fixed[1:] == shorter[1:] == prefetched[1:]
    assert not shorter[0].get("vector_dma_overlap_cycles", 0)
    for key in ("dma", "retired_instructions", "sram_accesses", "vector_busy_cycles"):
        assert shorter[0][key] == prefetched[0][key]
    if batch == 1:
        assert shorter[0]["program_sha256"] == prefetched[0]["program_sha256"]
    else:
        assert prefetched[0]["vector_dma_overlap_cycles"] > 0
        assert prefetched[0]["cycles"] < shorter[0]["cycles"]
    assert shorter[0]["cycles"] < fixed[0]["cycles"]
    # K and V have 65 physical rows each. Score scales have 80 padded entries.
    saved = 4 * batch * (2 * (capacity - 32) * 16 + (80 - 32) * 2)
    assert fixed[0]["dma"]["read_bytes"] - shorter[0]["dma"]["read_bytes"] == saved
