"""MATMUL.S encoding, eligibility and complete decoder equivalence."""
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from taccel.assembler import Assembler, Disassembler
from taccel.assembler.assembler import relocate_set_addr_pairs
from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.modern_decoder import ModernDecoder
from taccel.compiler.options import CompilerOptions
from taccel.golden_model import systolic
from taccel.golden_model.memory import DRAMAccessError, SRAMAccessError
from taccel.golden_model.simulator import ConfigError, Simulator
from taccel.isa import (
    ConfigTileInsn, LoadInsn, MatmulInsn, SetAddrHiInsn, SetAddrLoInsn, StoreInsn, decode, encode,
)
from taccel.isa.opcodes import BUF_ABUF, BUF_ACCUM, BUF_WBUF
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.benchmark_support import check_runner_freshness
from tools.optimization_matrix import Step, build_program, inspect_output, run_preserved
from tools.train_tiny_fixture import _make_checkpoint_payload
from tools.verify_modern_decoder import _hardware, golden
from .test_vector_integration import BASE, ROOT, run

STREAM = MatmulInsn(stream=True, dst_buf=BUF_ACCUM)
CONFIG = ConfigTileInsn(m_exact=1)
BASELINE = CompilerOptions(qkt_vector=True, variable_attention=True)
STREAMING = replace(BASELINE, stream_gemv=True)


@pytest.fixture(scope="module")
def stream_runner():
    path = os.environ.get("TACCEL_STREAM_RUNNER")
    if not path:
        pytest.skip("Set TACCEL_STREAM_RUNNER to the STREAM_GEMV_ENABLE=1 build")
    binary = Path(path).resolve()
    check_runner_freshness(ROOT, binary)
    return binary


@pytest.mark.rtl
@pytest.mark.parametrize("k,n,interval", [
    (16, 16, 1), (48, 16, 4), (80, 48, 2), (768, 160, 1),
    (256, 512, 1), (256, 1024, 4), (16384, 16, 1),
])
def test_stream_weights(stream_runner, tmp_path, k, n, interval):
    rng = np.random.default_rng(91)
    x = rng.integers(-128, 128, k, dtype=np.int8)
    w = rng.integers(-128, 128, (k, n), dtype=np.int8)
    x[:16] = -128
    w[:, 0] = -128
    # Begin near a 4 KiB boundary. Preserve both ACCUM sentinels and WBUF.
    weight = ((k + 4095) // 4096) * 4096 - 16
    if weight < k:
        weight += 4096
    out = weight + w.size
    data = x.tobytes() + bytes(weight - k) + w.tobytes() + rng.bytes(n*4 + 48)
    dst = 4095 - n // 4
    src = 8192 - k // 16
    ops = [
        LoadInsn(buf_id=BUF_ACCUM, sram_off=dst-1, xfer_len=n//4+2, dram_off=(BASE+out)//16),
        LoadInsn(buf_id=BUF_WBUF, xfer_len=1, dram_off=(BASE+out)//16+n//4+2),
        LoadInsn(buf_id=BUF_ABUF, sram_off=src, xfer_len=k//16, dram_off=BASE//16),
        SetAddrLoInsn(addr_reg=0, imm28=BASE+weight),
        ConfigTileInsn(K=k//16-1, N=n//16-1, m_exact=1),
        MatmulInsn(stream=True, src1_off=src, dst_buf=BUF_ACCUM, dst_off=dst),
        # The stream must keep its shape and address. The stores must wait
        # through the final drain without a compiler-inserted SYNC.
        ConfigTileInsn(), SetAddrLoInsn(addr_reg=0, imm28=0),
        StoreInsn(buf_id=BUF_ACCUM, sram_off=dst-1, xfer_len=n//4+2, dram_off=(BASE+out)//16),
        StoreInsn(buf_id=BUF_WBUF, xfer_len=1, dram_off=(BASE+out)//16+n//4+2),
    ]
    stats, output = run(stream_runner, tmp_path, ops, data, interval=interval)
    expected = (x.astype(np.int32) @ w.astype(np.int32)).astype("<i4").tobytes()
    assert output == data[:out+16] + expected + data[out+16+n*4:]
    assert stats["stream_gemv_dispatches"] == 1
    assert stats["stream_gemv_beats"] == k*n//16
    assert stats["stream_gemv_cycles"] == stats["busy_cycles"]["systolic"]
    assert stats["sram_accesses"]["wbuf"] == {"reads": 1, "writes": 1}
    assert stats["sram_accesses"]["abuf"]["reads"] == k//16


def test_stream_wire_and_assembly():
    insn = replace(STREAM, src1_off=24, dst_off=11)
    bits = encode(insn)
    assert int.from_bytes(bits, "big") == (10<<59 | 24<<41 | 3<<39 | 2<<21 | 11<<5 | 12<<1)
    assert decode(bits) == insn
    # sreg=12 in an ordinary MATMUL retains its old meaning.
    ordinary = replace(insn, stream=False, src2_buf=BUF_WBUF, sreg=12)
    assert decode(encode(ordinary)) == ordinary
    asm = Assembler()
    p = asm.assemble("MATMUL.S ABUF[24], R0, ACCUM[11]\nHALT")
    assert p.get_instruction_bytes(0) == bits
    lines = [s.split("] ", 1)[1] for s in Disassembler().disassemble(p).splitlines()]
    assert asm.assemble("\n".join(lines)).instructions == p.instructions
    for line in ("MATMUL.S ABUF[0], R1, ACCUM[0]", "MATMUL.S ABUF[0], R0, ACCUM[0], acc=1",
                 "MATMUL ABUF[0], WBUF[0], ACCUM[0], stream=1"):
        with pytest.raises(SyntaxError):
            asm.assemble(line)
    for fields in (dict(flags=1), dict(sreg=12), dict(src2_off=1), dict(vector=True),
                   dict(src2_buf=BUF_WBUF), dict(src1_buf=1), dict(dst_buf=0), dict(stream=1)):
        with pytest.raises(ValueError):
            replace(STREAM, **fields)


@pytest.mark.parametrize("config,base,insn,error", [
    ((0, 0, 0, False, 0), 0, STREAM, ConfigError),
    ((0, 0, 0, True, 1), 0, STREAM, ConfigError),
    ((0, 64, 0, False, 1), 0, STREAM, ConfigError),
    ((0, 63, 16, False, 1), 0, STREAM, ConfigError),
    ((0, 0, 0, False, 1), 1, STREAM, ConfigError),
    ((0, 0, 0, False, 1), 1<<55, STREAM, DRAMAccessError),
    ((0, 0, 1, False, 1), 0, replace(STREAM, src1_off=8191), SRAMAccessError),
    ((0, 0, 0, False, 1), 0, replace(STREAM, dst_off=4093), SRAMAccessError),
])
def test_reject_before_write(config, base, insn, error):
    state = Simulator().state
    state.tile_config = config
    state.addr_regs[0] = base
    state.accum.fill(91)
    with pytest.raises(error):
        systolic.execute_matmul(state, insn)
    assert np.all(state.accum == 91)


@pytest.mark.rtl
@pytest.mark.parametrize("config,mask,base,code", [
    (None, 0, 0, 4), (ConfigTileInsn(), 0, 0, 6), (replace(CONFIG, M=1), 0, 0, 6),
    (replace(CONFIG, weight_int4=True), 0, 0, 6), (replace(CONFIG, N=64), 0, 0, 6),
    (replace(CONFIG, N=63, K=1023), 0, 0, 6), (replace(CONFIG, N=63, K=16), 0, 0, 6),
    (CONFIG, 1, 0, 6), (CONFIG, 1 << 23, 0, 6), (CONFIG, 1 << 57, 0, 6),
    (CONFIG, 2 << 21, 0, 6), (CONFIG, 4093 << 5, 0, 6), (CONFIG, 0, 3, 6),
    (replace(CONFIG, K=1), 8191 << 41, 0, 6), (CONFIG, 1 << 1, 0, 5),
])
def test_invalid_stream_never_issues(stream_runner, tmp_path, config, mask, base, code):
    bits = (int.from_bytes(encode(STREAM), "big") ^ mask).to_bytes(8, "big")
    ops = [SetAddrLoInsn(imm28=base)] + ([] if config is None else [config])
    run(stream_runner, tmp_path, [*ops, bits], expected_fault=code)


@pytest.mark.rtl
def test_stream_dram_fault(stream_runner, tmp_path):
    run(stream_runner, tmp_path, [SetAddrHiInsn(imm28=256), CONFIG, STREAM],
        expected_fault=2, stream_fault=True)


@pytest.mark.rtl
def test_disabled_stream(tmp_path):
    binary = os.environ.get("TACCEL_NO_STREAM_RUNNER")
    if not binary:
        pytest.skip("Set TACCEL_NO_STREAM_RUNNER to a STREAM_GEMV_ENABLE=0 build")
    runner = Path(binary).resolve()
    check_runner_freshness(ROOT, runner)
    run(runner, tmp_path, [CONFIG, STREAM], expected_fault=6)


def tiny_pair(batch, width=64, baseline=BASELINE):
    payload = _make_checkpoint_payload(n_layer=1, n_head=4 if width == 64 else 12,
                                       d_model=width, block_size=65, weight_scale=.08)
    return [build_stage3_tiny_decoder_bundle(
        payload, batch=batch, smoke_decode_steps=64, calibration_scales={},
        compiler_options=opts) for opts in (baseline, replace(baseline, stream_gemv=True))]


COMBINED = replace(BASELINE, key_prefetch=True, reuse_qkv_quantization=True,
                   reuse_fc2_quantization=True, real_row_fc2_loads=True,
                   shared_data_layout=True, deduplicate_data=True, indexed_liveness=True)


@pytest.mark.parametrize("batch,width,baseline", [
    (1, 64, CompilerOptions()), (16, 64, BASELINE), (1, 768, BASELINE), (1, 768, COMBINED),
])
def test_decode_only_and_tile_coverage(batch, width, baseline):
    old, new = tiny_pair(batch, width, baseline)
    assert old.build.bundle.prefill_instrs == new.build.bundle.prefill_instrs
    assert old.build.bundle.shared_data == new.build.bundle.shared_data
    cg = new.build.decode_codegen
    events = [e for e in cg.optimization_events if e["kind"] == "stream_gemv"]
    if batch != 1:
        assert not events and new.build.bundle.decode_instrs == old.build.bundle.decode_instrs
        return
    assert sum(isinstance(i, MatmulInsn) and i.stream for i in cg.instructions) == len(events)
    names = {e["node"] for e in events}
    assert {"block0_fc1", "block0_fc2", "block0_out_proj", "lm_head"} <= names
    for h in range(width//(16 if width == 64 else 64)):
        assert all(f"block0_head{h}_{kind}" in names for kind in ("query", "key", "value"))
    assert sum(e["weight_bytes"] for e in events if e["node"].startswith("block0_")) == 12*width**2
    assert cg.compilation_metrics()["dma_load_bytes"] == old.build.decode_codegen.compilation_metrics()["dma_load_bytes"]
    if width == 768:
        assert sum(e["node"] == "block0_fc2" for e in events) > 1
    step = Step("next", "decode", 16, 1, True)
    kv = np.random.default_rng(48).bytes(new.build.kv_layout.kv_cache_size)
    images = []
    for tiny in (old, new):
        pb, layout = build_program(tiny, step, kv)
        sim = Simulator()
        sim.load_program(pb)
        sim.state.accum.fill(73)
        sim.run()
        assert sim.state.halted
        images.append(bytes(sim.state.dram[pb.data_base:pb.data_base+layout["data_bytes"]]))
    assert images[0] == images[1]


def paired_programs(pair, step, histories):
    # The shorter decode stream also moves prefill data in a shared bundle.
    # Match the data addresses so page splits cannot skew either timing.
    base = max(tiny.build.bundle.data_base for tiny in pair)
    for tiny, history in zip(pair, histories):
        pb, layout = build_program(tiny, step, history)
        if pb.data_base != base:
            code = bytes(relocate_set_addr_pairs(pb.instructions, base - pb.data_base))
            pb = replace(pb, instructions=code, data_base=base)
            layout = dict(layout, data_base=base)
        yield pb, layout


@pytest.mark.rtl
@pytest.mark.parametrize("baseline", [BASELINE, COMBINED])
def test_gpt2_stream_continuation(stream_runner, tmp_path, baseline):
    pair = tiny_pair(1, baseline=baseline)
    histories = [None, None]
    for pos in (0, 1, 2):
        results = []
        step = Step("next", "decode" if pos else "prefill", pos, 1, True)
        for j, (pb, layout) in enumerate(paired_programs(pair, step, histories)):
            tiny = pair[j]
            stats, data = run_preserved(stream_runner, pb, layout, tmp_path / f"{j}-{pos}",
                                        max_cycles=1000000, beat_interval=1, expected_fetch=True)
            _, histories[j] = inspect_output(data, layout, tiny.build.bundle.shared_data)
            results.append((stats, data))
        (a, x), (b, y) = results
        assert x == y and histories[0] == histories[1] and any(histories[0])
        assert a["dma"]["read_bytes"] == b["dma"]["read_bytes"]
        assert a["vector_dispatches"] == b["vector_dispatches"]
        if pos:
            assert b["stream_gemv_dispatches"] == 16
            assert b["cycles"] < a["cycles"]
            assert a["sram_accesses"]["wbuf"]["writes"] - b["sram_accesses"]["wbuf"]["writes"] == b["stream_gemv_beats"]
        else:
            assert a["program_sha256"] == b["program_sha256"]


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_modern_stream_only_on_single_decode(family):
    decoder = ModernDecoder(tiny_modern_model(family), capacity=17)
    for batch in (1, 2):
        ids = np.full((batch, 3), 15)
        a = decoder.compile(ids, options=BASELINE)
        b = decoder.compile(ids, options=STREAMING)
        assert a.binary == b.binary
        _, cache = a.outputs(golden(a))
        a, b = (decoder.compile(ids[:, :1], cache=cache, options=o) for o in (BASELINE, STREAMING))
        assert (a.binary.instructions != b.binary.instructions) == (batch == 1)
        assert golden(a) == golden(b)


@pytest.mark.rtl
@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_modern_stream_hardware(family, stream_runner, tmp_path):
    decoder = ModernDecoder(tiny_modern_model(family), capacity=17)
    prefill = decoder.compile([[1, 2, 3]])
    _, cache = prefill.outputs(golden(prefill))
    baseline = decoder.compile([[4]], cache=cache, options=BASELINE)
    expected = golden(baseline)
    for j, options in enumerate((BASELINE, STREAMING)):
        p = decoder.compile([[4]], cache=cache, options=options)
        folder = tmp_path / str(j)
        _hardware(p, stream_runner, folder, expected, False)
        stats = json.loads((folder / "runner.json").read_bytes())
        assert bool(stats.get("stream_gemv_dispatches")) == options.stream_gemv


@pytest.mark.rtl
@pytest.mark.parametrize("width,interval", [(64, 1), (768, 1), (768, 4)])
def test_stream_decode_at_fixed_addresses(width, interval, stream_runner, tmp_path):
    """One synthetic GPT-2 block. Both schedules start with the same 16-token history."""
    pair = tiny_pair(1, width)
    size = pair[0].build.kv_layout.kv_cache_size
    kv = np.random.default_rng(48).integers(-24, 25, size, dtype=np.int8).tobytes()
    step = Step("next", "decode", 16, 1, True)
    runs = []
    for j, (pb, layout) in enumerate(paired_programs(pair, step, [kv, kv])):
        if j == 0:
            initial = pb.data
            sim = Simulator()
            sim.load_program(pb)
            sim.run()
            assert sim.state.halted
            base = pb.data_base
            expected = sim.state.dram[base:base + layout["data_bytes"]]
        else:
            assert pb.data_base == base and pb.data == initial
        stats, data = run_preserved(stream_runner, pb, layout, tmp_path / str(j),
                                    max_cycles=5_000_000, beat_interval=interval, expected_fetch=True)
        inspect_output(data, layout, pair[j].build.bundle.shared_data)
        # The RTL GELU approximation can differ in scratch. Check all logits
        # and cache bytes against software, then the entire image across RTL runs.
        assert data[layout["logits_offset"]:] == expected[layout["logits_offset"]:]
        runs.append((stats, data))
    (before, x), (after, y) = runs
    assert x == y
    assert before["dma"] == after["dma"]
    assert before["vector_dispatches"] == after["vector_dispatches"]
    vocab_pad = (pair[0].config.vocab_size + 15) // 16 * 16
    assert after["stream_gemv_beats"] * 16 == 12 * width**2 + vocab_pad * width
    assert after["cycles"] < before["cycles"]
    print(f"width={width} interval={interval} cycles={before['cycles']} -> {after['cycles']}")
