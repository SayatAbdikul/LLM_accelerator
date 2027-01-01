"""Packed QK scheduling, relocation, row ownership and decoder regressions."""
from dataclasses import replace

import numpy as np
import pytest

from taccel.compiler.codegen import CodeGenerator
from taccel.compiler.ir import IRNode
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.compiler.model_config import ModelConfig
from taccel.compiler.options import CompilerOptions
from taccel.compiler.qkt_selection import select_qkt_vector
from taccel.compiler.tiler import pad_dim
from taccel.compiler.w8a16_emit.packed_attn import emit_packed_qkt_matmul
from taccel.golden_model.simulator import Simulator
from taccel.isa.encoding import decode, encode
from taccel.isa.opcodes import BUF_WBUF, Opcode
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.optimization_matrix import build_program, inspect_output, workload_steps
from tools.train_tiny_fixture import _make_checkpoint_payload


def _group(width, window, heads, *, enabled=True, stream_name="decode", prefetch=False):
    config = ModelConfig("decoder", 1, 12, 12 * width, width, 48 * width, 32, window, "token_pos")
    layout = build_kv_cache_layout(config, n_streams=3)
    names = [f"q{h}" for h in heads]
    cg = CodeGenerator({}, {name: 2.0 ** -i for i, name in enumerate(names)}, {},
                       model_config=config, stream_name=stream_name, kv_layout=layout,
                       options=CompilerOptions(qkt_vector=enabled, key_prefetch=prefetch), target="rtl-gen2")
    cg.dram_layout["__zero_pad__"] = layout.kv_cache_size
    for name in names:
        cg.mem.abuf.alloc(name, 16 * width * 2)
    node = IRNode("packed_qkt_matmul", "group", names, (16, window), {
        "n_head": len(heads), "d_model": len(heads) * width, "d_head": width,
        "key_len": window, "stream": 2, "q_scale_keys": names, "block_idx": 0,
        "stream_k": True, "k_heads": heads, "query_len": 1,
    })
    return cg, node


def _scores(cg, node):
    sim = Simulator()
    state = sim.state
    state.accum.fill(0x13579)
    rng = np.random.default_rng(58)
    state.dram[:cg.kv_layout.kv_cache_size] = rng.bytes(cg.kv_layout.kv_cache_size)
    state.abuf[:] = rng.integers(-10, 11, len(state.abuf) // 2).astype("<f2").tobytes()
    state.wbuf[:] = rng.bytes(len(state.wbuf))
    # Supply the relocated KV bank bases. The zero block follows all banks.
    for site in cg.relocation_sites:
        if site.symbol != "data_base":
            cg.instructions[site.local_lo_pc].imm28 = cg.kv_layout.bank_symbols[site.symbol]
    for insn in cg.instructions:
        sim._execute(decode(encode(insn)))
    n = node.attrs["n_head"] * pad_dim(node.attrs["key_len"])
    if cg.options.qkt_vector:
        assert np.all(state.accum[n:] == 0x13579)
    return state.accum[:n].reshape(node.attrs["n_head"], -1)


@pytest.mark.parametrize("width,window,heads", [
    (16, 16, [11]),  # one-head group tail
    (32, 17, [4, 2, 6]),  # next stream contains unrelated, nonzero data
    (64, 512, list(range(8, 12))),  # cache bank rollover
    (64, 960, [0, 5, 6, 10]),  # maximum hardware window, nonconsecutive heads
])
def test_packed_vector_scores_and_resources(width, window, heads):
    baseline, node = _group(width, window, heads, enabled=False)
    candidate, _ = _group(width, window, heads)
    for cg in (baseline, candidate):
        emit_packed_qkt_matmul(cg, node)
    expected = _scores(baseline, node)
    actual = _scores(candidate, node)
    assert np.any(expected)
    np.testing.assert_array_equal(actual, expected)
    assert not np.any(actual[:, window:])

    events = candidate.optimization_events
    assert len(events) == 1 and events[0]["mode"] == "vector"
    assert events[0]["vector_cost"] < events[0]["array_cost"]
    assert not baseline.optimization_events
    assert not CompilerOptions().qkt_vector
    n_pad = pad_dim(window)
    inst = candidate.instructions
    assert not any(i.opcode == Opcode.BUF_COPY for i in inst)
    assert all(i.buf_id == BUF_WBUF and not i.transpose for i in inst if i.opcode == Opcode.LOAD)
    ops = [(j, i) for j, i in enumerate(inst) if i.opcode == Opcode.MATMUL]
    assert [i.dst_off for _, i in ops] == [h * n_pad // 4 for h in range(len(heads))]
    for j, i in ops:
        assert i.vector and inst[j - 1].m_exact == 1
        assert inst[j - 2].resource_mask == 0b001 and inst[j + 1].resource_mask == 0b010
    metrics = candidate.compilation_metrics()
    assert metrics["accum_addressed_high_water_bytes"] == actual.nbytes
    assert metrics["wbuf_high_water_bytes"] == width * n_pad
    assert metrics["abuf_high_water_bytes"] == width * (32 * len(heads) + 1)
    assert metrics["dma_load_bytes"] == len(heads) * width * n_pad
    assert candidate.mem.wbuf.free_bytes == candidate.mem.wbuf.capacity


@pytest.mark.parametrize("width,window,heads", [
    (16, 16, [0, 1]),
    (32, 17, [4, 2, 6]),  # Separate zero-fill of the physical tail in both slots.
    (64, 512, list(range(8, 12))),
    (64, 960, [0, 5, 6, 10]),
])
def test_prefetch_moves_each_following_key_into_the_previous_score(width, window, heads):
    serial, node = _group(width, window, heads)
    ahead, _ = _group(width, window, heads, prefetch=True)
    for cg in (serial, ahead):
        emit_packed_qkt_matmul(cg, node)
    np.testing.assert_array_equal(_scores(ahead, node), _scores(serial, node))
    size = width * pad_dim(window)
    assert ahead.optimization_events[-1] == {
        "kind": "key_prefetch", "node": node.name, "enabled": True,
        "prefetched_heads": len(heads) - 1, "slot_bytes": size,
    }
    assert len(ahead.instructions) == len(serial.instructions)
    assert ahead.compilation_metrics()["dma_load_bytes"] == len(heads) * size
    assert ahead.mem.wbuf.high_water_units * 16 == 2 * size
    assert not ahead.mem.wbuf.used_bytes

    ops = ahead.instructions
    scores = [i for i, op in enumerate(ops) if op.opcode == Opcode.MATMUL]
    waits = [i for i, op in enumerate(ops) if op.opcode == Opcode.SYNC and op.resource_mask == 0b010]
    assert len(scores) == len(waits) == len(heads)
    assert waits[-1] == scores[-1] + 1  # No speculative read past the group.
    for h, score in enumerate(scores):
        # The first load is synchronous. Each later load (and padding, if
        # present) must be issued and drained BEFORE the previous score wait.
        start, end = (scores[h - 1], waits[h - 1]) if h else (-1, score)
        loads = [i for i in range(start + 1, end) if ops[i].opcode == Opcode.LOAD]
        assert len(loads) == (2 if window % 16 else 1)
        offset = (h % 2) * size // 16
        assert ops[score].vector and ops[score].src2_off == offset
        for i in loads:
            load = ops[i]
            assert load.buf_id == BUF_WBUF and not load.transpose and load.sram_off == offset
            assert ops[i + 1].opcode == Opcode.SYNC and ops[i + 1].resource_mask == 0b001
            offset += load.xfer_len
        assert offset == ops[score].src2_off + size // 16


@pytest.mark.parametrize("heads", [[9], [0, 1, 2]])
def test_prefetch_falls_back_to_identical_serial_schedule(heads):
    programs = []
    for prefetch in (False, True):
        cg, node = _group(64, 512, heads, prefetch=prefetch)
        buf = cg.mem.wbuf
        if len(heads) > 1:
            # Two slots' worth of free space, but only one contiguous 32 KiB region.
            buf.alloc("first", 32768)
            buf.alloc("live", buf.capacity - 65536 - 16)
            buf.alloc("hole", 16384)
            buf.alloc("separator", 16)
            buf.free("first")
            buf.free("hole")
            assert buf.free_bytes == 65536
        before = dict(buf.allocations)
        emit_packed_qkt_matmul(cg, node)
        assert buf.allocations == before
        if prefetch:
            event = cg.optimization_events[-1]
            assert event["kind"] == "key_prefetch" and not event["enabled"]
        programs.append(([encode(i) for i in cg.instructions], cg.relocation_sites))
    assert programs[0] == programs[1]


@pytest.mark.parametrize("case", [
    "prefill", "width", "window", "query", "layout", "source", "space", "heads",
])
def test_vector_selection_declines_unsupported_groups(case):
    cg, node = _group(48 if case == "width" else 16, 961 if case == "window" else 32,
                      [0, 1], stream_name="prefill" if case == "prefill" else "decode")
    if case == "query":
        node.attrs["query_len"] = 2
    if case == "layout":
        cg.kv_layout = replace(cg.kv_layout, elem_bytes=2)
    if case == "source":
        node.attrs["stream_k"] = False
    if case == "space":
        cg.mem.wbuf.alloc("live", cg.mem.wbuf.capacity - 16)
    assert not select_qkt_vector(cg, node, heads=17 if case == "heads" else 2, source="raw")
    assert cg.optimization_events[-1]["mode"] == "array"
    assert not cg.instructions


@pytest.mark.parametrize("width,window", [(48, 32), (32, 961)])
def test_unsupported_shapes_preserve_array_bytes(width, window):
    programs = []
    for enabled in (False, True):
        cg, node = _group(width, window, [0, 1], enabled=enabled)
        emit_packed_qkt_matmul(cg, node)
        programs.append(([encode(i) for i in cg.instructions], cg.relocation_sites))
    assert programs[0] == programs[1]


@pytest.mark.parametrize("batch", [1, 16])
def test_vector_decoder_preserves_prefill_logits_and_kv(batch):
    payload = _make_checkpoint_payload(n_layer=1, n_head=4, d_model=64,
                                       block_size=17, weight_scale=.08)
    bundles = [build_stage3_tiny_decoder_bundle(
        payload, batch=batch, smoke_decode_steps=16, calibration_scales={},
        compiler_options=CompilerOptions(qkt_vector=enabled)) for enabled in (False, True)]
    old, new = (t.build.bundle for t in bundles)
    assert old.prefill_instrs == new.prefill_instrs
    assert old.shared_data == new.shared_data
    assert old.decode_instrs != new.decode_instrs
    for enabled, tiny in enumerate(bundles):
        cg = tiny.build.decode_codegen
        assert sum(i.vector for i in cg.instructions if i.opcode == Opcode.MATMUL) == enabled * 4 * batch

    previous = None
    for step in workload_steps(batch, 1, [], 2, 1, 17):
        results = []
        for tiny in bundles:
            program, layout = build_program(tiny, step, previous)
            sim = Simulator()
            sim.load_program(program)
            sim.state.abuf[:] = b"\x35" * len(sim.state.abuf)
            sim.state.accum.fill(0x13579)
            sim.run()
            assert sim.state.halted
            base = layout["data_base"]
            raw = bytes(sim.state.dram[base:base + layout["data_bytes"]])
            metrics, kv = inspect_output(raw, layout, tiny.build.bundle.shared_data)
            results.append((metrics, kv))
        assert results[0] == results[1]
        previous = results[0][1]
        assert any(previous)
