"""Wire format, exact data layout and failure atomicity of MATMUL.V."""
from dataclasses import replace

import numpy as np
import pytest

from taccel.assembler import Assembler, Disassembler, ProgramBinary
from taccel.golden_model.memory import SRAMAccessError
from taccel.golden_model.simulator import ConfigError, Simulator
from taccel.isa import ConfigTileInsn, HaltInsn, MatmulInsn, decode, encode
from taccel.isa.opcodes import BUF_ABUF, BUF_ACCUM, BUF_WBUF, ABUF_SIZE, WBUF_SIZE, ACCUM_SIZE


VECTOR = MatmulInsn(src1_buf=BUF_ABUF, src2_buf=BUF_WBUF, dst_buf=BUF_ACCUM, vector=True)
CONFIG = ConfigTileInsn(M=0, N=1, K=3, m_exact=1)


def _sim(*insns):
    block = b"".join(encode(insn) for insn in (*insns, HaltInsn()))
    sim = Simulator()
    sim.load_program(ProgramBinary(instructions=block, insn_count=len(block) // 8))
    sim.state.accum.fill(0x12345678)
    return sim


def test_vector_wire_escape_and_ordinary_s15():
    insn = replace(VECTOR, src1_off=3, src2_off=5, dst_off=7)
    word = (0x0A << 59) | (3 << 41) | (5 << 23) | (2 << 21) | (7 << 5) | (15 << 1)
    raw = (word | (3 << 39)).to_bytes(8, "big")
    assert encode(insn) == raw
    assert decode(raw) == insn
    ordinary = replace(insn, vector=False, sreg=15)
    legacy = (word | (1 << 39)).to_bytes(8, "big")
    assert encode(ordinary) == legacy
    assert decode(legacy) == ordinary


@pytest.mark.parametrize("mask", [
    1 << 1,   # incomplete escape (src2=3, sreg=14)
    1 << 59,  # REQUANT with the same reserved fields
    3 << 57,  # reserved src1
    1 << 21,  # reserved destination
    1 << 57,  # WBUF query
    2 << 21,  # ABUF output
    1,        # accumulation
])
def test_reject_nearby_words(mask):
    word = int.from_bytes(encode(VECTOR), "big") ^ mask
    with pytest.raises(ValueError):
        decode(word.to_bytes(8, "big"))


@pytest.mark.parametrize("kwargs", [
    {"src1_buf": BUF_WBUF}, {"src2_buf": BUF_ABUF}, {"dst_buf": BUF_WBUF},
    {"sreg": 15}, {"flags": 1}, {"vector": "false"},
])
def test_reject_invalid_operands(kwargs):
    with pytest.raises(ValueError):
        replace(VECTOR, **kwargs)


def test_vector_assembly_round_trip():
    source = """CONFIG_TILE M=1, N=2, K=4, m_exact=1
MATMUL.V ABUF[13], WBUF[0x0020], ACCUM[5]
SYNC 0b010
HALT"""
    program = Assembler().assemble(source)
    assert decode(program.get_instruction_bytes(0)) == CONFIG
    assert decode(program.get_instruction_bytes(1)) == replace(
        VECTOR, src1_off=13, src2_off=32, dst_off=5)
    text = Disassembler().disassemble(program)
    lines = [line.split("] ", 1)[1] for line in text.splitlines()]
    assert Assembler().assemble("\n".join(lines)).instructions == program.instructions
    for invalid in ("MATMUL.V ABUF[0], WBUF[0], ACCUM[0], acc=1",
                    "MATMUL ABUF[0], WBUF[0], ACCUM[0], vector=1"):
        with pytest.raises(SyntaxError):
            Assembler().assemble(invalid)


@pytest.mark.parametrize("width,keys", [(16, 16), (32, 48), (64, 512), (64, 960)])
def test_signed_token_rows_at_end_of_sram(width, keys):
    """Each operand ends at its final legal byte, with a zero-padded key."""
    cfg = ConfigTileInsn(M=0, N=keys // 16 - 1, K=width // 16 - 1, m_exact=1)
    insn = replace(VECTOR, src1_off=(ABUF_SIZE - width) // 16,
                   src2_off=(WBUF_SIZE - width * keys) // 16,
                   dst_off=(ACCUM_SIZE - keys * 4) // 16)
    state_sim = _sim(cfg, insn)
    state = state_sim.state
    rng = np.random.default_rng(keys)
    q = np.full(width, -128, dtype=np.int8)
    k = rng.integers(-128, 128, size=(keys, width), dtype=np.int8)
    k[0], k[1], k[-1] = -128, 127, 0
    state.abuf[-width:] = q.tobytes()
    state.wbuf[-width * keys:] = k.tobytes()
    expected = state.accum.copy()
    expected[-keys:] = (q.astype(np.int64) * k).sum(axis=1)
    state_sim.run()
    np.testing.assert_array_equal(state.accum, expected)
    assert state.cycle_count == (keys // 16) * (width + 13)


def test_two_vectors_overwrite_only_their_score_rows():
    sim = _sim(CONFIG, replace(VECTOR, dst_off=5),
               replace(VECTOR, src1_off=4, dst_off=13))
    st = sim.state
    q = np.arange(-64, 64, dtype=np.int8).reshape(2, 64)
    keys = np.random.default_rng(7).integers(-128, 128, (32, 64), dtype=np.int8)
    st.abuf[:q.size] = q.tobytes()
    st.wbuf[:keys.size] = keys.tobytes()
    expected = st.accum.copy()
    expected[20:84] = np.einsum("id,jd->ij", q, keys, dtype=np.int64).ravel()
    sim.run()
    np.testing.assert_array_equal(st.accum, expected)


def test_vector_capture_then_ordinary_matmul_with_same_config():
    # The mode belongs to the instruction. Reusing m_exact=1 and S15
    # must still let a subsequent ordinary MATMUL overwrite all 16 rows.
    sim = _sim(ConfigTileInsn(m_exact=1), VECTOR, replace(VECTOR, vector=False, sreg=15))
    sim.trace_manifest = {1: [{
        "node_name": "scores", "buf_id": BUF_ACCUM, "offset_units": 0,
        "mem_rows": 1, "mem_cols": 16, "logical_rows": 1, "logical_cols": 16,
        "full_rows": 1, "full_cols": 16, "dtype": "int32", "scale": 1.0,
    }]}
    sim.enable_trace()
    keys = np.arange(-128, 128, dtype=np.int8).reshape(16, 16)
    sim.state.abuf[:256] = np.eye(16, dtype=np.int8).tobytes()
    sim.state.wbuf[:256] = keys.tobytes()
    sim.run()
    np.testing.assert_array_equal(sim.get_trace_payload()["raw_tensors"]["scores"], keys[:, 0][None])
    np.testing.assert_array_equal(sim.state.accum[:256].reshape(16, 16), keys)


@pytest.mark.parametrize("config", [
    None, replace(CONFIG, M=1), replace(CONFIG, N=60), replace(CONFIG, K=2),
    replace(CONFIG, m_exact=0), replace(CONFIG, m_exact=2), replace(CONFIG, weight_int4=True),
])
def test_bad_config_leaves_accum_intact(config):
    sim = _sim(VECTOR) if config is None else _sim(config, VECTOR)
    with pytest.raises(ConfigError):
        sim.run()
    assert (sim.state.accum == 0x12345678).all()
    assert sim.state.cycle_count == 0


@pytest.mark.parametrize("field,offset", [
    ("src1_off", ABUF_SIZE // 16 - 4 + 1),
    ("src2_off", WBUF_SIZE // 16 - 32 * 4 + 1),
    ("dst_off", ACCUM_SIZE // 16 - 8 + 1),
])
def test_span_one_unit_past_buffer(field, offset):
    sim = _sim(CONFIG, replace(VECTOR, **{field: offset}))
    with pytest.raises(SRAMAccessError):
        sim.run()
    assert (sim.state.accum == 0x12345678).all()
    assert sim.state.cycle_count == 0
